"""Targeted re-judge: re-score ONLY the eval items whose reference changed.

When the gold `reference_answer` / `answer_claims` of a few eval items are corrected
(e.g. the 2026-11-20 expert-review fixes), the stored LLM-judge verdicts for those
items are stale, but the other ~210 items are untouched. Re-running the full judge
would re-spend on every item and inject LLM nondeterminism into rows that didn't
change. This helper re-judges exactly the changed items, in place:

  * recomputes `claim_grounding` (new answer_claims vs the item's retrieved context)
  * recomputes `correctness`    (arm's stored answer vs the new reference_answer)
  * PRESERVES `hallucination`    (deterministic, gold-independent — never stale)

Affected items are auto-detected by diffing --eval against --baseline on
(reference_answer, answer_claims); override with --ids. Unlisted rows are copied
through byte-for-byte, so this is idempotent and safe to re-run.

Usage:
  # see scope without spending tokens (no judge creds needed):
  python -m generation.rejudge_affected --arms all --dry-run
  # real re-judge (needs the configured judge backend, e.g. DEEPINFRA_API_KEY):
  python -m generation.rejudge_affected --arms all
  # then refresh the correctness report:
  python -m analysis.run_analysis --metric correct --arms all
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from statistics import mean

from retrieval import arms as A
from retrieval.base import Corpus
from generation import prompts
from generation.hallucination import cited_sections

DEFAULT_ARMS = ["R0", "R1", "A1", "A2", "A3", "A4", "C0", "C1"]


def load_backend(spec):
    if not spec:
        return None
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def eval_index(path: Path) -> dict[str, dict]:
    return {d["id"]: d for d in read_jsonl(path)}


def detect_affected(ev: dict[str, dict], base: dict[str, dict]) -> list[str]:
    """ids whose reference_answer or answer_claims differ from the baseline."""
    out = []
    for qid, d in ev.items():
        b = base.get(qid)
        if b is None:
            continue
        if (d.get("reference_answer") != b.get("reference_answer")
                or d.get("answer_claims") != b.get("answer_claims")):
            out.append(qid)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("generation/config.json"))
    ap.add_argument("--eval", type=Path, default=Path("eval/eval_set.generated.jsonl"))
    ap.add_argument("--baseline", type=Path,
                    default=Path("eval/eval_set.generated.jsonl.bak-20261120"),
                    help="pre-edit eval set, to auto-detect which items changed")
    ap.add_argument("--ids", default="", help="comma list; overrides auto-detection")
    ap.add_argument("--arms", default="all", help="comma list or 'all'")
    ap.add_argument("--answers-dir", type=Path, default=Path("generation/answers"))
    ap.add_argument("--verdicts-dir", type=Path, default=Path("generation/verdicts"))
    ap.add_argument("--backup-dir", type=Path, default=None,
                    help="where to copy pre-patch verdicts (default <verdicts-dir>/.bak-rejudge)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true",
                    help="report scope + predicted direction; no judge calls, no writes")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text("utf-8"))
    corpus = Corpus.load(cfg["sections_path"])
    ev = eval_index(args.eval)

    # which items to re-judge
    if args.ids.strip():
        affected = [i.strip() for i in args.ids.split(",") if i.strip()]
    elif args.baseline.exists():
        affected = detect_affected(ev, eval_index(args.baseline))
    else:
        ap.error("no --ids and baseline not found; pass --ids or --baseline")
    aff = set(affected)
    newgold = {i: set(ev[i]["gold_sections"]) for i in affected if i in ev}
    print(f"affected items ({len(affected)}): {', '.join(affected)}\n")

    arms = A.ALL_ARMS if args.arms == "all" else [A.resolve(a.strip()) for a in args.arms.split(",")]
    # (missing answers/verdicts files are skipped per-arm below, so 'all' safely
    #  spans A4B/A5 for snapshots like e4_main that carry them)

    judge = None
    if not args.dry_run:
        judge = load_backend(cfg.get("backends", {}).get("judge"))
        if judge is None:
            ap.error("backends.judge not set in config; cannot re-judge (use --dry-run to preview)")
        # preflight: many judge backends swallow auth/transport errors and return a
        # `correct=False` "judge error" verdict. Probe once so we abort BEFORE
        # overwriting any verdict file with error rows.
        probe = judge.score_correctness("ทดสอบความพร้อมของผู้ตัดสิน", "ทดสอบความพร้อมของผู้ตัดสิน")
        if str(probe.get("rationale", "")).startswith("judge error"):
            ap.error(f"judge backend not usable ({probe['rationale']}); "
                     "set credentials (e.g. DEEPINFRA_API_KEY) or use --dry-run")
        backup_dir = args.backup_dir or (args.verdicts_dir / ".bak-rejudge")
        backup_dir.mkdir(parents=True, exist_ok=True)

    grand = []
    for arm in arms:
        apath = args.answers_dir / f"{arm}.jsonl"
        vpath = args.verdicts_dir / f"{arm}.jsonl"
        if not vpath.exists() or not apath.exists():
            print(f"  {arm}: missing answers/verdicts — skipped")
            continue
        ans = {a["id"]: a for a in read_jsonl(apath)}
        verdicts = read_jsonl(vpath)
        targets = [v for v in verdicts if v["id"] in aff and v["id"] in ans]
        if not targets:
            continue

        # snapshot the pre-patch state for before/after reporting
        before_rate = _arm_correct_rate(verdicts)
        old_corr = {v["id"]: dict(v.get("correctness", {})) for v in targets}

        def rejudge(v):
            a = ans[v["id"]]
            item = ev.get(v["id"], {})
            ctx = prompts.build_context(a["context_ids"], corpus)
            claims = item.get("answer_claims", []) if a["question_type"] != "unanswerable" else []
            if claims:
                gv = judge.ground_claims(claims, ctx)
                v["claim_grounding"] = {"verdicts": gv, "rate": sum(gv) / len(gv)}
            if a["question_type"] != "unanswerable" and item.get("reference_answer"):
                v["correctness"] = judge.score_correctness(a["answer"], item["reference_answer"])
            return v

        if not args.dry_run:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                list(ex.map(rejudge, targets))  # mutates verdict rows in place

        print(f"  == {arm} ==  ({len(targets)} rows)")
        for v in sorted(targets, key=lambda x: x["id"]):
            a = ans[v["id"]]
            old = old_corr[v["id"]]
            cites = set(cited_sections(a["answer"]))
            hint = "answer cites corrected §" if (newgold.get(v["id"], set()) & cites) else ""
            if args.dry_run:
                mark = " ⬆likely F→T" if (old.get("correct") is False and hint) else ""
                print(f"     {v['id']}: correct={_tf(old.get('correct'))} "
                      f"score={old.get('score', '-')}  {hint}{mark}")
            else:
                new = v.get("correctness", {})
                cg = v.get("claim_grounding", {}).get("rate")
                cgs = f"  claim_ground={cg:.2f}" if cg is not None else ""
                flag = "  CHANGED" if old.get("correct") != new.get("correct") else ""
                print(f"     {v['id']}: correct {_tf(old.get('correct'))}->{_tf(new.get('correct'))}"
                      f"  score {old.get('score', '-')}->{new.get('score', '-')}{cgs}{flag}")

        if not args.dry_run:
            import shutil
            shutil.copy(vpath, backup_dir / f"{arm}.jsonl")
            vpath.write_text("\n".join(json.dumps(v, ensure_ascii=False) for v in verdicts), "utf-8")
            after_rate = _arm_correct_rate(verdicts)
            grand.append((arm, before_rate, after_rate, len(targets)))
            print(f"     arm correct%: {before_rate:.3f} -> {after_rate:.3f} "
                  f"(patched {len(targets)} rows)\n")
        else:
            print()

    if args.dry_run:
        print("DRY RUN — no judge calls, no files written. Re-run without --dry-run "
              "(with judge creds) to apply.")
    elif grand:
        print("summary (arm-level answer-correctness over all items):")
        for arm, b, a, n in grand:
            print(f"  {arm}: {b:.3f} -> {a:.3f}  (+{a-b:+.3f}, {n} rows re-judged)")
        print("\nNext: python -m analysis.run_analysis --metric correct --arms all")


def _tf(x):
    return "-" if x is None else ("T" if x else "F")


def _arm_correct_rate(verdicts):
    xs = [1 if v["correctness"]["correct"] else 0 for v in verdicts if "correctness" in v]
    return mean(xs) if xs else float("nan")


if __name__ == "__main__":
    main()
