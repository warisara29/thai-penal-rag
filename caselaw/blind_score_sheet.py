"""F — blind answer-scoring sheet for the lawyer (validates the Gemma judge).

Samples model answers across arms + question types, strips the arm identity and the judge's
score, shuffles, and writes an .xlsx the lawyer fills in (1-5 dropdown + correct 0/1). A separate
HIDDEN key file maps each blinded audit_id back to (arm, round, item, judge score/verdict) so we
can later compute human-vs-Gemma agreement (Cohen's kappa), exactly as Phase 1 did with the human
reviewer (kappa=0.67). The lawyer never sees the arm or the machine score.

Usage:
    python -m caselaw.blind_score_sheet --run-dir runs/2026-10-12/e4_main \
        --eval runs/2026-08-07/eval_set.jsonl --arms C0,A1,A2,A4B,C1 --n 80 --round 1
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


def _load_jsonl(path):
    return {json.loads(l)["id"]: json.loads(l)
            for l in Path(path).read_text("utf-8").splitlines() if l.strip()}


def build_pool(sources, arms, rnd):
    """sources = [(run_dir, eval_path, tag), …]. Excludes unanswerable items (refusal scoring is a
    different task). Dedups identical model answers so the lawyer never sees the same text twice."""
    pool, seen_ans = [], set()
    for run_dir, eval_path, tag in sources:
        evt = _load_jsonl(eval_path)
        for arm in arms:
            ans_p = Path(run_dir) / f"answers_r{rnd}" / f"{arm}.jsonl"
            ver_p = Path(run_dir) / f"verdicts_r{rnd}" / f"{arm}.jsonl"
            if not ans_p.exists():
                continue
            answers = _load_jsonl(ans_p)
            verdicts = _load_jsonl(ver_p) if ver_p.exists() else {}
            for iid, a in answers.items():
                qt = evt.get(iid, {}).get("question_type", "?")
                if qt == "unanswerable":
                    continue
                ans_text = (a.get("answer") or "").strip()
                if not ans_text or ans_text in seen_ans:
                    continue
                seen_ans.add(ans_text)
                v = (verdicts.get(iid) or {}).get("correctness", {})
                if v.get("correct") is None:
                    continue
                pool.append({
                    "item_id": iid, "arm": f"{tag}:{arm}", "round": rnd, "question_type": qt,
                    "question": evt.get(iid, {}).get("question", ""),
                    "reference_answer": evt.get(iid, {}).get("reference_answer", ""),
                    "model_answer": ans_text,
                    "judge_score": v.get("score"), "judge_correct": v.get("correct"),
                })
    return pool


def balanced_sample(pool, n, seed):
    """~n/2 judge-correct + ~n/2 judge-incorrect, so Cohen's kappa isn't dominated by one class."""
    rng = random.Random(seed)
    pos = [r for r in pool if r["judge_correct"]]
    neg = [r for r in pool if not r["judge_correct"]]
    rng.shuffle(pos); rng.shuffle(neg)
    half = n // 2
    take_neg = min(half, len(neg)); take_pos = min(n - take_neg, len(pos))
    picked = pos[:take_pos] + neg[:take_neg]
    rng.shuffle(picked)
    return picked


def stratified_sample(pool, n, seed):
    """Spread the sample across question types, round-robin over arms within a type."""
    rng = random.Random(seed)
    by_type = {}
    for r in pool:
        by_type.setdefault(r["question_type"], []).append(r)
    for rows in by_type.values():
        rng.shuffle(rows)
    types = list(by_type)
    rng.shuffle(types)
    picked, i = [], 0
    while len(picked) < min(n, len(pool)):
        progressed = False
        for t in types:
            if by_type[t]:
                picked.append(by_type[t].pop())
                progressed = True
                if len(picked) >= n:
                    break
        if not progressed:
            break
        i += 1
    rng.shuffle(picked)   # final shuffle so arm order isn't guessable
    return picked


def write_sheet(picked, out_xlsx, key_csv):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    # blinded columns only — NO arm, NO judge score
    headers = ["audit_id", "question_type", "question", "reference_answer", "model_answer",
               "HUMAN_score_1to5", "HUMAN_correct_0or1", "notes"]
    wb = Workbook(); ws = wb.active; ws.title = "blind_scoring"
    ws.append(headers)
    hdr = PatternFill("solid", fgColor="1F4E78"); human = PatternFill("solid", fgColor="FCF3CF")
    for c in range(1, len(headers) + 1):
        cell = ws.cell(1, c); cell.font = Font(bold=True, color="FFFFFF"); cell.fill = hdr
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    key_rows = []
    for j, r in enumerate(picked, 1):
        aid = f"A{j:03d}"
        ws.append([aid, r["question_type"], r["question"], r["reference_answer"],
                   r["model_answer"], "", "", ""])
        key_rows.append({"audit_id": aid, "arm": r["arm"], "round": r["round"],
                         "item_id": r["item_id"], "judge_score": r["judge_score"],
                         "judge_correct": r["judge_correct"]})
    col = {h: get_column_letter(i + 1) for i, h in enumerate(headers)}
    widths = {"audit_id": 9, "question_type": 13, "question": 55, "reference_answer": 55,
              "model_answer": 55, "HUMAN_score_1to5": 15, "HUMAN_correct_0or1": 16, "notes": 22}
    for h, w in widths.items():
        ws.column_dimensions[col[h]].width = w
    wrap = Alignment(wrap_text=True, vertical="top")
    for h in ("question", "reference_answer", "model_answer", "notes"):
        for cell in ws[col[h]][1:]:
            cell.alignment = wrap
    n = len(picked)
    for h, formula in (("HUMAN_score_1to5", '"1,2,3,4,5"'), ("HUMAN_correct_0or1", '"0,1"')):
        dv = DataValidation(type="list", formula1=formula, allow_blank=True)
        dv.error = "เลือกจากรายการเท่านั้น"; dv.errorTitle = "ค่าไม่ถูกต้อง"
        ws.add_data_validation(dv); dv.add(f"{col[h]}2:{col[h]}{n+1}")
        for cell in ws[col[h]][1:]:
            cell.fill = human; cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.freeze_panes = "B2"
    wb.save(out_xlsx)
    with open(key_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0].keys())); w.writeheader(); w.writerows(key_rows)
    return n


def compute_kappa(filled_xlsx, key_csv):
    """After the lawyer fills HUMAN_* columns: Cohen's kappa (human vs Gemma) on the correct/wrong
    judgement, plus score agreement. Pairs rows by audit_id via the hidden KEY."""
    from openpyxl import load_workbook
    key = {r["audit_id"]: r for r in csv.DictReader(open(key_csv, encoding="utf-8-sig"))}
    ws = load_workbook(filled_xlsx).active
    hdr = [c.value for c in ws[1]]
    ci = {h: i for i, h in enumerate(hdr)}
    pairs = []  # (human_correct, judge_correct)
    for row in ws.iter_rows(min_row=2, values_only=True):
        aid = row[ci["audit_id"]]
        hc = row[ci["HUMAN_correct_0or1"]]
        if aid not in key or hc in (None, ""):
            continue
        h = int(hc)
        j = 1 if str(key[aid]["judge_correct"]).lower() == "true" else 0
        pairs.append((h, j))
    if not pairs:
        raise SystemExit("no filled HUMAN_correct rows found")
    n = len(pairs)
    agree = sum(h == j for h, j in pairs) / n
    # Cohen's kappa
    ph = sum(h for h, _ in pairs) / n
    pj = sum(j for _, j in pairs) / n
    pe = ph * pj + (1 - ph) * (1 - pj)
    kappa = (agree - pe) / (1 - pe) if pe != 1 else 1.0
    print(f"scored rows: {n}")
    print(f"human-vs-Gemma raw agreement: {agree:.3f}")
    print(f"Cohen's kappa (correct/wrong): {kappa:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compute", action="store_true",
                    help="after lawyer fills the sheet: compute human-vs-Gemma kappa from --out + --key")
    ap.add_argument("--arms", default="A1,A2,A4B,C1")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261012)
    ap.add_argument("--out", default="data/caselaw/blind_scoring_sheet.xlsx")
    ap.add_argument("--key", default="data/caselaw/blind_scoring_KEY.csv")
    args = ap.parse_args()
    if args.compute:
        compute_kappa(args.out, args.key)
        return
    # draw from both the main benchmark and the harder case-law test2 so both judge classes appear
    sources = [
        ("runs/2026-10-12/e4_main", "runs/2026-08-07/eval_set.jsonl", "main"),
        ("runs/2026-10-12/e4_test2", "eval/eval_test2.jsonl", "test2"),
    ]
    pool = build_pool(sources, [a.strip() for a in args.arms.split(",")], args.round)
    if not pool:
        raise SystemExit("empty pool — check run dirs / round / answers exist")
    picked = balanced_sample(pool, args.n, args.seed)
    n = write_sheet(picked, args.out, args.key)
    import collections
    print(f"wrote {n} blinded answers -> {args.out}")
    print(f"HIDDEN key (do NOT send to lawyer) -> {args.key}")
    print(f"  source:arm: {dict(collections.Counter(r['arm'] for r in picked))}")
    print(f"  types: {dict(collections.Counter(r['question_type'] for r in picked))}")
    print(f"  judge_correct balance: {dict(collections.Counter(r['judge_correct'] for r in picked))}")


if __name__ == "__main__":
    main()
