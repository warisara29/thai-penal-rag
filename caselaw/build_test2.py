"""D — pilot held-out test set (test2) drafted from real Supreme Court cases.

Leakage-safe second test set: only cases with year > Y0 (the graph set is year ≤ Y0, task B), so
no judgment informs both the graph and this test. For each case, gold is **code-assigned** from
the sections the case actually cites (gold-by-construction, as in Phase 1) — DeepSeek only writes
the natural-language question + reference answer; it never chooses the sections:

    supporting_sections = cited general provisions (ภาค 1 ลักษณะ 1, หมวด 4–8 = ม.59–94)
    gold_sections       = cited offences (ภาค 2/3)

A case is multi_hop when it has ≥1 of each; those are preferred because they exercise the
court-weighted graph + fact-guided slot. Output is the Phase-1 EvalItem schema (+ provenance),
so retrieval/run_eval + generation can score it unchanged. A review sheet (CSV) is written for
self-check and lawyer adjudication (task F).

Usage (DeepSeek drafter via DeepInfra):
    DEEPINFRA_API_KEY=… python -m caselaw.build_test2 \
        --texts data/caselaw/raw/val.jsonl,data/caselaw/raw/test.jsonl \
        --y0-ce 2019 --n 50 --seed 20261012 --out eval/eval_test2.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re

from .facts import load_chapter_sections
from .qc_extract import _HDR

SYSTEM = (
    "คุณเป็นผู้เชี่ยวชาญกฎหมายอาญาไทยที่กำลังสร้างชุดข้อสอบทองคำ (gold eval set) จากคำพิพากษาศาลฎีกาจริง "
    "เพื่อวัดระบบค้นคืนกฎหมาย (RAG) บนประมวลกฎหมายอาญา เขียนคำถามให้เป็นสถานการณ์ที่เป็นธรรมชาติ "
    "ห้ามเอ่ยเลขมาตราหรือเลขคดีในคำถาม คำตอบอ้างอิงและ answer_claims ต้องมีที่มาจากตัวบทที่ให้ไว้เท่านั้น "
    "ห้ามแต่งเติมมาตราหรือโทษที่ไม่ปรากฏ answer_claims คือข้อเท็จจริงย่อย ๆ ที่ตรวจสอบได้ทีละข้อ"
)

MULTI_HOP_PROMPT = (
    "ประเภท: multi_hop (อิงคำพิพากษาจริง — ต้องใช้ทั้งฐานความผิดและบทบัญญัติทั่วไปภาค 1)\n"
    "ด้านล่างคือข้อเท็จจริงย่อจากคำพิพากษา และมาตราที่ศาลอ้างถึง ให้ตั้งคำถามสถานการณ์หนึ่งข้อที่ต้องใช้ "
    "ทั้งมาตราฐานความผิด (gold) และบทบัญญัติทั่วไป (supporting) จึงจะตอบได้ "
    "reference_answer ต้องอ้างถึงทั้งสองส่วนและอธิบายผลทางกฎหมายที่เชื่อมกัน\n\n"
    "[ข้อเท็จจริงย่อจากคำพิพากษา]\n{case}\n\n"
    "[มาตราฐานความผิด — gold]\n{gold}\n\n[บทบัญญัติทั่วไป — supporting]\n{sup}"
)

PENALTY_PROMPT = (
    "ประเภท: penalty (อิงคำพิพากษาจริง — ถามฐานความผิดและอัตราโทษ)\n"
    "ด้านล่างคือข้อเท็จจริงย่อจากคำพิพากษา และมาตราฐานความผิดที่ศาลอ้างถึง ให้ตั้งคำถามสถานการณ์ว่า "
    "การกระทำนี้ผิดฐานใดและมีโทษอย่างไร reference_answer ต้องระบุฐานความผิดและอัตราโทษตามตัวบท "
    "ห้ามคำนวณโทษเกินกว่าที่เขียนไว้\n\n[ข้อเท็จจริงย่อจากคำพิพากษา]\n{case}\n\n[มาตราฐานความผิด — gold]\n{gold}"
)


def load_texts(paths: list[str]) -> dict[str, str]:
    by_id: dict[str, str] = {}
    for p in paths:
        for line in open(p, encoding="utf-8", errors="replace"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("source") != "supreme_court":
                continue
            t = d.get("text", "")
            m = _HDR.match(t.strip())
            if m:
                by_id.setdefault(m.group(1).replace(" ", ""), t)
    return by_id


def _base(s: str) -> int:
    m = re.match(r"(\d+)", s)
    return int(m.group(1)) if m else 0


def case_excerpt(text: str, max_chars: int = 700) -> str:
    """Head-note / facts, with the case-number prefix stripped so the model can't echo it."""
    t = re.sub(r"\s+", " ", text).strip()
    t = _HDR.sub("", t, count=1).lstrip("ที่ :")
    return t[:max_chars]


def ctx_block(ids, by_id):
    return "\n".join(f"{by_id[i]['heading']}\n{by_id[i]['text']}" for i in ids if i in by_id)


def select_cases(mapped_path, text_by_id, y0_ce, chapter_sections, offence_ids, n, seed):
    sup_set = set().union(*(chapter_sections.get(c, set()) for c in (4, 5, 6, 7, 8)))
    cases = []
    for line in open(mapped_path, encoding="utf-8"):
        d = json.loads(line)
        y = d.get("year_ce")
        if y is None or y <= y0_ce or d["case_id"] not in text_by_id:
            continue
        ids = d["section_ids"]
        gold = [s for s in ids if s in offence_ids]
        sup = [s for s in ids if s in sup_set]
        if not gold:                       # need at least one offence to ask about
            continue
        d["_gold"], d["_sup"] = gold, sup
        d["_multi"] = bool(gold and sup)
        cases.append(d)
    rng = random.Random(seed)
    rng.shuffle(cases)
    multi = [c for c in cases if c["_multi"]]
    single = [c for c in cases if not c["_multi"]]
    picked = multi[:n] + single[: max(0, n - len(multi))]   # multi_hop first
    return picked[:n], len(multi), len(single)


def run(mapped_path, text_paths, sections_path, y0_ce, n, seed, out_path, review_csv, draft_fn):
    by_id = {json.loads(l)["section_id"]: json.loads(l)
             for l in open(sections_path, encoding="utf-8") if l.strip()}
    offence_ids = {sid for sid, s in by_id.items() if (s.get("book") or {}).get("number") in ("2", "3")}
    chapter_sections = load_chapter_sections(sections_path)
    text_by_id = load_texts(text_paths)
    picked, n_multi, n_single = select_cases(
        mapped_path, text_by_id, y0_ce, chapter_sections, offence_ids, n, seed)

    items, rows = [], []
    for j, c in enumerate(picked, 1):
        gold, sup = c["_gold"], c["_sup"]
        excerpt = case_excerpt(text_by_id[c["case_id"]])
        is_multi = c["_multi"]
        if is_multi:
            prompt = MULTI_HOP_PROMPT.format(case=excerpt, gold=ctx_block(gold, by_id),
                                             sup=ctx_block(sup, by_id))
            qtype = "multi_hop"
        else:
            prompt = PENALTY_PROMPT.format(case=excerpt, gold=ctx_block(gold, by_id))
            qtype = "penalty"
        try:
            d = draft_fn(SYSTEM, prompt)
        except Exception as e:
            print(f"  ! draft failed for {c['case_id']}: {str(e)[:80]}")
            continue
        item = {
            "id": f"test2-{j:03d}",
            "question": d["question"].strip(),
            "question_type": qtype,
            "gold_sections": gold,
            "supporting_sections": sup,
            "reference_answer": d["reference_answer"].strip(),
            "answer_claims": d.get("answer_claims", []),
            "difficulty": d.get("difficulty", "medium"),
            "annotator": "deepseek-drafter/case-law",
            "source_case": c["case_id"], "source_deka": c["deka_id"], "year_be": c["year_be"],
        }
        items.append(item)
        rows.append({"id": item["id"], "case_id": c["case_id"], "year_be": c["year_be"],
                     "type": qtype, "gold": " ".join(gold), "supporting": " ".join(sup),
                     "question": item["question"], "reference_answer": item["reference_answer"]})

    with open(out_path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(review_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                           ["id", "case_id", "year_be", "type", "gold", "supporting",
                            "question", "reference_answer"])
        w.writeheader()
        w.writerows(rows)
    return {"written": len(items), "multi_hop": sum(r["type"] == "multi_hop" for r in rows),
            "pool_multi": n_multi, "pool_single": n_single, "out": out_path, "review": review_csv}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mapped", default="data/caselaw/penal_citations.mapped.jsonl")
    ap.add_argument("--texts", default="data/caselaw/raw/val.jsonl,data/caselaw/raw/test.jsonl")
    ap.add_argument("--sections", default="data/sections.jsonl")
    ap.add_argument("--y0-ce", type=int, default=2019)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261012)
    ap.add_argument("--out", default="eval/eval_test2.jsonl")
    ap.add_argument("--review", default="data/caselaw/test2_review.csv")
    ap.add_argument("--dry-run", action="store_true", help="select + show pool, no LLM calls")
    args = ap.parse_args()

    if args.dry_run:
        by_id = {json.loads(l)["section_id"]: json.loads(l)
                 for l in open(args.sections, encoding="utf-8") if l.strip()}
        offence_ids = {s for s, v in by_id.items() if (v.get("book") or {}).get("number") in ("2", "3")}
        cs = load_chapter_sections(args.sections)
        tb = load_texts(args.texts.split(","))
        picked, nm, ns = select_cases(args.mapped, tb, args.y0_ce, cs, offence_ids, args.n, args.seed)
        print(f"pool: multi_hop={nm}, single(offence-only)={ns}  |  would write {len(picked)} "
              f"({sum(c['_multi'] for c in picked)} multi_hop)")
        for c in picked[:8]:
            print(f"  {c['case_id']} y{c['year_be']} gold={c['_gold']} sup={c['_sup']}")
        return

    from backends_deepinfra import draft_json
    s = run(args.mapped, args.texts.split(","), args.sections, args.y0_ce, args.n, args.seed,
            args.out, args.review, draft_json)
    print(f"pool: multi_hop={s['pool_multi']}, single={s['pool_single']}")
    print(f"wrote {s['written']} items ({s['multi_hop']} multi_hop) -> {s['out']}")
    print(f"review sheet -> {s['review']}")


if __name__ == "__main__":
    main()
