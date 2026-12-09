# PIKG-RAG — Thai Criminal-Law Question Answering (case-law extension)

Code and data for the M.Sc. thesis **"PIKG-RAG: ระบบสืบค้นแบบผสมผสานเสริมโครงสร้างสำหรับ
กฎหมายอาญาไทย (PIKG-RAG: Augmented Hybrid Retrieval System for Thai Criminal Law
Question Answering)."** Corpus: the Thai Penal Code (**ประมวลกฎหมายอาญา**) only. The system
combines three ingredients over one shared corpus — a dense+sparse **hybrid** retriever,
**PageIndex** hierarchy navigation, and a **provision graph** — and measures each one's
contribution against the same evaluation set.

> **This release (`v2.0-caselaw`) is the thesis version.** It extends the conference-paper state
> (`v1.0-isai-nlp2026`) with the **case-law extension**: the provision graph's `APPLIES_TO`
> edges are now **weighted by how often the Supreme Court (ฎีกา) cites two sections together**,
> turning a rule-materialized, unverified graph into one grounded in real judicial usage.
> Evaluation adds a held-out **case-law test set** built from Supreme Court judgments, and the
> gold answer set is now **lawyer-reviewed** (255 items, 11 corrections).
>
> For the exact thesis state, check out tag `v2.0-caselaw`. For the earlier paper state, see
> `v1.0-isai-nlp2026`.

## Arms (thesis Table ↔ code id)

The design is **additive**: structure is added on top of hybrid, never replacing it. The full
system **PIKG-RAG = HYBRID ∪ PageIndex → reserved-slot KG → rerank**.

| Thesis name | code id | description |
|-------------|---------|-------------|
| CLOSED | `C0` | closed-book (no retrieval) — floor |
| BM25 | `R0` | lexical only |
| DENSE | `R1` | dense (BGE-M3) only |
| HYBRID | `A1` | dense+sparse fusion → rerank — **baseline** |
| PI | `A3` | PageIndex tree navigation only |
| H+PI | `A5` | hybrid ∪ PageIndex (additive) |
| H+KG | `A2` | hybrid + one-hop court-weighted graph expansion |
| PI+KG | `A4` | PageIndex + graph expansion |
| **PIKG-RAG** | `A4B` | **hybrid ∪ PageIndex + reserved-slot KG** (full system) |
| ORACLE | `C1` | gold sections in context — ceiling |

Significance uses paired bootstrap + McNemar/Holm and a bootstrap difference-in-differences.

## Models (all via DeepInfra, temperature 0)

Three distinct vendors, so the judge never grades its own drafter or generator:

| role | model |
|------|-------|
| generator + PageIndex navigator | `Qwen/Qwen3.6-35B-A3B` |
| eval-set drafter | `deepseek-ai/DeepSeek-V4-Pro` |
| LLM judge | `google/gemma-3-27b-it` |
| embedder / reranker | `BAAI/bge-m3` / `Qwen/Qwen3-Reranker-4B` |

Set `DEEPINFRA_API_KEY`. Override any model with the matching `DEEPINFRA_*_MODEL` env var.

## Corpus

**Penal code** — pinned to PyThaiNLP thai-law `criminal-csv-v0.1` → `data/raw/criminal-datasets.csv`,
ingested into **444 section chunks** (one มาตรา each): 398 base sections (มาตรา 1–398) plus 46
inserted sections rendered with a slash id, e.g. `269/1`, `277/2` (= มาตรา ๒๗๗ ทวิ).

**Case law** — **`phoneee/thai-legal-corpus`** (Hugging Face, CC-BY-4.0): 127k Supreme Court
judgments. **23,573** criminal cases cite the current Penal Code (433 distinct section keys). Used
only to weight the provision graph and to build the case-law test set — see `caselaw/README.md`.

## Knowledge graph (court-weighted)

- **`CITES`** — text-derived edges (one section's text references another). Unweighted; never pruned.
- **`APPLIES_TO`** — Book-1 general provision → Book-2/3 offence. Rule-materialized candidates are
  **re-weighted by Supreme-Court co-citation**: `w(u,v) = c(u,v) / min(c(u), c(v))`, where `c(·)`
  counts citing judgments in the graph-building split. Pairs co-cited in fewer than 5 cases get
  `w = 0` and are pruned, so the graph reflects how courts actually read sections together rather
  than every rule-possible pairing.

## Case-law pipeline (Phase 2)

Everything in `caselaw/` layers Supreme-Court citation data onto the existing 444-section corpus;
it does not rewrite it. Stages (detailed in `caselaw/README.md`):

```
phoneee/thai-legal-corpus (HF)
   │ caselaw/extract_citations.py   keep ป.อ. cites, Thai→Arabic, section-level
   ▼
data/caselaw/penal_citations.jsonl   23,573 cases × 433 section keys
   │ caselaw/map_sections.py         map to corpus section_ids (ทวิ→/2 learned from headings)
   ▼
co-citation counts  ──►  court-weighted APPLIES_TO edges  ──►  provision graph
   │ caselaw/build_test2.py          held-out case-law test set (test2)
   ▼
runs/2026-10-12/…                    10-arm evaluation on synthetic + case-law sets
```

## Quick start

```bash
export DEEPINFRA_API_KEY=...         # pip install openai requests

# 1. ingest CSV -> structure-aware corpus
python ingest/csv_to_sections.py data/raw/criminal-datasets.csv \
       --hierarchy data/hierarchy.json --out-dir data

# 2a. base graph (CITES + rule APPLIES_TO candidates)
python kg/build_kg.py data/sections.jsonl --out-dir data
python kg/expand_applies_to.py data/sections.jsonl \
       --rules kg/applies_to_rules.json --out-dir data

# 2b. case-law re-weighting (court co-citation) + case-law test set
python caselaw/extract_citations.py        # -> data/caselaw/penal_citations.jsonl
python caselaw/map_sections.py             # -> corpus section_ids + co-citation weights
python caselaw/build_test2.py              # -> held-out case-law test set

# 3. draft + validate the gold-by-construction eval set
python eval/generate_eval.py --out eval/eval_set.generated.jsonl --workers 4
python eval/validate_eval.py eval/eval_set.generated.jsonl \
       --schema eval/schema.json --sections data/sections.jsonl

# 4. retrieval -> generation -> judge (paper names or code ids)
python -m retrieval.run_eval        --arms all --eval eval/eval_set.generated.jsonl
python -m generation.run_generation --arms all --eval eval/eval_set.generated.jsonl
python -m generation.run_judge      --arms all --eval eval/eval_set.generated.jsonl

# 5. statistics: paired bootstrap CIs + McNemar/Holm + difference-in-differences
python -m analysis.run_analysis --metric correct --arms all
```

## Layout

```
ingest/      CSV → sections.jsonl + penal_tree.json
kg/          CITES + APPLIES_TO graph construction
caselaw/     Supreme-Court citations → court-weighted graph + case-law test set (Phase 2)
retrieval/   arms (A1–A4B, R0/R1, C0/C1), BM25, PageIndex, KG expansion, metrics
generation/  generator + LLM-judge harness (correctness, grounding, refusal)
analysis/    bootstrap, McNemar/Holm, difference-in-differences, plots
eval/        schema + validator + generator for the gold eval set
data/        corpus, tree, graph edges, caselaw citations
runs/        result snapshots (per-arm rankings, answers, verdicts)
```

## License

Code is released under the **MIT License** (see `LICENSE`). The Thai Penal Code text under
`data/raw/` is Thai statutory text (not a copyright work under the Thai Copyright Act B.E. 2537
§7(1)), redistributed via PyThaiNLP `thai-law`; see `data/raw/SOURCE.txt` for attribution. The
case-law citation data derives from `phoneee/thai-legal-corpus` (CC-BY-4.0).

## Citing

If you use this code or data, please cite the thesis (Thammasat University, 2569 B.E. / 2026 C.E.)
and this release tag `v2.0-caselaw`.
