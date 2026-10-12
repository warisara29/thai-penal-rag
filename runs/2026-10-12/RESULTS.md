# Run 2026-10-12 — case-law extension (Phase 2) experiments

Court-weighted graph (B) + fact-guided traversal (C) vs the Phase-1 rule graph. Config
`retrieval_weighted.json` (weighted APPLIES_TO, τ=0, `fact_guided`). Y0 = CE 2019 (provisional).
Generator Qwen3.6-35B-A3B · judge Gemma-3-27b · drafter DeepSeek-V4-Pro (three vendors).

## Retrieval (mechanism test)

Sup@5 = fraction of supporting (general-provision) sections retrieved into top-5.

| set | arm | recall@5 | cov@5 | Sup@5 |
|-----|-----|---------:|------:|------:|
| synthetic main (220) | A4B OLD (rule, Phase-1) | 0.932 | 0.850 | 0.556 |
| synthetic main (220) | A4B NEW (weighted+fact) | 0.927 | 0.845 | 0.533 |
| **test2 real (16 mh)** | hybrid floor | 0.524 | 0.280 | 0.188 |
| **test2 real (16 mh)** | A4B OLD (rule) | 0.520 | 0.240 | 0.188 |
| **test2 real (16 mh)** | **A4B NEW (weighted+fact)** | 0.530 | 0.280 | **0.375** |

- On **real** multi-hop (test2) the weighted+fact graph **doubles Sup@5** (0.188→0.375); the rule
  graph adds nothing over the hybrid floor (both 0.188) — the Phase-1 "all_offences spam drowns
  the right provision" failure, reproduced.
- On the **synthetic** main set NEW ≈ OLD (slightly lower): its multi-hop pairs offence×gp
  artificially, so the co-citation graph correctly lacks those edges. The graph helps only where
  the pairing is a real court co-citation.

## Answer accuracy on test2 — 3 generation rounds, mean ± SD (judge Gemma, correct = score ≥ 4)

| | overall (50) | multi_hop (16) | majority overall | majority mh |
|---|:---:|:---:|:---:|:---:|
| hybrid (floor) | 0.347 ± 0.019 | 0.333 ± 0.029 | 0.360 | 0.375 |
| A4B OLD (rule) | 0.280 ± 0.028 | 0.167 ± 0.029 | 0.280 | 0.188 |
| **A4B NEW (weighted+fact)** | 0.340 ± 0.016 | 0.292 ± 0.029 | **0.400** | 0.375 |

## Findings (pilot; n=50, 16 multi_hop — not yet significance-tested)

1. **NEW robustly beats OLD** — overall +0.060 (≈2–3×SD), multi_hop +0.125 (≈4×SD). The
   court-weighted + fact-guided graph repairs the KG edge-precision bottleneck identified in
   Phase 1.
2. **The rule graph is net-negative on real cases** — multi_hop 0.167 vs hybrid 0.333; the
   unpruned `all_offences` edges actively hurt. NEW removes this harm.
3. **NEW ties the hybrid baseline** at answer level (0.340 vs 0.347; majority-vote nudges ahead
   0.400 vs 0.360). Sup@5 doubled at retrieval but the gain does not fully convert to answers —
   the bottleneck is generator synthesis, not retrieval (consistent with Phase-1's reasoning
   limit).

**Robust claim:** the extension turns the KG from a *liability* (rule graph, −0.17 on real
multi-hop) into *parity* with hybrid, with direct retrieval evidence (Sup@5 ×2). A "beats
hybrid" answer-level claim is **not** supported at this n.

## Bug fixed

`DeepInfraFactExtractor` must use `_chat` (not `_chat_json`): Qwen + `response_format=json_object`
returned empty content (reasoning model), so F(q) was always empty and no KG slot was reserved.
`_chat` disables thinking (enable_thinking=False + /no_think + strip); JSON parsed from the reply.

## Layout

`retrieval/` (synthetic A4B-new) · `retrieval_test2_{old,new}/` · `answers_test2_*_r{1,2,3}/` ·
`verdicts_test2_*_r{1,2,3}/` · `retrieval_weighted.json` · `smoke3.jsonl`.

## Remaining (E4)

Full arm set ×3 on test2 (+ KG arms on the main test-175 to confirm no regression) with
McNemar/Holm + paired bootstrap on the NEW−OLD and NEW−hybrid contrasts; τ tuned on dev-80.
