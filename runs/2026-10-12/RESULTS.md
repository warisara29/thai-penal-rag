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

---

## E4 — full arm set on test2, 3 rounds (mean ± SD; judge Gemma, correct = score ≥ 4)

| arm | overall | multi_hop (16) |
|-----|--------:|---------------:|
| closed | 0.000±0.000 | 0.000 |
| keyword | 0.313±0.038 | 0.208 |
| dense | 0.280±0.033 | 0.229 |
| pi | 0.240±0.028 | 0.208 |
| hybrid *(baseline)* | 0.353±0.025 | 0.333 |
| hybrid+pi | 0.367±0.025 | 0.333 |
| **hybrid+kg** | **0.400±0.059** | **0.479** |
| pi+kg | 0.340±0.028 | 0.354 |
| hybrid+pi+kg *(A4B, fact-guided)* | 0.333±0.041 | 0.292 |
| ORACLE *(ceiling)* | 0.667±0.025 | 0.750 |

### Contrasts (item = majority-correct ≥2/3; paired bootstrap 10k + McNemar exact)

| contrast | scope | Δ | 95% CI | McNemar p |
|----------|-------|--:|:------:|:---------:|
| hybrid+kg − hybrid | multi_hop | +0.188 | [−0.062, +0.438] | 0.375 |
| hybrid+kg − A4B (B+C) | multi_hop | +0.188 | [−0.062, +0.438] | 0.375 |
| A4B − hybrid | multi_hop | 0.000 | [−0.188, +0.188] | 1.000 |
| A4B(new graph) − A4B(rule) | overall | +0.080 | [−0.020, +0.200] | 0.289 |

### E4 findings (honest)

1. **`hybrid+kg` (B only) is the best real arm** (multi_hop 0.479 vs hybrid 0.333, Δ+0.188 point
   estimate) — the court-weighted graph helps.
2. **Fact-guided traversal (C) is a negative result** — `hybrid+pi+kg` (A4B, B+C) scores multi_hop
   0.292, *below* `hybrid+kg` and *equal to* the hybrid baseline (Δ=0.000). The single fact-filtered
   reserved slot + the non-deterministic fact extractor add noise, not value; plain weighted-KG
   expansion on a hybrid base is better.
3. **Underpowered: nothing is significant at test2's size** (n=16 multi_hop; all CIs straddle 0,
   McNemar p>0.2). The robust evidence for B stays at the structural/retrieval level (95.7% spam
   pruned; Sup@5 doubled). A larger test (main test-175, or an expanded test2) is needed for power.

**Recommendation for the paper:** lead with `hybrid+kg` as the system (court-weighted graph is the
contribution); report fact-guided traversal as a tried-and-rejected ablation, not the headline.

---

## E4b — main test-175, 3 rounds (POWERED; majority-correct ≥2/3; n=151, multi_hop 31)

NEW court-weighted graph + Gemma judge. Non-KG references on the main set carried the usual way.

| arm | overall | multi_hop |
|-----|--------:|----------:|
| closed | 0.000 | 0.000 |
| hybrid *(baseline)* | 0.775 | 0.419 |
| **hybrid+kg (weighted)** | **0.841** | **0.645** |
| hybrid+pi+kg (A4B, fact-guided) | 0.781 | 0.516 |
| ORACLE *(ceiling)* | 0.947 | 0.935 |

### Contrasts (McNemar exact + paired bootstrap 10k)

| contrast | scope | Δ | 95% CI | McNemar p | |
|----------|-------|--:|:------:|:---------:|:--:|
| **hybrid+kg − hybrid** | overall | +0.066 | [+0.013, +0.119] | 0.031 | **SIG** |
| **hybrid+kg − hybrid** | multi_hop | +0.226 | [+0.032, +0.419] | 0.065 | **SIG (bootstrap)** |
| A4B − hybrid | overall | +0.007 | [−0.046, +0.060] | 1.000 | ns |
| hybrid+kg − A4B | overall | +0.060 | [+0.000, +0.119] | 0.078 | ~ |

### Headline (powered, both test sets agree)

1. **The court-weighted graph significantly beats the hybrid baseline** — hybrid+kg +0.066 overall
   (McNemar p=0.031; bootstrap CI excludes 0) and +0.226 on multi_hop (bootstrap-significant).
   Phase-1's hybrid+kg on the rule graph was +0.018 **ns**; court-weighting makes it significant —
   directly fixing the KG edge-precision bottleneck Phase-1 identified.
2. **Fact-guided traversal (C) is a rejected ablation** — A4B (B+C) is not better than baseline
   (+0.007 ns) and loses to plain hybrid+kg; the single fact-filtered reserved slot + the
   non-deterministic fact extractor add noise, not value.
3. Consistent with the test2 pilot: hybrid+kg is the best real arm; C never helps.

**Paper framing:** the contribution is the court-weighted provision graph (hybrid+kg). PageIndex +
fact-guided traversal are reported as tried-and-rejected refinements, not the headline.

---

## E4c — PageIndex isolation (test-175, 3 rounds, majority-correct)

Ran hybrid+pi+kg on the weighted graph with the reranker-gated reserved slot (NO fact-guide), to
separate PageIndex's effect from the fact-guided traversal's.

| arm | overall | multi_hop |
|-----|--------:|----------:|
| hybrid | 0.775 | 0.419 |
| **hybrid+kg** | **0.841** | **0.645** |
| hybrid+pi+kg (no fact-guide) | 0.821 | 0.613 |
| hybrid+pi+kg (fact-guided) | 0.781 | 0.516 |

| contrast | scope | Δ | 95% CI | verdict |
|----------|-------|--:|:------:|:-------:|
| PI+KG(nofact) − hybrid+kg | overall | −0.020 | [−0.073, +0.033] | ns (PageIndex adds nothing) |
| PI+KG(nofact) − hybrid+kg | multi_hop | −0.032 | [−0.194, +0.129] | ns |
| PI+KG(nofact) − hybrid | multi_hop | +0.194 | [+0.032, +0.355] | SIG |
| fact-guided − no-fact | overall | −0.040 | [−0.099, +0.020] | ns but negative (C hurts) |
| fact-guided − no-fact | multi_hop | −0.097 | [−0.290, +0.097] | ns but negative |

**Resolution:** the fact-guided traversal (C), not PageIndex, was dragging A4B down — removing it
lifts hybrid+pi+kg 0.781→0.821 / multi_hop 0.516→0.613. hybrid+pi+kg (done the Phase-1 way, no
fact-guide) is **statistically tied** with hybrid+kg (0.821 vs 0.841, ns) and also beats baseline.
So: PageIndex neither helps nor hurts on top of the court-weighted KG; **fact-guided traversal is
the one rejected component.** Phase-1's hybrid+pi+kg remains a valid system; Phase-2's contribution
is the court-weighted graph (makes the KG significant) + the finding that fact-guiding is not worth it.

---

## E4d — dev-tuned hybrid+pi+kg (no fact-guide) on test-175

Tuned the reserved-slot adaptive gate `kg_tau` on dev-80 (picked τ=0.0: reserve the KG slot only
when its candidate's rerank score ≥ the primary it would displace), then ran on test-175 ×3.

| arm | overall | multi_hop |
|-----|--------:|----------:|
| hybrid | 0.775 | 0.419 |
| hybrid+kg | 0.841 | 0.645 |
| hybrid+pi+kg (always reserve) | 0.821 | 0.613 |
| **hybrid+pi+kg (tuned τ=0)** | 0.808 | **0.645** |

| contrast | scope | Δ | 95% CI | p |
|----------|-------|--:|:------:|:-:|
| tuned − hybrid | multi_hop | +0.226 | [+0.097, +0.387] | 0.016 **SIG** |
| tuned − hybrid+kg | multi_hop | 0.000 | [−0.129, +0.129] | 1.000 |
| tuned − hybrid+kg | overall | −0.033 | [−0.073, +0.007] | 0.227 |

**Outcome:** tuning lifts hybrid+pi+kg's multi_hop 0.613→0.645 — tying hybrid+kg and now
significantly beating the baseline (+0.226, p=0.016). It does NOT make hybrid+pi+kg strictly best:
hybrid+kg and hybrid+pi+kg are statistically tied (overall Δ−0.033 ns, multi_hop 0.000). Integrity
note: dev picked τ=0 on dev-overall, but on test τ=0 helped multi_hop while overall dipped vs
always-reserve (0.808 vs 0.821, ns) — a dev/test gap, reported both ways, not cherry-picked.

**Final paper line:** hybrid+pi+kg (no fact-guide, tuned) is a valid co-best system that
significantly beats the baseline on multi-hop; it is statistically tied with the simpler hybrid+kg.
The contribution is the court-weighted graph (makes both significant); fact-guided traversal is the
one rejected component. Phase-1's hybrid+pi+kg architecture stands.

---

## E4e — COMPLETE 10-arm table, main test-175 (3 rounds; Gemma judge)

overall = mean±SD; multi_hop = majority-correct (n=151, multi_hop=31).
Overall recomputed 2026-11-21 after the expert-review gold corrections (see note below).

| arm | overall | multi_hop |
|-----|--------:|----------:|
| closed *(floor)* | 0.002±0.003 | 0.000 |
| keyword/BM25 | 0.561±0.003 | 0.355 |
| dense | 0.715±0.005 | 0.355 |
| pi (PageIndex) | 0.415±0.019 | 0.387 |
| hybrid *(baseline)* | 0.784±0.006 | 0.419 |
| hybrid+pi | 0.766±0.003 | 0.484 |
| **hybrid+kg** | **0.815±0.016** | **0.645** |
| pi+kg | 0.461±0.016 | 0.516 |
| hybrid+pi+kg *(fact-guided)* | 0.792±0.008 | 0.516 |
| ORACLE *(ceiling)* | 0.932±0.014 | 0.935 |

> **Gold-correction note (2026-11-21).** After the lawyer's ฉบับที่-2 review, 11 eval items were
> corrected and the affected verdicts re-judged (Gemma, corrected gold context for ORACLE). 6 of
> the 9 reference-changed items fall in test-175, none of them multi_hop. Overall correctness shifts
> by ≤0.007 per arm (within the across-round SD); **multi_hop, the arm ordering, and all E4e
> conclusions are unchanged** (hybrid+kg remains the best real arm). Pre-correction overall: keyword
> 0.565, dense 0.720, pi 0.411, hybrid 0.786, hybrid+pi 0.773, hybrid+kg 0.819, pi+kg 0.459,
> fact-guided 0.795, ORACLE 0.932.

### Court-weighting vs rule graph — same judge, apples-to-apples (closes the Phase-1 question)

hybrid+kg under the NEW weighted graph vs the OLD rule graph (both Gemma judge, main test-175):

| scope | new | old | Δ | 95% CI |
|-------|----:|----:|--:|:------:|
| overall | 0.834 | 0.788 | +0.046 | [+0.000, +0.093] |
| **multi_hop** | **0.645** | **0.419** | **+0.226** | **[+0.065, +0.419] (excludes 0)** |

*(new/old overall recomputed 2026-11-21 after the gold corrections: both arms drop 0.007 (0.841→0.834,
0.795→0.788), so Δ is unchanged; multi_hop is untouched — no corrected item is multi_hop. The
court-weighting conclusion is unaffected.)*

This is the clean proof that the improvement is the **court-weighted graph**, not the judge change
(DeepSeek→Gemma): on the same benchmark and judge, weighting lifts hybrid+kg's multi-hop from
0.419→0.645. Reading: hybrid+kg is the best real arm; fact-guided A4B trails it; PageIndex as a
*base* is weak (pi 0.411, pi+kg 0.459 overall) — it only helps as an additive signal (hybrid+pi
multi_hop 0.484 vs hybrid 0.419). Do NOT compare raw numbers to the Phase-1 DeepSeek-judge table.
