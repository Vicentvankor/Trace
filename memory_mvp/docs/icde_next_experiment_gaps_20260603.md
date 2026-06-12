# ICDE Next Experiment Gaps

This note records the remaining work after switching the paper to the strict
full-500 rate-distortion codebook protocol.

## Current Trusted Rows

| Dataset | Trusted TRACE row | Accuracy | Avg rendered rate | Evidence |
| --- | --- | ---: | ---: | --- |
| LongMemEval-S500 full500 | RD physical codebook v12 | 0.684 | 1437.6 | `results/trace_rd_physical_clean_full500_20260603/s500_full500_fresh_codebook_v12_ku_ms_temp/` |
| LongMemEval-M500 | RD physical codebook v12 | 0.576 | 1504.5 | `results/trace_rd_physical_clean_full500_20260603/m500_fresh_codebook_v12_ku_ms_temp/` |
| LongMemEval-O500 | temporal-date physical view | 0.714 | 1060.5 | `results/trace_rd_physical_clean_full500_20260603/o500_temporal_v4_datefix/` |
| LoCoMo-QA500 | graph/set/entity/relation codebook v12.3 | 0.598 | 2893.3 | `results/trace_rd_physical_clean_full500_20260603/locomo_v12_graph_set_entity_relation_codebook_v3/` |

## Highest-Priority Gaps

1. **Full-500 baseline refresh.**
   The main S500 comparison still mixes frozen comparison artifacts with the
   fresh full-500 TRACE row.  Before submission, rerun full500 raw top-k,
   adaptive raw, reranker, generic compiler, contract-aware compiler, and
   memory-system baselines under the same full500 protocol.

2. **Codeword ablation table.**
   ICDE reviewers will ask which physical codewords matter.  Use the frozen
   artifacts to report clean RD, temporal/datefix, graph/date, set coverage,
   entity-property, and relation-path additions.  The current recovery table is
   enough for development but should become a paper table with paired
   fixes/losses.

3. **System runtime accounting.**
   The current table reports artifact-side API latency.  For a stronger ICDE
   systems claim, add local deterministic encoder latency, memory size scaling,
   and operator-firing time without the final reader API.

4. **LoCoMo remaining boundary.**
   The relation-path codeword raises category 3 to 0.636, but the remaining
   failures are unsupported counterfactual and latent-attribute questions.
   The next method iteration should be a calibrated relational-inference
   operator that separates supported relation traversal from commonsense
   extrapolation.

5. **M500 preference and direct assistant recall.**
   M500 still shows retrieval-heavy systems are competitive on preference and
   assistant recall.  Treat this as a boundary unless a new preference/state
   codeword improves it without harming state resolution.

## Submission Framing

The ICDE claim should be:

> TRACE is a query-time evidence-codebook operator for LLM memory stores.  It
> optimizes a reader-facing physical evidence representation under a rate
> constraint, and its codebook can be instantiated with deterministic,
> learned, or model-based components.

Avoid claiming universal dominance over all memory backends.  The defensible
claim is that a strict rate-distortion evidence-codebook layer improves
reader-facing memory across S500, M500, O500, and LoCoMo, with clear boundaries
where retrieval-heavy or unsupported inferential workloads dominate.
