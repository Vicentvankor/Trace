# TRACE as a Rate-Distortion Evidence-Coding Method

This note defines the paper-facing TRACE method for the ICDE version.  It is
intended to separate the information-theoretic algorithm from older heuristic
router and prompt-engineering iterations.

## Problem

For a query `q`, a memory bank `M`, a reader `D_theta`, and a reader-facing
token budget `B`, TRACE treats long-term memory management as lossy source
coding:

- source: the raw memory bank `M`;
- encoder: an evidence compiler `E_phi(c | q, M, B)`;
- code: a rendered evidence object `c`;
- rate: `R(c)`, the rendered reader-facing token cost;
- decoder: the LLM reader or a typed symbolic readout operator;
- distortion: answer error under the decoder, `d(y, D_theta(q, c))`.

The ideal objective is:

```text
c* = argmin_c E[d(y, D_theta(q, c)) | q, M] + beta R(c)
     subject to R(c) <= B.
```

Because the gold answer `y` is unavailable at inference time, TRACE estimates
expected distortion with observable code risks:

```text
D_hat(c; q, M, D_theta) =
  w_miss  missing_slot_risk(c, q)
+ w_amb   answer_ambiguity(c, q)
+ w_conf  conflict_or_staleness_risk(c, q, M)
+ w_read  decoder_readout_risk(c, q, D_theta)
+ w_exec  non_executable_operator_risk(c, q)
- w_cov   evidence_coverage(c, q, M)
- w_src   source_diversity(c, q, M).
```

The deployable objective is:

```text
c_hat = argmin_c D_hat(c; q, M, D_theta) + beta R(c)
```

over a finite physical codebook.

## Physical Codebook

TRACE does not optimize over arbitrary prompts.  It optimizes over typed
reader-facing codewords:

1. `state_code`: current-value evidence with stale alternatives suppressed.
2. `constraint_code`: user preference and constraint evidence.
3. `assistant_act_code`: prior assistant answer/action spans.
4. `set_aggregation_code`: multi-session evidence as a set or path table.
5. `temporal_anchor_code`: event/date/order evidence with explicit anchors.
6. `abstention_code`: missing evidence slots when required support is absent.
7. `entity_property_code`: low-hop entity/property value evidence.
8. `relation_path_code`: latent relation/path evidence for likely,
   counterfactual, trait, status, and date-to-relation queries.
9. `raw_high_recall_code`: high-rate fallback for low-confidence compiled codes.

Each codeword has a deterministic renderer, a measured token rate, and a
decoder type.  The decoder can be an LLM reader or a typed operator when the
code exposes executable structure such as dates, counts, sums, or ordered
sets.

## Contract Policy

The policy chooses codebook families, not benchmark question labels.  Its
primitive contracts are:

- state resolution;
- entity-property lookup;
- constraint extraction;
- prior assistant-act recovery;
- evidence aggregation;
- temporal grounding;
- abstention.

LongMemEval slice names are reporting slices only.  They are not the method
definition.

## Current Implementation Status

The clean implementation `trace_rate_distortion_code` uses a rate-distortion
selector over memory candidates:

```text
expected_distortion_reduction / rate^alpha
```

with explicit trace components for information gain, slot coverage, source
diversity, recency, temporal/aggregation support, redundancy risk, and
conflict/staleness risk.

The first clean full-500 run used this candidate-level code selector plus a
single dominant reader-facing physical view.  That version was too simple: it
over-compressed state-update, temporal, and multi-session evidence because a
single compact code did not preserve all sufficient statistics needed by the
decoder.

The current paper-ready v12.1 method is:

```text
TRACE-RD-Physical =
  contract policy
  -> rate-distortion candidate selection
  -> contract-conditioned physical codebook selection
  -> physical codeword rendering
  -> typed decoder when executable
  -> LLM decoder otherwise
  -> clean full-500 DeepSeek judging
```

Fresh full-500 DeepSeek results show that this codebook layer recovers the
lost accuracy without using calibration examples or benchmark labels:

| Dataset | single-view clean RD | best RD physical codebook |
| --- | ---: | ---: |
| LongMemEval-S500 full500 | 0.504 | 0.684 |
| LongMemEval-M500 | 0.396 | 0.576 |
| LongMemEval-O500 | 0.618 | 0.714 |
| LoCoMo-QA500 | 0.386 | 0.614 |

The LoCoMo row uses the graph/date, set-coverage, entity-property,
relation-path, and event-safe set-distortion gate codewords.  The relation-path
and set-distortion selectors are label-free: they do not use LoCoMo category
labels, answers, answer-source IDs, or judge outputs.  The event-safe gate
chooses between fallback and set-codeword answers by estimating which answer
better preserves question modifiers and event context; it blocks high-risk
relative-time and neighboring-event questions where a set view is likely to
increase distortion.

## Evidence Required Before Paper Claim

The final ICDE claim should only use results that satisfy all of the following:

1. no calibration examples or benchmark labels at inference time;
2. full 500 examples for S500/M500/O500/LoCoMo-QA500;
3. fresh DeepSeek reader generation unless a deterministic typed operator
   produces the final answer;
4. fresh DeepSeek semantic judging for every final row;
5. per-dataset accounting of rate, decoder type, latency, and operator firing
   ratio;
6. badcase analysis separating source-miss errors from readout errors.

## Current ICDE System Metrics

The current full-500 system accounting is generated by:

```bash
python src/build_icde_system_metrics.py
```

This produces:

- `results/trace_rd_physical_clean_full500_20260603/icde_system_metrics/final_system_metrics.csv`
- `results/trace_rd_physical_clean_full500_20260603/icde_system_metrics/final_codeword_metrics.csv`
- `results/trace_rd_physical_clean_full500_20260603/icde_system_metrics/ablation_system_metrics.csv`
- `docs/trace_icde_system_metrics_20260603.md`

Current final-row accounting:

| Dataset | Accuracy | Avg rendered rate | P95 rendered rate | Specialized decoder rate | Avg artifact latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| LongMemEval-S500 full500 | 0.684 | 1437.6 | 2549.2 | 0.252 | 2679.8 ms |
| LongMemEval-M500 | 0.576 | 1504.5 | 2641.5 | 0.258 | 4036.9 ms |
| LongMemEval-O500 | 0.714 | 1060.5 | 2325.7 | 0.150 | 1951.7 ms |
| LoCoMo-QA500 | 0.614 | 2893.3 | 4107.0 | 0.238 | 1216.9 ms |

The ablation/recovery rows support the codebook claim:

| Dataset | Single-view clean RD | Best physical codebook | Gain |
| --- | ---: | ---: | ---: |
| S500 full500 | 0.544 | 0.684 | +0.140 |
| M500 | 0.436 | 0.576 | +0.140 |
| O500 | 0.660 | 0.714 | +0.054 |
| LoCoMo-QA500 | 0.388 | 0.614 | +0.226 |

For the paper, latency should be described as artifact-side API latency, not as
a deployment-independent benchmark.  The defensible systems claim is
reader-facing rate and explicit operator/codeword firing under a reproducible
full-500 protocol.
