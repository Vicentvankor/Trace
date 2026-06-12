# Midterm Validation Status

This document tracks the experiments needed to move from a strong LongMemEval result to a main-conference submission package.

## 1. LoCoMo QA500

Purpose:

> External generalization beyond LongMemEval.

Current status:

| Method | Overall | Single-hop | Temporal | Multi-hop | Open-domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed BEC | 0.4300 | 0.3333 | 0.2967 | 0.4091 | 0.7350 |
| temporal duration oracle route | 0.4520 | 0.3467 | 0.4066 | 0.4091 | 0.7350 |
| non-oracle temporal router | 0.4480 | 0.3467 | 0.3846 | 0.4091 | 0.7350 |
| temporal entity-event graph gate v2 | 0.5040 | 0.3467 | 0.6923 | 0.4091 | 0.7350 |

Bootstrap:

```text
LoCoMo temporal slice:
TCMC_nonoracle_temporal_router - routed_bec = +0.0879
95% CI = [-0.0330, +0.1981]
```

Interpretation:

> LoCoMo is a positive external signal, especially on temporal questions, but not yet a statistically strong main claim. It should be used as supporting evidence unless we further improve non-temporal slices or increase sample/reader coverage.

Next steps:

1. Keep LoCoMo-QA500 as supporting table in the main paper.
2. Add a temporal-slice qualitative example.
3. Do not overclaim overall LoCoMo superiority yet.

## 2. LongMemEval Mixed Stress

Purpose:

> Controlled stress test for conflict, distractors, redundancy, and multi-session aggregation.

Current status:

| Method | Overall | KU | MS |
| --- | ---: | ---: | ---: |
| relevance top-k | 0.1218 | 0.1538 | 0.0897 |
| routed BEC | 0.4744 | 0.6538 | 0.2949 |
| compiler v1 | 0.5833 | 0.6538 | 0.5128 |
| compiler v2 | 0.6474 | 0.6795 | 0.6154 |
| TCMC non-oracle | 0.6603 | 0.6795 | 0.6410 |

Bootstrap:

```text
TCMC_nonoracle_v4 - routed_bec = +0.1859
95% CI = [+0.1026, +0.2692]
```

Interpretation:

> Mixed Stress is currently stronger than LoCoMo as a main-support experiment. It directly validates the paper claim that memory systems fail under stale, distracting, redundant, and scattered evidence.

Next steps:

1. Add stress construction details to appendix.
2. Report per-stress-type breakdown, not only overall.
3. Release deterministic construction scripts and seeds.

## 3. Cross-Model Validation

Purpose:

> Show the method is not reader-specific.

Current frozen readers:

| Reader | relevance@4096 | RC-TCMC@4096 | Delta |
| --- | ---: | ---: | ---: |
| Qwen3.5-Flash | 0.2067 | 0.5844 | +0.3777 |
| DeepSeek-Chat | 0.1978 | 0.6333 | +0.4355 |

Interpretation:

> Cross-reader robustness is currently one of the strongest parts of the paper.

Next steps:

1. Optionally add one cheap third reader at budget=4096 only.
2. Do not run full budget curves for the third reader unless the result is surprising.
3. Report third reader as robustness, not as a model comparison.

## 4. Human Judge Validation

Purpose:

> Reduce risk that semantic judge accuracy is an artifact of DeepSeek-v4-Flash.

Current status:

Existing audit note:

```text
API judge agrees with human labels on 99/100 TCMC predictions and 99/100 baseline predictions.
```

Next steps:

1. Freeze the 100-case audit sample manifest.
2. Include four groups:
   - TCMC only correct
   - baseline only correct
   - both correct
   - both wrong
3. Add appendix table with agreement rate and disagreement examples.

## 5. Current Recommendation

For main-conference readiness, prioritize:

1. Mixed Stress per-type breakdown.
2. Human judge validation appendix.
3. LoCoMo temporal qualitative case.
4. Optional third reader only if cheap and stable.

Do not spend the next iteration on broad new method changes unless they target a clear weak slice such as preference or temporal reasoning.
