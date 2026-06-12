# Results v1

Last updated: 2026-05-22, Asia/Shanghai

This is the current paper-facing Results draft. It is written as a structured outline that can be translated into the final manuscript.

## RQ1: Does task-conditioned memory compilation outperform relevance retrieval under a token budget?

Yes. On LongMemEval-S500, `TCMC_nonoracle_v4` achieves 0.6240 accuracy at the 4096-token budget, compared with 0.5380 for `routed_bec` and 0.1920 for `relevance_topk`.

On LongMemEval-Mixed-Stress, the gap is larger: `TCMC_nonoracle_v4` reaches 0.6603, compared with 0.4744 for `routed_bec` and 0.1218 for `relevance_topk`.

| Dataset | relevance_topk | routed_bec | TCMC_nonoracle_v4 | Oracle-like |
| --- | ---: | ---: | ---: | ---: |
| LongMemEval-S500 | 0.1920 | 0.5380 | 0.6240 | 0.6300 |
| LongMemEval-Mixed-Stress | 0.1218 | 0.4744 | 0.6603 | 0.6603 |

Interpretation:

```text
Relevance retrieval is not enough for long-horizon assistant memory. The main
failure mode is not only missing relevant memories, but presenting stale,
redundant, or task-mismatched evidence to the reader.
```

## RQ2: Does the gain persist across token budgets?

Yes. The budget curve shows that TCMC improves over both relevance top-k and budgeted evidence coverage from 1024 to 8192 tokens.

LongMemEval-S500:

| Budget | relevance_topk | routed_bec | TCMC_nonoracle_v4 |
| ---: | ---: | ---: | ---: |
| 1024 | 0.1160 | 0.2420 | 0.3380 |
| 2048 | 0.1520 | 0.4320 | 0.5240 |
| 4096 | 0.1920 | 0.5380 | 0.6240 |
| 8192 | 0.3060 | 0.5340 | 0.6140 |

LongMemEval-Mixed-Stress:

| Budget | relevance_topk | routed_bec | TCMC_nonoracle_v4 |
| ---: | ---: | ---: | ---: |
| 1024 | 0.0897 | 0.2308 | 0.4103 |
| 2048 | 0.0962 | 0.4038 | 0.5321 |
| 4096 | 0.1218 | 0.4744 | 0.6603 |
| 8192 | 0.2564 | 0.4872 | 0.6603 |

Interpretation:

```text
The benefit is strongest under realistic budgets. Increasing the budget for
relevance_topk does not close the gap, especially under mixed stress.
```

Figure source:

- `results/paper_freeze_20260521/tcmc_v4_budget_curve.png`

## RQ3: Which components matter?

The ablation supports the central design: selection, compilation, and routing all matter, but specialist operators must be routed conservatively.

LongMemEval-S500:

| Component | Accuracy |
| --- | ---: |
| relevance selection | 0.1920 |
| budgeted evidence coverage | 0.5380 |
| task-conditioned compiler | 0.5680 |
| unconditional compiler_v2 | 0.5320 |
| non-oracle router v4 | 0.6240 |
| oracle-like router | 0.6300 |

Mixed-Stress:

| Component | Accuracy |
| --- | ---: |
| relevance selection | 0.1218 |
| budgeted evidence coverage | 0.4744 |
| task-conditioned compiler_v1 | 0.5833 |
| plus versioned update | 0.5962 |
| plus slot operators | 0.6474 |
| plus multi-session router | 0.6603 |
| non-oracle router v4 | 0.6603 |

Key paired bootstrap results:

| Comparison | Diff | 95% CI |
| --- | ---: | ---: |
| S500: TCMC_v4 - compiler_v2 | +0.0920 | [+0.0640, +0.1220] |
| Mixed: compiler_v1 - routed_bec | +0.1090 | [+0.0641, +0.1603] |
| Mixed: slot operators - versioned update | +0.0513 | [+0.0192, +0.0897] |

Interpretation:

```text
The router is not cosmetic. Unconditional compiler_v2 improves some reasoning
types but hurts ordinary knowledge-update questions. TCMC_nonoracle_v4 recovers
these errors by applying specialist schemas only when the query calls for them.
```

## RQ4: Does the method generalize beyond LongMemEval?

Partially. On LoCoMo-QA500, the strongest deployable variant improves overall accuracy from 0.4300 to 0.5040, driven mainly by temporal reasoning.

| Method | Overall | Single-hop | Temporal | Multi-hop | Open-domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed_bec | 0.4300 | 0.3333 | 0.2967 | 0.4091 | 0.7350 |
| TCMC temporal router | 0.4480 | 0.3467 | 0.3846 | 0.4091 | 0.7350 |
| entity-event graph gate v1 | 0.4740 | 0.3333 | 0.5604 | 0.4091 | 0.7250 |
| temporal graph gate v2 | 0.5040 | 0.3467 | 0.6923 | 0.4091 | 0.7350 |

Interpretation:

```text
TCMC generalizes well to temporal assistant memory, but LoCoMo multi-hop remains
unsolved. The method should be claimed as task-conditioned evidence compilation,
not as a full solution to conversational multi-hop inference.
```

## RQ5: Is the gain tied to one answer model?

The current cross-model evidence is positive but still limited. On a LongMemEval-S300 stratified subset, using `deepseek-chat` as answer model and `deepseek-v4-flash` as judge, `TCMC_nonoracle_v4` improves over `routed_bec` by +0.0767 with a 95% paired bootstrap CI of [+0.0367, +0.1167].

| Method | Overall | KU | MS | Temporal |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 0.2333 | 0.1667 | 0.1207 | 0.0536 |
| routed_bec | 0.5900 | 0.7963 | 0.3966 | 0.2143 |
| compiler_v2_unconditional | 0.5600 | 0.1667 | 0.7241 | 0.3571 |
| TCMC_nonoracle_v4 | 0.6667 | 0.7593 | 0.7241 | 0.3571 |

Interpretation:

```text
The gain is not only an artifact of the default answer model. However, the paper
should still describe cross-model validation as preliminary unless expanded to
more models.
```

## Main Takeaways

1. `relevance_topk` is structurally insufficient for long-horizon memory under budget.
2. `budgeted_evidence_coverage` is a strong first step, but evidence still needs task-conditioned compilation.
3. Conservative routing is necessary because specialist readouts are not universally safe.
4. TCMC shows strong gains on LongMemEval and mixed stress, and targeted temporal generalization on LoCoMo.
5. LoCoMo multi-hop remains a boundary case requiring relation-aware inferential readout.

## What Not to Claim

Do not claim:

- SOTA on LongMemEval or LoCoMo;
- that longer context always hurts;
- that TCMC solves all long-context reasoning;
- that LoCoMo multi-hop is solved;
- that the method is fully model-independent.

Safe claim:

```text
TCMC is a training-free, inference-time framework showing that task-conditioned
evidence construction substantially improves long-horizon assistant memory under
token budgets.
```
