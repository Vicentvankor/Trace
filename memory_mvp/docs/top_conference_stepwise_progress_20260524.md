# Top-Conference Stepwise Progress

Last updated: 2026-05-24

This note tracks the four reviewer-risk items after switching the paper-facing main result to deployable no-label v3.

## 1. Strong Baselines

Status: mostly closed for raw-context baselines.

Artifacts:

```text
results/reviewer_strong_baselines_20260524/strong_baseline_table.md
results/step1_non_oracle/summary/same_selection_prompt_table.md
results/step1_non_oracle/summary/same_selection_routed_compiled_vs_raw.md
```

Main numbers:

| Method | Budget | Accuracy |
| --- | ---: | ---: |
| relevance top-k | 4096 | 0.1933 |
| recency top-k | 8192 | 0.1400 |
| stale-filtered relevance | 8192 | 0.3022 |
| adaptive stale raw | 8192 | 0.3044 |
| no-label v3 RC-TCMC | 4096 | 0.5200 |
| label-assisted RC-TCMC upper bound | 4096 | 0.5267 |

Same-selection strong prompt control:

| Fixed IDs | Rendering | Accuracy | Rendered tokens |
| --- | --- | ---: | ---: |
| routed selected IDs | raw chronological strict prompt | 0.4733 | 9268.32 |
| routed selected IDs | compiled evidence | 0.5267 | 1482.89 |

Interpretation: stronger raw context and stronger raw prompting do not close the representation gap.

Non-raw compaction baseline added on 2026-05-24:

| Method | Budget | Accuracy |
| --- | ---: | ---: |
| query compaction | 8192 | 0.2756 |
| no-label v3 RC-TCMC | 4096 | 0.5200 |

Pairwise no-label v3 versus query compaction: `123/13` wins/losses. This closes the summarization/compaction objection more directly than raw-context baselines alone.

## 2. Robustness

Status: closed for the deployable no-label v3 row on heldout450 repeated splits.

Artifact:

```text
results/calibration_robustness_20260524/no_label_v3_grid/grid_summary.csv
results/calibration_robustness_20260524/no_label_v3_grid/grid_summary.md
```

Fixed no-label v3 held-out accuracy over five stratified seeds:

| Calibration size | Mean | Std |
| ---: | ---: | ---: |
| 10 | 0.5205 | 0.0036 |
| 25 | 0.5176 | 0.0037 |
| 50 | 0.5165 | 0.0045 |
| 100 | 0.5149 | 0.0079 |

Interpretation: the no-label v3 result is not obviously split-specific. The selected-policy grid can still fluctuate at calibration size 10, but the fixed deployable policy is stable.

## 3. Temporal Boundary

Status: closed as a boundary diagnosis, not solved as an algorithmic capability.

Artifact:

```text
results/temporal_boundary_20260524/no_label_v3_temporal_boundary.md
```

Main temporal numbers:

| Slice | n | No-label v3 | Label-assisted | Both wrong | V3 only | Label only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| temporal all | 120 | 0.2167 | 0.2250 | 92 | 1 | 2 |
| elapsed-time | 55 | 0.0545 | 0.0545 | 52 | 0 | 0 |
| event-ordering | 42 | 0.4048 | 0.4524 | 23 | 0 | 2 |

No-label v3 temporal failure modes:

| Failure mode | Count |
| --- | ---: |
| retrieval miss | 26 |
| evidence present but readout/schema fails | 45 |
| full answer-source coverage but readout fails | 23 |

Interpretation: temporal remains weak, but the main claim is now safe: label assistance barely changes temporal, so the bottleneck is event-time normalization/date arithmetic/readout over the compiled object.

## 4. Evaluation Trust

Status: closed enough for main-paper support.

Artifacts:

```text
results/evaluation_trust_20260524/cross_judge_v3_main_table.md
results/evaluation_trust_20260524/cross_judge_v3_agreement.md
results/evaluation_trust_20260524/heldout450_routed_bec_vs_adaptive_stale8192_model_assisted_audit_250_summary.md
```

Cross-judge results:

| Method | DeepSeek judge | Qwen judge | Agreement |
| --- | ---: | ---: | ---: |
| no-label v3 4096 | 0.5200 | 0.5000 | 0.9578 |
| adaptive stale raw 8192 | 0.3044 | 0.2911 | 0.9778 |

Human-verified audit:

| Metric | Value |
| --- | ---: |
| RC-TCMC judge-audit agreement | 245/250 |
| raw-baseline judge-audit agreement | 245/250 |
| RC-TCMC audit accuracy | 145/250 |
| raw-baseline audit accuracy | 87/250 |

Interpretation: the semantic judge is unlikely to be manufacturing the main trend.

## 5. Generalization Support

Status: improved, but still supporting rather than a new main benchmark claim.

New clean second-reader artifact:

```text
results/generalization_20260524/qwen_reader_no_label_v3_judge/judged_qwen_reader_no_label_v3_k4096_summary.csv
results/generalization_20260524/qwen_no_label_v3_vs_relevance8192_pairwise.md
```

Qwen3.5-Flash as answer reader:

| Method | Budget | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen relevance top-k | 8192 | 0.3089 | 0.4286 | 0.1750 | 0.9200 | 0.0370 | 0.4127 | 0.1250 |
| Qwen no-label v3 | 4096 | 0.4933 | 0.6714 | 0.3917 | 0.9400 | 0.3704 | 0.8571 | 0.1417 |

Pairwise Qwen no-label v3 versus Qwen relevance@8192: `101/18` wins/losses.
Interpretation: the deployable no-label result is not specific to DeepSeek-Chat, but temporal remains weak on Qwen too.

LoCoMo-QA500 targeted diagnostic remains:

| Method | Overall | Temporal | Multi-hop |
| --- | ---: | ---: | ---: |
| routed BEC | 0.4300 | 0.2967 | 0.4091 |
| graph gate v2 | 0.5040 | 0.6923 | 0.4091 |

Interpretation: LoCoMo supports targeted temporal evidence construction, while relation-level multi-hop remains unsolved.

## Current Acceptance Distance

The paper is now closer to a defensible 7/10 than the earlier 5/10 version:

- Deployability gap: largely closed (`0.5200` vs `0.5267`).
- Raw-context baseline objection: mostly closed.
- Same-selection prompt objection: closed.
- Split stability objection: mostly closed for fixed no-label v3.
- Evaluation trust objection: mostly closed.
- Temporal weakness: not solved, but now correctly bounded.

Remaining optional upgrades for a stronger submission:

1. Decide whether to run a larger LongMemEval subset; this is now the main remaining empirical upgrade.
2. Tighten final writing around the evidence-construction claim and keep temporal/multi-hop boundaries explicit.
3. If budget permits, add one more non-DeepSeek reader or a small full-LongMemEval subset, but this is no longer the first blocker.
