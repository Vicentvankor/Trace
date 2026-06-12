# Cross-Model Model-Aware TCMC Summary

Last updated: 2026-05-22

## Purpose

This note freezes the cross-model validation protocol after the S500
calibration-to-heldout result.

The key conclusion is that TCMC generalizes across model families, but one
operator is not universally robust: the current `versioned_update_route`
regresses knowledge-update performance on the formal S500 split for both Qwen
and DeepSeek. Therefore, the deployable cross-model policy is reader-calibrated:

```text
Run a small reader-specific calibration split.
Enable versioned_update_route only if calibration selects it.
Otherwise use TCMC without versioned_update_route.
```

This is now implemented in:

```text
src/run_routed_compiler.py --versioned_update_policy auto
```

`auto` is intentionally conservative and skips the current versioned route.
Use `--versioned_update_policy enabled` only for ablations or after
reader-specific validation.

## Main Cross-Model Result

Dataset:

```text
LongMemEval-S300 stratified
Budget: 4096 tokens
Judge: deepseek-v4-flash
```

| Answer Model | Method | Versioned Policy | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deepseek-chat | relevance_topk | n/a | 0.2333 | 0.1667 | 0.1207 | 0.8400 | 0.0000 | 0.1731 | 0.0536 |
| deepseek-chat | TCMC_nonoracle_v4 | enabled | 0.6667 | 0.7593 | 0.7241 | 0.8400 | 0.3333 | 0.8654 | 0.3571 |
| qwen3.5-flash | relevance_topk | n/a | 0.2433 | 0.1667 | 0.1207 | 0.9000 | 0.0333 | 0.1346 | 0.0714 |
| qwen3.5-flash | TCMC model-aware | disabled | 0.6233 | 0.7037 | 0.7069 | 0.8800 | 0.1333 | 0.8654 | 0.2679 |

## Calibration Protocol

To avoid post-hoc model-specific routing, we use a small stratified calibration split:

```text
Dataset: LongMemEval-S300 stratified
Calibration: 50 examples
Held-out: 250 examples
Seed: 42
```

For each reader model, candidate policies are evaluated on the calibration split.
The selected policy is then reported on the held-out split.

### Qwen3.5-Flash

Candidate policies:

```text
no_versioned
versioned
```

Selection group:

```text
knowledge-update
```

Calibration result:

| Variant | Calibration KU Acc | n |
| --- | ---: | ---: |
| no_versioned | 0.4444 | 9 |
| versioned | 0.0000 | 9 |

Selected policy:

```text
no_versioned
```

Held-out result:

| Variant | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no_versioned | 0.6280 | 0.7556 | 0.6875 | 0.8810 | 0.0800 | 0.8837 | 0.2766 |
| versioned | 0.5360 | 0.2000 | 0.6875 | 0.8810 | 0.0800 | 0.8837 | 0.3191 |

### DeepSeek-Chat

Candidate policies:

```text
routed_bec
tcmc_nonoracle_v4
```

Selection group:

```text
overall
```

Calibration result:

| Variant | Calibration Overall Acc | n |
| --- | ---: | ---: |
| routed_bec | 0.6000 | 50 |
| tcmc_nonoracle_v4 | 0.6800 | 50 |

Selected policy:

```text
tcmc_nonoracle_v4
```

Held-out result:

| Variant | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| routed_bec | 0.5880 | 0.8222 | 0.3958 | 0.8333 | 0.3200 | 0.8837 | 0.2128 |
| tcmc_nonoracle_v4 | 0.6640 | 0.7778 | 0.6875 | 0.8333 | 0.2800 | 0.8837 | 0.3830 |

Calibration artifacts:

```text
results/reader_calibration/qwen35_flash_s50_ku/calibration_report.md
results/reader_calibration/deepseek_chat_s50_overall/calibration_report.md
src/calibrate_reader_policy.py
```

## Formal S500 Calibration-to-Heldout Result

This is the stricter protocol used after the S300 smoke validation.

Dataset:

```text
LongMemEval-S500 stratified
Calibration: 50 examples
Held-out: 450 examples
Seed: 42
Budget: 4096 tokens
Judge: deepseek-v4-flash
```

### Qwen3.5-Flash

Calibration decision:

```text
Selection group: knowledge-update
Selected policy: no_versioned
Calibration KU accuracy:
  no_versioned = 0.5000, n = 8
  versioned    = 0.1250, n = 8
```

Held-out result:

| Method | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 0.2067 | 0.1429 | 0.1333 | 0.9400 | 0.0370 | 0.1429 | 0.0833 |
| model-aware TCMC | 0.5844 | 0.7000 | 0.6333 | 0.9200 | 0.0370 | 0.8889 | 0.2917 |

Absolute gain:

```text
overall: +0.3777
knowledge-update: +0.5571
multi-session: +0.5000
single-session-user: +0.7460
temporal-reasoning: +0.2084
```

The result supports the core cross-model claim: the same task-conditioned
compiler improves a cheaper reader model substantially, but route policy must
be reader-calibrated. The remaining weak slice is `single-session-preference`,
where neither relevance_topk nor model-aware TCMC improves performance.

Artifacts:

```text
data/processed/longmemeval_s500_calibration50_seed42.jsonl
data/processed/longmemeval_s500_heldout450_seed42.jsonl
results/reader_calibration/s500_qwen35_flash_calibration50/policy_select_ku/calibration_report.md
results/reader_calibration/s500_qwen35_flash_heldout450/judge/judged_relevance_topk_k4096_summary.csv
results/reader_calibration/s500_qwen35_flash_heldout450/judge/judged_tcmc_model_aware_k4096_summary.csv
```

### DeepSeek-Chat

Calibration decision:

```text
Selection group: knowledge-update
Selected policy: no_versioned
Calibration KU accuracy:
  no_versioned = 0.3750, n = 8
  versioned    = 0.1250, n = 8
```

Held-out result:

| Method | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 0.1978 | 0.1429 | 0.1250 | 0.9000 | 0.0000 | 0.1587 | 0.0750 |
| TCMC, versioned enabled | 0.5289 | 0.1429 | 0.6583 | 0.8800 | 0.3704 | 0.8889 | 0.3250 |
| model-aware TCMC | 0.6333 | 0.8286 | 0.6583 | 0.8800 | 0.3333 | 0.8889 | 0.3250 |

Absolute gain over relevance_topk:

```text
overall: +0.4355
knowledge-update: +0.6857
multi-session: +0.5333
single-session-user: +0.7302
temporal-reasoning: +0.2500
```

The DeepSeek S500 result is the stronger reason to make the route policy
calibration-backed rather than model-name-backed. A model-name rule learned from
S300 would enable `versioned_update_route` for DeepSeek and lose 10.44 overall
points on held-out S500.

Artifacts:

```text
results/reader_calibration/s500_deepseek_chat_calibration50/policy_select_ku/calibration_report.md
results/reader_calibration/s500_deepseek_chat_heldout450/judge/judged_relevance_topk_k4096_summary.csv
results/reader_calibration/s500_deepseek_chat_heldout450/judge/judged_tcmc_no_versioned_k4096_summary.csv
results/reader_calibration/s500_deepseek_chat_heldout450/judge/judged_tcmc_model_aware_k4096_summary.csv
```

### Paired Bootstrap Confidence Intervals

Paired bootstrap compares model-aware TCMC against relevance_topk on the same
held-out examples.

| Answer Model | Slice | n | Difference | 95% CI |
| --- | --- | ---: | ---: | --- |
| qwen3.5-flash | overall | 450 | +0.3778 | [0.3311, 0.4244] |
| qwen3.5-flash | knowledge-update | 70 | +0.5571 | [0.4429, 0.6714] |
| qwen3.5-flash | multi-session | 120 | +0.5000 | [0.4083, 0.5917] |
| qwen3.5-flash | temporal-reasoning | 120 | +0.2083 | [0.1333, 0.2833] |
| deepseek-chat | overall | 450 | +0.4356 | [0.3889, 0.4822] |
| deepseek-chat | knowledge-update | 70 | +0.6857 | [0.5714, 0.7857] |
| deepseek-chat | multi-session | 120 | +0.5333 | [0.4417, 0.6167] |
| deepseek-chat | temporal-reasoning | 120 | +0.2500 | [0.1750, 0.3333] |

Artifacts:

```text
results/reader_calibration/s500_qwen35_flash_heldout450/bootstrap_ci_overall.csv
results/reader_calibration/s500_qwen35_flash_heldout450/bootstrap_ci_knowledge_update.csv
results/reader_calibration/s500_qwen35_flash_heldout450/bootstrap_ci_multi_session.csv
results/reader_calibration/s500_qwen35_flash_heldout450/bootstrap_ci_temporal_reasoning.csv
results/reader_calibration/s500_deepseek_chat_heldout450/bootstrap_ci_overall.csv
results/reader_calibration/s500_deepseek_chat_heldout450/bootstrap_ci_knowledge_update.csv
results/reader_calibration/s500_deepseek_chat_heldout450/bootstrap_ci_multi_session.csv
results/reader_calibration/s500_deepseek_chat_heldout450/bootstrap_ci_temporal_reasoning.csv
```

## Qwen Versioned-Route Regression

For Qwen3.5-Flash:

| Variant | Overall | KU |
| --- | ---: | ---: |
| TCMC with versioned_update_route | 0.5333 | 0.1667 |
| TCMC without versioned_update_route | 0.6233 | 0.7037 |

Knowledge-update pairwise outcome:

```text
no_versioned correct / versioned wrong: 30
no_versioned wrong / versioned wrong: 15
no_versioned correct / versioned correct: 8
no_versioned wrong / versioned correct: 1
```

Typical failure mode:

```text
Qwen sees the versioned evidence table and becomes overly conservative,
answering INSUFFICIENT even when the non-versioned compiler answers correctly.
```

Regression cases:

```text
results/cross_model_s300_qwen35_flash/analysis/qwen_ku_versioned_regression_cases.md
```

## Recommended Paper Wording

Use the term:

```text
model-aware TCMC
```

and describe it as:

```text
TCMC uses the same task-conditioned compilation pipeline across models, but the
operator route policy is model-aware: operators that empirically regress a
model family are disabled by default unless revalidated. This avoids treating
operator prompts as model-invariant.
```

This supports the broader method claim:

```text
Long-horizon memory systems should compile task-conditioned evidence, and the
compiler should route not only by task type but also by reader-model behavior.
```

## Reproduction Commands

DeepSeek path:

```bash
python src/run_routed_compiler.py \
  --data data/processed/longmemeval_s_300_stratified.jsonl \
  --budget 4096 \
  --output_dir results/cross_model_s300_deepseek_chat/tcmc_model_aware \
  --model deepseek-chat \
  --max_workers 8 \
  --enable_slot_operators \
  --enable_versioned_update_route \
  --versioned_update_policy auto
```

Qwen path:

```bash
python src/run_routed_compiler.py \
  --data data/processed/longmemeval_s_300_stratified.jsonl \
  --budget 4096 \
  --output_dir results/cross_model_s300_qwen35_flash/tcmc_model_aware \
  --model qwen3.5-flash \
  --max_workers 8 \
  --enable_slot_operators \
  --enable_versioned_update_route \
  --versioned_update_policy auto
```

In the Qwen path, `auto` prints a route-policy message and skips `versioned_update_route`.
