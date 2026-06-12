# Current Result Freeze

Freeze date: 2026-05-22

Method name:

```text
Reader-Calibrated Task-Conditioned Memory Compilation (RC-TCMC)
```

中文名：

```text
读者校准的任务条件记忆证据编译
```

## Main Protocol

Dataset:

```text
LongMemEval-S500
```

Split:

```text
calibration = 50
heldout = 450
seed = 42
```

Readers:

```text
Qwen3.5-Flash
DeepSeek-Chat
```

Judge:

```text
DeepSeek-v4-Flash
```

Budgets:

```text
1024 / 2048 / 4096 / 8192 tokens
```

## Frozen Main Table at 4096 Tokens

| Reader | Method | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-Flash | relevance top-k | 0.2067 | 0.1429 | 0.1333 | 0.9400 | 0.0370 | 0.1429 | 0.0833 |
| Qwen3.5-Flash | RC-TCMC | 0.5844 | 0.7000 | 0.6333 | 0.9200 | 0.0370 | 0.8889 | 0.2917 |
| DeepSeek-Chat | relevance top-k | 0.1978 | 0.1429 | 0.1250 | 0.9000 | 0.0000 | 0.1587 | 0.0750 |
| DeepSeek-Chat | RC-TCMC | 0.6333 | 0.8286 | 0.6583 | 0.8800 | 0.3333 | 0.8889 | 0.3250 |

## Budget Curve

| Reader | Budget | Relevance top-k | RC-TCMC | Delta |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-Flash | 1024 | 0.1244 | 0.3511 | +0.2267 |
| Qwen3.5-Flash | 2048 | 0.1622 | 0.5289 | +0.3667 |
| Qwen3.5-Flash | 4096 | 0.2067 | 0.5844 | +0.3777 |
| Qwen3.5-Flash | 8192 | 0.3089 | 0.5822 | +0.2733 |
| DeepSeek-Chat | 1024 | 0.1200 | 0.3511 | +0.2311 |
| DeepSeek-Chat | 2048 | 0.1622 | 0.5489 | +0.3867 |
| DeepSeek-Chat | 4096 | 0.1978 | 0.6333 | +0.4355 |
| DeepSeek-Chat | 8192 | 0.3089 | 0.6178 | +0.3089 |

Budget efficiency claim:

```text
RC-TCMC@2048 > relevance@8192 for both readers.
```

## Bootstrap CI

At 4096 tokens:

| Reader | Slice | Delta | 95% CI |
| --- | --- | ---: | --- |
| Qwen3.5-Flash | overall | +0.3778 | [0.3311, 0.4244] |
| Qwen3.5-Flash | knowledge-update | +0.5571 | [0.4429, 0.6714] |
| Qwen3.5-Flash | multi-session | +0.5000 | [0.4083, 0.5917] |
| Qwen3.5-Flash | temporal-reasoning | +0.2083 | [0.1333, 0.2833] |
| DeepSeek-Chat | overall | +0.4356 | [0.3889, 0.4822] |
| DeepSeek-Chat | knowledge-update | +0.6857 | [0.5714, 0.7857] |
| DeepSeek-Chat | multi-session | +0.5333 | [0.4417, 0.6167] |
| DeepSeek-Chat | temporal-reasoning | +0.2500 | [0.1750, 0.3333] |

## Frozen Artifacts

Main summary:

```text
results/overnight_20260522_reader_calibrated/summary.md
results/overnight_20260522_reader_calibrated/summary.csv
```

Budget curve figure:

```text
results/overnight_20260522_reader_calibrated/reader_calibrated_budget_curve.png
results/overnight_20260522_reader_calibrated/reader_calibrated_budget_curve.pdf
```

Paper PDF:

```text
paper/main.pdf
```

Component ablation:

```text
results/paper_freeze_20260521/component_ablation_table.md
results/paper_freeze_20260521/component_ablation_pairwise.md
```

Qualitative cases:

```text
docs/cases_deepseek_tcmc2048_vs_relevance8192.md
docs/cases_qwen_tcmc2048_vs_relevance8192.md
```

## What Is Not Frozen Yet

These are promising but not yet main claims:

1. `preference_recommendation_answer` prompt/operator.
2. LoCoMo external generalization as a main table.
3. Mixed stress release protocol.
4. Third reader model.
5. Full human judge validation appendix.
