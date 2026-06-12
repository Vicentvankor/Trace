# LoCoMo Targeted Validation

Last updated: 2026-05-21

## Purpose

LoCoMo is used here as a targeted generalization test, not as the main benchmark. LongMemEval remains the primary benchmark because it is closer to assistant memory updates and controlled memory selection.

The LoCoMo question is:

> Does the task-conditioned compiler transfer beyond LongMemEval, especially on temporal questions?

## QA500 Result

Setting:

```text
Dataset: LoCoMo-QA500
Budget: 4096 tokens
Answer model: DeepSeek
Judge model: deepseek-v4-flash
```

| Method | Overall | Single | Temporal | Multi-hop | Open-domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed_bec | 0.4300 | 0.3333 | 0.2967 | 0.4091 | 0.7350 |
| temporal_duration_oracle_route | 0.4520 | 0.3467 | 0.4066 | 0.4091 | 0.7350 |
| TCMC_nonoracle_temporal_router | 0.4480 | 0.3467 | 0.3846 | 0.4091 | 0.7350 |
| TCMC + temporal entity-event graph gate | 0.5040 | 0.3467 | 0.6923 | 0.4091 | 0.7350 |

## Interpretation

The LoCoMo result is useful but narrow:

- Temporal questions improve from 0.2967 to 0.3846 with the first non-oracle temporal router.
- The temporal entity-event graph gate further improves temporal questions to 0.6923.
- Overall accuracy improves to 0.5040 because the graph gate is conservative and preserves non-temporal slices.
- Multi-hop stays flat at 0.4091, so the current method does not solve LoCoMo multi-hop reasoning.

This supports a precise claim:

> TCMC-style task-conditioned readout transfers strongly to LoCoMo temporal questions, but LoCoMo multi-hop requires additional inferential/entity-event chain schemas.

## Bottleneck Taxonomy

On the current LoCoMo non-oracle router, both-wrong samples are still large:

```text
Compared samples: 500
Both wrong: 276
```

Main bottlenecks:

| Bottleneck | Count | Rate |
| --- | ---: | ---: |
| reader_miss | 97 | 0.3514 |
| selector_miss | 79 | 0.2862 |
| operator_miss | 58 | 0.2101 |
| schema_miss | 33 | 0.1196 |
| operator_or_schema_miss | 8 | 0.0290 |
| unknown_evidence_miss | 1 | 0.0036 |

By category:

- LoCoMo temporal both-wrong cases are dominated by `operator_miss`（算子错误）: 48/56 = 85.71%.
- LoCoMo single-hop failures are dominated by `schema_miss`（证据结构缺失）.
- LoCoMo open-domain failures are mostly `selector_miss`（选择器漏证据） and `reader_miss`（阅读器读错）.
- LoCoMo multi-hop failures are mixed: operator/schema plus selector issues.

## Consequence for Long-Term Plan

LoCoMo should not be used to claim broad superiority yet. It should be used to identify the next method requirement:

```text
LoCoMo needs entity-event chain schemas and multi-hop evidence construction,
not just temporal duration readout.
```

This means the next long-term extension should be:

1. `entity-event chain schema`（实体-事件链结构）
2. `multi-hop evidence chain`（多跳证据链）
3. `temporal arithmetic operator`（时间计算算子）
4. conservative router over these schemas
