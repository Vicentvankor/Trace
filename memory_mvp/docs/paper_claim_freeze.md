# Paper Claim Freeze

Last updated: 2026-05-22

## Working Title

When Long Context Is Not Memory: Task-Conditioned Memory Compilation for Long-Horizon LLM Assistants

## Core Hypothesis

Long-horizon assistant memory is not only bottlenecked by context length or relevance retrieval. Under fixed token budgets, the stronger bottleneck is whether the system constructs task-appropriate evidence for the reader.

In English terms:

- `Long Context`（长上下文）: putting many memories into the prompt.
- `Memory Selection`（记忆选择）: choosing which memories enter the prompt.
- `Evidence Construction`（证据构造）: formatting selected memories into a task-readable structure.
- `Task-Conditioned Compilation`（任务条件化编译）: routing each query to a suitable evidence schema and readout operator.

## Main Claim

We propose `TCMC`（Task-Conditioned Memory Compiler，任务条件化记忆编译器）: a training-free, inference-time memory system that routes each query to a task-conditioned evidence compiler and readout operator under a token budget.

The claim is not simply "select fewer memories." The stronger claim is:

> Memory systems should compile evidence differently for knowledge updates, multi-session aggregation, temporal reasoning, preferences, and abstention. A single relevance top-k or unconditional compiler is structurally insufficient.

## Claims Supported by Current Evidence

1. `Budgeted Evidence Coverage`（预算化证据覆盖） is much stronger than naive `relevance_topk`（相关性 top-k） under the same token budget.

2. `TCMC_nonoracle_v4`（非 oracle 的 TCMC v4） improves over `routed_bec`（路由版预算证据覆盖） on LongMemEval-S500, LongMemEval mixed stress, and cross-model S300.

3. `Unconditional compiler_v2`（无条件 compiler_v2） can hurt ordinary knowledge-update queries. The non-oracle router is necessary because specialist schemas must be applied only when the query actually needs them.

4. On LoCoMo QA500, the temporal operator improves temporal questions, but multi-hop remains unsolved. This supports targeted generalization, not broad SOTA.

## Current Main Numbers

| Setting | Baseline | TCMC / Targeted Method | Difference |
| --- | ---: | ---: | ---: |
| LongMemEval-S500: relevance_topk -> TCMC_nonoracle_v4 | 0.1920 | 0.6240 | +0.4320 |
| LongMemEval-S500: routed_bec -> TCMC_nonoracle_v4 | 0.5380 | 0.6240 | +0.0860 |
| LongMemEval-Mixed-Stress: routed_bec -> TCMC_nonoracle_v4 | 0.4744 | 0.6603 | +0.1859 |
| Cross-model S300: routed_bec -> TCMC_nonoracle_v4 | 0.5900 | 0.6667 | +0.0767 |
| LoCoMo-QA500: routed_bec -> TCMC + temporal graph gate | 0.4300 | 0.5040 | +0.0740 |
| LoCoMo temporal slice: routed_bec -> TCMC + temporal graph gate | 0.2967 | 0.6923 | +0.3956 |

Bootstrap evidence:

- LongMemEval-S500 `TCMC_nonoracle_v4 - compiler_v2`: +0.0920, 95% CI [+0.0640, +0.1220].
- Cross-model S300 `TCMC_nonoracle_v4 - routed_bec`: +0.0767, 95% CI [+0.0367, +0.1167].
- LoCoMo temporal `TCMC + temporal graph gate - previous TCMC temporal router`: +0.3077, 95% CI [+0.1978, +0.4176].

## What We Should Not Claim Yet

- Do not claim SOTA on LongMemEval or LoCoMo.
- Do not claim that longer context always hurts.
- Do not claim that `versioned_update`（版本化更新） always helps.
- Do not claim that TCMC solves LoCoMo multi-hop reasoning. The current LoCoMo gain is temporal-specific.
- Do not claim the method is model-independent until more answer models are run.

## Paper Narrative

The paper should be framed as a systems-and-algorithmic finding:

1. Long-context models can still fail when evidence is unstructured, stale, or task-mismatched.
2. Relevance top-k solves only part of the memory problem.
3. Budgeted evidence coverage improves evidence selection.
4. Task-conditioned compilation improves evidence readability and readout.
5. Conservative routing is required because specialist operators are beneficial only for the right query type.

## Current Best Method Name

Use this as the deployable method name in tables:

```text
TCMC_nonoracle_v4
```

Use this as the method family name in the paper:

```text
Task-Conditioned Memory Compiler (TCMC)
```

## Final Table Freeze for Current Paper Draft

Use the frozen tables under:

```text
results/paper_freeze_20260521/
```

Primary table:

- `final_main_table.md`
- `final_main_table.csv`

Component table:

- `component_ablation_table.md`
- `component_ablation_table.csv`
- `component_ablation_pairwise.md`
- `component_ablation_pairwise.csv`

Budget curve:

- `tcmc_v4_budget_curve.md`
- `tcmc_v4_budget_curve.csv`
- `tcmc_v4_budget_curve.png`

## Frozen Main Results

Use these numbers as the current paper-facing result set:

| Dataset | Method | Role | Overall | Key Slice |
| --- | --- | --- | ---: | --- |
| LongMemEval-S500 | `relevance_topk` | baseline | 0.1920 | temporal 0.0677 |
| LongMemEval-S500 | `routed_bec` | baseline | 0.5380 | multi-session 0.4211 |
| LongMemEval-S500 | `TCMC_nonoracle` | deployable | 0.6240 | multi-session 0.6692 |
| LongMemEval-S500 | `TCMC_oracle_adaptive` | oracle upper bound | 0.6300 | multi-session 0.6767 |
| LongMemEval-Mixed-Stress | `relevance_topk` | baseline | 0.1218 | knowledge-update 0.1538 |
| LongMemEval-Mixed-Stress | `routed_bec` | baseline | 0.4744 | multi-session 0.2949 |
| LongMemEval-Mixed-Stress | `TCMC_nonoracle` | deployable | 0.6603 | multi-session 0.6410 |
| LoCoMo-QA500 | `routed_bec` | baseline | 0.4300 | temporal 0.2967 |
| LoCoMo-QA500 | `TCMC_temporal_entity_event_graph_gate_v2` | deployable | 0.5040 | temporal 0.6923 |

The LoCoMo deployable method should be described as a targeted generalization experiment, not as the same exact `TCMC_nonoracle_v4` router used for LongMemEval.

## Frozen Limitations

The current draft must explicitly state:

1. LoCoMo multi-hop is not solved. Current accuracy remains 0.4091 across `routed_bec`, `tcmc_temporal`, `graph_gate_v1`, and `graph_gate_v2`.
2. The strongest LoCoMo result comes from temporal graph gating; it should support temporal generalization, not broad LoCoMo SOTA.
3. Current cross-model validation supports the direction, but the model set is still limited.
4. The method is training-free and inference-time; it should not be compared as if it were a trained memory model.
