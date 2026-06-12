# Formal Method: Task-Conditioned Memory Compiler

Last updated: 2026-05-21

## Problem Setup

For each query `q`（问题）, the assistant has a memory bank:

```text
M = {m_1, m_2, ..., m_n}
```

Each memory has text, timestamp/session metadata, and an estimated token cost:

```text
m_i = (text_i, time_i, session_i, cost_i, meta_i)
```

The system must construct an input context `E`（证据上下文） under a token budget `B`（预算） and then call a frozen answer model `f`:

```text
y_hat = f(q, E)
subject to cost(E) <= B
```

The ideal objective is:

```text
maximize   U(q, E)
subject to cost(E) <= B
```

where `U(q, E)` is expected answer correctness. Since `U` is unknown, the method approximates it with retrieval, coverage, task routing, and task-conditioned evidence schemas.

## Why Relevance Top-k Is Not Enough

`relevance_topk`（相关性 top-k） assumes that useful memory can be found by ranking each memory independently against the query.

This is incomplete for long-horizon assistant memory because different questions require different evidence operations:

- `knowledge update`（知识更新） needs latest valid facts and stale-fact suppression.
- `multi-session aggregation`（多 session 聚合） needs count, sum, duration, argmax, or list selection.
- `temporal reasoning`（时间推理） needs relative-date and event-time resolution.
- `preference`（偏好问题） needs a compact user profile rather than raw sessions.
- `abstention`（拒答） needs evidence absence detection.

Therefore the memory problem is not only:

```text
Which memories are relevant?
```

It is also:

```text
What evidence structure should the reader see for this task?
```

## TCMC Overview

`TCMC`（Task-Conditioned Memory Compiler，任务条件化记忆编译器） decomposes memory use into four stages:

```text
query q, memory bank M
        |
        v
task router r(q, M) -> task z
        |
        v
budgeted selector s_z(q, M, B) -> selected memories S
        |
        v
evidence compiler c_z(q, S) -> structured evidence E_z
        |
        v
readout/operator o_z(q, E_z) -> answer y_hat
```

## Stage 1: Task Router

The router predicts a task family:

```text
z = r(q, M)
```

Current deployable routing is heuristic and non-oracle. It uses query patterns and conservative guards rather than labels or gold answers.

Examples:

- count/sum/duration/argmax questions route to multi-session operators.
- "current", "now", "latest", or explicit update language can route to versioned evidence.
- relative-time LoCoMo questions route to temporal duration readout.
- otherwise, the system falls back to safer evidence coverage / personal fact composition.

The router is essential because unconditional specialist compilers can damage ordinary questions.

## Stage 2: Budgeted Evidence Selection

The selector chooses memories under a token budget:

```text
S_z = s_z(q, M, B)
```

Current implementation uses budgeted evidence coverage rather than pure top-k relevance.

The selection score approximates:

```text
score(m | S, q) =
  relevance(m, q)
  + marginal_coverage(m | S, q)
  - redundancy(m, S)
```

The selected set must satisfy:

```text
sum_{m in S} cost(m) <= B
```

## Stage 3: Evidence Compiler

The compiler transforms selected memories into a task-readable evidence schema:

```text
E_z = c_z(q, S_z)
```

Current schemas include:

- `personal_fact_evidence_table`（个人事实证据表）
- `multi_session_evidence_chain`（多 session 证据链）
- `versioned_evidence_table`（版本化证据表）
- `temporal_duration_readout`（时间跨度读出）
- `preference_profile_composition`（偏好画像组合）
- chronological fallback（按时间顺序 fallback）

This is the central difference from retrieval-only memory systems. The compiler decides how evidence should be shown to the reader.

## Stage 4: Readout / Operator

The answer is produced by either:

1. an LLM reader with task-specific prompt instructions, or
2. a lightweight operator for structured cases.

Current operator/readout types:

- distinct count
- sum money
- sum duration
- argmax / latest value
- versioned latest evidence
- temporal duration

The operator does not replace the LLM globally. It narrows the reader's job when the query has a clear structure.

## Deployable vs Oracle-Like Variants

Use these terms consistently:

- `TCMC_nonoracle_v4`（非 oracle TCMC v4）: deployable method. It does not use gold answers or task labels at inference time.
- `TCMC_oracle_adaptive`（oracle 自适应上界）: upper bound. It uses privileged routing to estimate remaining headroom.

The paper should report both, but claims should focus on the non-oracle variant.

## Current Component Interpretation

Current ablation supports this progression:

```text
relevance_topk
  -> budgeted_evidence_coverage
  -> task_conditioned_compiler
  -> specialist readouts/operators
  -> conservative non-oracle router
```

Important nuance:

- Adding a specialist operator is not always positive.
- The router is necessary to decide when the specialist should apply.
- This is why `TCMC_nonoracle_v4` outperforms `compiler_v2_unconditional`.

## Failure Modes

Remaining failures are classified as:

- `selector_miss`（选择器漏证据）: required evidence is not selected.
- `schema_miss`（证据结构缺失）: evidence is selected but incomplete or not organized into the needed chain.
- `operator_miss`（算子错误）: the operator fires but computes or normalizes incorrectly.
- `reader_miss`（阅读器读错）: evidence is present and readable, but the LLM gives the wrong answer.
- `router_miss`（路由错误）: the query is sent to the wrong schema/operator.

This taxonomy should guide the next version:

```text
V3 should focus on entity-event chains and more robust operator/schema design,
not merely larger context windows.
```
