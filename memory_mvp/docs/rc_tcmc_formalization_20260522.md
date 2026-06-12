# RC-TCMC Formalization

This document turns the current implementation into a paper-level method statement.

## Problem

Given:

- query `q`
- memory bank `M = {m_1, ..., m_n}`
- reader model `theta`
- token budget `B`

the system must produce an answer `y`.

Naive retrieval solves:

```text
select S subset M by relevance(q, m)
prompt theta with raw S
```

RC-TCMC instead solves:

```text
construct evidence object E
such that cost(E) <= B
and E is useful for reader theta on query q
```

## Objective

Ideal objective:

```text
E* = argmax_E U_theta(q, E)
subject to cost(E) <= B
```

where:

- `E` is not necessarily a raw list of memories;
- `E` may be a table, chain, versioned fact set, temporal event list, or preference recommendation context;
- `U_theta(q, E)` is the reader-conditioned utility of evidence `E`.

Approximate utility:

```text
U_theta(q, E)
  = relevance(q, E)
  + coverage(q, E)
  + temporal_support(q, E)
  + update_consistency(q, E)
  + aggregation_readability(q, E)
  - redundancy(E)
  - stale_conflict(E)
  - reader_mismatch(theta, E)
```

This is the core distinction from retrieval:

> Retrieval optimizes memory similarity; RC-TCMC optimizes reader-usable evidence utility.

## Pipeline

RC-TCMC decomposes the problem:

```text
z = r(q, M)
S = s_z(q, M, B)
E = c_z(q, S)
y = o_z(theta, q, E)
```

Definitions:

- `r`: task router
- `z`: memory operation type
- `s_z`: budgeted selector for route `z`
- `c_z`: evidence compiler for route `z`
- `o_z`: readout operator or reader prompt

## Task Routes

Current routes:

| Route | English | 中文 | Evidence object |
| --- | --- | --- | --- |
| `knowledge-update` | latest/current fact | 知识更新 | personal fact evidence table |
| `multi-session` | aggregation over sessions | 多会话聚合 | evidence chain / operator table |
| `temporal-reasoning` | event/date comparison | 时间推理 | temporal event table |
| `single-session-user` | personal fact | 用户事实 | personal fact evidence table |
| `single-session-assistant` | assistant-produced artifact | 助手产物 | compact evidence snippets |
| `single-session-preference` | preference-conditioned recommendation | 偏好推荐 | preference profile or recommendation schema |
| `abstention` | missing evidence | 拒答 | evidence absence check |

## Budgeted Selector

The selector is not only top-k relevance.

It prioritizes:

```text
score(m | q, z)
  = relevance
  + marginal_coverage
  + route_specific_signal
  - redundancy
  - stale_risk
```

Then it greedily selects under token budget:

```text
maximize score / compact_cost
subject to sum compact_cost <= B
```

Important distinction:

- raw memory token cost can be large;
- compiled evidence cost can be much smaller;
- RC-TCMC therefore tracks compact rendered evidence, not only raw memory length.

## Evidence Compiler

The compiler changes the object passed to the reader.

Examples:

### Personal Fact Evidence Table

Used for:

- knowledge updates
- user facts

Purpose:

> expose latest/current evidence and suppress stale readings.

### Multi-Session Evidence Chain

Used for:

- count questions
- money aggregation
- duration aggregation
- argmax/list-select operations

Purpose:

> turn scattered sessions into countable or comparable rows.

### Temporal Event Table

Used for:

- before/after
- duration
- first/last
- event ordering

Purpose:

> expose event, date, and source memory in a reader-friendly format.

### Preference Recommendation Schema

Used for:

- personalized recommendation questions

Purpose:

> answer the current request using remembered preferences, not merely describe a preference profile.

This is a newly validated direction:

- Qwen preference clean split: 0.1111 -> 0.4074
- DeepSeek preference clean split: 0.3704 -> 0.4815

## Reader Calibration

Some operators are not universally beneficial.

Observed example:

- forcing the versioned-update route helped in some early experiments;
- on the formal S500 heldout split it regressed knowledge-update accuracy for both Qwen and DeepSeek;
- calibration selected the conservative no-versioned policy.

Therefore RC-TCMC uses:

```text
policy_theta = calibrate(theta, small calibration split)
```

This turns route/operator enabling into a reader-specific decision.

## Key Claims

### Claim 1

Long context is not equivalent to memory.

Evidence:

```text
RC-TCMC@2048 > relevance_topk@8192
```

for both Qwen3.5-Flash and DeepSeek-Chat.

### Claim 2

Memory selection quality is better described as evidence compilation quality.

Evidence:

- largest component gain comes from relevance selection -> budgeted evidence coverage;
- additional gains come from task-conditioned compiler and calibrated routing.

### Claim 3

Reader calibration is necessary.

Evidence:

- forced versioned route regresses S500;
- calibration avoids the route and improves heldout accuracy.

### Claim 4

Different memory tasks require different evidence objects.

Evidence:

- knowledge-update and user facts benefit from personal fact tables;
- multi-session benefits from evidence chains/operators;
- preference needs recommendation-oriented readout;
- temporal needs event/date tables and remains the key weak slice.

## How This Differs from RAG

RAG:

```text
retrieve documents -> append to prompt
```

RC-TCMC:

```text
route memory task
select evidence under budget
compile task-conditioned evidence object
calibrate operator to reader
answer with reader-specific readout
```

The contribution is therefore not a new embedding retriever.

The contribution is:

> a framework and empirical protocol showing that long-horizon assistant memory should be optimized as task-conditioned evidence compilation under a token budget.

## Paper Contributions

Recommended final contribution wording:

1. We formulate long-horizon assistant memory as reader-calibrated evidence compilation under token budgets.
2. We propose RC-TCMC, a training-free inference-time framework that routes, selects, compiles, and reads memory evidence.
3. We show that RC-TCMC substantially outperforms relevance top-k across two reader models on LongMemEval-S500, with positive paired bootstrap CIs.
4. We provide controlled stress and LoCoMo analyses showing where the method generalizes and where future memory operators are still needed.

## Current Limitations

1. Preference recommendation is promising but not yet part of the frozen main table.
2. Temporal reasoning improves but absolute accuracy remains modest.
3. LoCoMo improvement is strongest on temporal slice; overall gain needs stronger evidence.
4. Current routers are heuristic, not learned.
5. Human judge validation exists only as a small audit and should be formalized in appendix.
