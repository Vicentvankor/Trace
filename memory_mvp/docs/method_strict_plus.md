# Method: Strict Routed Version-Aware Budgeted Memory Selection Plus

## Problem Setup

We consider a long-horizon assistant with an external memory bank:

```text
M = {m_1, m_2, ..., m_n}
```

Each memory item has:

```text
m_i = (id_i, text_i, time_i, cost_i)
```

Given a user query `q` and a memory budget `B`, the goal is to select a subset:

```text
S(q) subset M,  |S(q)| <= B
```

such that the downstream reader model can answer `q` accurately from `S(q)`.

The core hypothesis is:

> Under a fixed memory budget, selecting the right memories can be more important than increasing raw context length.

This is especially true when the memory bank contains stale updates, recent distractors, or redundant high-overlap memories.

## Method Overview

Our current paper-facing method is:

**Strict Routed Version-Aware Budgeted Memory Selection Plus**

The method routes each query-memory-bank pair into one of two selection modes:

1. **Versioned update mode**
   Triggered when the memory bank contains detected old-version records.

2. **Non-versioned retrieval mode**
   Used when no old-version record is detected.

The algorithm is intentionally training-free and inference-time only. It does not modify model weights and can be used with API-only models.

## Routing Rule

We use a lightweight rule-based detector for old-version records. In the current prototype, old-version records include naturalized templates such as:

```text
I found an older note about this question...
There is a previous memory related to this...
Before my latest update, my record for this was...
An outdated profile note mentioned this question...
```

The route is:

```text
if exists m in M such that OldVersionRecord(m):
    use strict versioned selection
else:
    use relevance-heavy fallback
```

This route is deliberately conservative:

- On clean LongMemEval-S500, old-version trigger is `0/500`.
- Therefore, the method does not introduce version-bias into ordinary samples.
- On update-conflict stress, the route activates when stale versions are injected.

## Strict Versioned Selection

When old-version records are detected, the method first removes stale old-version records from the candidate pool:

```text
M_clean = {m in M | not OldVersionRecord(m)}
```

Then it runs version-aware budgeted selection over `M_clean`.

For each candidate memory, the utility is approximated as:

```text
u(m | q, S) =
    alpha * relevance(q, m)
  + beta  * coverage_gain(q, m, S)
  + delta * temporal_score(m)
  - gamma * redundancy(m, S)
```

where:

- `relevance(q, m)` is lexical overlap between the query and memory;
- `coverage_gain(q, m, S)` rewards new query terms covered by `m`;
- `temporal_score(m)` favors newer evidence when the query-memory setting implies current-value retrieval;
- `redundancy(m, S)` penalizes overlap with already selected memories.

Selection is greedy:

```text
S = empty
while |S| < B:
    choose m maximizing u(m | q, S)
    S = S union {m}
```

This is a practical approximation to budgeted utility maximization.

## Relevance-Heavy Fallback

When no old-version records are detected, the method falls back to relevance top-k:

```text
S = top_B memories ranked by relevance(q, m)
```

This fallback was chosen empirically after mixed temporal stress revealed that the earlier coverage fallback was weak for non-versioned multi-session distractors.

On clean LongMemEval-S500:

- `strict_plus@16` is exactly equivalent to `relevance_topk@16`;
- selected-memory mismatch is `0/500`;
- old-version trigger is `0/500`.

## Algorithm

```text
Algorithm: Strict Routed Version-Aware Budgeted Memory Selection Plus

Input:
    query q
    memory bank M
    memory budget B

Output:
    selected memory subset S

1. if OldVersionRecord(m) exists in M:
2.     M_clean <- remove old-version records from M
3.     S <- GreedyVersionedSelect(q, M_clean, B)
4. else:
5.     S <- RelevanceTopK(q, M, B)
6. return S
```

## Complexity

Let:

- `n` be the number of memory items;
- `B` be the memory-count budget;
- `L` be average tokenized memory length.

The old-version detector is linear:

```text
O(n * L)
```

The relevance fallback ranks all memories:

```text
O(n * L + n log n)
```

The greedy versioned selector computes marginal utility for each remaining memory at each selection step:

```text
O(B * n * L)
```

In the MVP setting, `B` is small, typically 4/8/16/32, so this cost is acceptable for API-only experiments.

## Current Empirical Behavior

### Clean LongMemEval-S500

Because no old-version records are detected, strict plus inherits relevance top-k:

| Method | Budget | Judge Acc | EM | F1 |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 16 | 0.3780 | 0.1900 | 0.2551 |
| strict_plus | 16 | 0.3780 | 0.1900 | 0.2551 |

### Naturalized Conflict/Update Stress

| Method | Budget | Judge Acc | EM | F1 | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.4359 | 0.1795 | 0.2472 | 49,349 |
| recency_topk | 32 | 0.5513 | 0.3077 | 0.3489 | 49,349 |
| strict_plus | 16 | 0.5385 | 0.2821 | 0.3366 | 23,710 |

### Mixed Temporal Stress

| Method | Budget | Overall Judge | Knowledge-Update | Multi-Session | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.3141 | 0.4359 | 0.1923 | 33,570 |
| recency_topk | 32 | 0.3462 | 0.5513 | 0.1410 | 46,276 |
| strict_plus | 16 | 0.3462 | 0.5385 | 0.1538 | 14,879 |

## Main Claim

The current supported claim is:

> Strict plus routes between stale-version filtering and relevance-heavy retrieval. It preserves clean behavior, improves update-conflict robustness over brute-force relevance, and matches recency@32 on mixed temporal stress while using about one third of the tokens.

## Limitations

This is still a V2/V3-lite method, not the final main-conference version.

Current limitations:

1. Old-version detection is rule-based.
2. The method does not yet extract general `(entity, attribute, value, time, confidence)` tuples.
3. The budget is memory-count based, not exact token-knapsack based.
4. Multi-session reasoning remains weak in absolute score.
5. The fallback is still lexical relevance, not a learned retriever or semantic embedding model.

## Path Toward V3

The next full method version should replace rule-based old-version detection with a lightweight Versioned Memory Graph:

```text
(entity, attribute, value, time, confidence)
```

Then selection can explicitly reason about:

- current vs historical queries;
- competing values;
- stale facts;
- recent distractors;
- redundancy;
- budgeted utility.

This would turn the MVP heuristic into a more general memory selection framework.
