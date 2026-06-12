# Paper Skeleton: Budgeted Memory Selection for Long-Horizon LLM Assistants

## Working Title

**When Long Context Is Not Memory: Budgeted Memory Selection for Long-Horizon LLM Assistants**

## One-Sentence Claim

Long-context performance in assistant memory tasks is not only limited by context length; under a fixed budget, selecting temporally valid and non-stale memories can match or outperform larger naive contexts while using fewer tokens.

## Abstract Draft

Long-horizon assistants accumulate large external memory banks across sessions. A common approach is to retrieve the most relevant or most recent memories and place them into the prompt, or to rely on increasingly long context windows. However, long context does not guarantee effective memory use: stale updates, recent distractors, and redundant memories can make larger prompts less reliable and more expensive.

We study budgeted memory selection for long-horizon LLM assistants. Given a query, a memory bank, and a fixed memory budget, the goal is to select a subset of memories that maximizes downstream answer correctness. We introduce a training-free routed selector, **Strict Routed Version-Aware Budgeted Memory Selection Plus**, which detects explicit old-version records, filters stale memories in update-conflict cases, and falls back to relevance-heavy retrieval otherwise. The method is designed for API-only settings and does not require model training.

On LongMemEval-S500 and targeted temporal stress variants, the current prototype preserves clean-task behavior, improves robustness on update-conflict samples over brute-force relevance retrieval, and matches a larger recency baseline on mixed temporal stress while using about one third of the input tokens. These results suggest that memory selection quality is a first-order bottleneck for long-horizon assistant memory.

## 1. Introduction

### Motivation

Long-context LLMs make it technically possible to place more history in the prompt, but this does not solve long-term memory by itself. In assistant settings, memory banks contain:

- updated facts where older values are no longer valid;
- recent but irrelevant distractors;
- redundant near-duplicates;
- multi-session evidence that must be selected and composed.

The key question is therefore not only:

```text
Can the model fit all memories?
```

but:

```text
Which memories should enter the limited prompt budget?
```

### Research Question

Under a fixed memory budget, can a budget-aware and temporally aware selection strategy outperform naive top-k baselines and larger unfiltered contexts?

### Current Thesis

Memory selection should be treated as a constrained decision problem:

```text
maximize utility(q, S)
subject to cost(S) <= B
```

where utility depends on relevance, temporal validity, conflict risk, redundancy, and downstream readability.

## 2. Problem Setup

We consider an external memory bank:

```text
M = {m_1, ..., m_n}
```

Each memory item is:

```text
m_i = (id_i, text_i, time_i, cost_i)
```

Given a query `q` and memory budget `B`, the selector returns:

```text
S(q) subset M, |S(q)| <= B
```

The selected memories are inserted into a fixed prompt and passed to a reader LLM.

Current MVP budget:

```text
memory-count budget k
```

Paper-version target budget:

```text
token budget B
```

## 3. Method

### Method Name

**Strict Routed Version-Aware Budgeted Memory Selection Plus**

### Intuition

Different memory banks require different selection behavior:

- If old-version records exist, blindly selecting high-overlap memories can include stale evidence.
- If no old-version records exist, relevance top-k is a stronger fallback than coverage-only selection.

The method therefore routes between stale-aware selection and relevance-heavy retrieval.

### Routing

```text
if exists m in M such that OldVersionRecord(m):
    use strict versioned selection
else:
    use relevance top-k fallback
```

### Strict Versioned Selection

When old-version records are detected:

```text
M_clean = {m in M | not OldVersionRecord(m)}
```

Then greedily select under budget using a version-aware score:

```text
u(m | q, S) =
    alpha * relevance(q, m)
  + beta  * coverage_gain(q, m, S)
  + delta * temporal_score(m)
  - gamma * redundancy(m, S)
```

### Relevance-Heavy Fallback

When no old-version records are detected:

```text
S = top_B memories ranked by relevance(q, m)
```

This fallback is important because the mixed temporal stress set shows that coverage-only fallback is weak for non-versioned multi-session distractors.

### Algorithm

```text
Input: query q, memory bank M, budget B
Output: selected memories S

1. if OldVersionRecord(m) exists in M:
2.     M_clean <- remove old-version records from M
3.     S <- GreedyVersionedSelect(q, M_clean, B)
4. else:
5.     S <- RelevanceTopK(q, M, B)
6. return S
```

## 4. Experimental Setup

### Reader Model

```text
deepseek-v4-flash
```

### Prompt

```text
strict_answer
```

### Data

Clean benchmark:

```text
data/processed/longmemeval_s_500.jsonl
```

Naturalized update-conflict stress:

```text
data/processed/longmemeval_s500_knowledge_update_natural_conflict4.jsonl
```

Mixed temporal stress:

```text
data/processed/longmemeval_s500_mixed_temporal_stress.jsonl
```

### Baselines

- `relevance_topk`
- `recency_topk`
- `ours_coverage`
- `ours_routed_versioned_strict`
- `ours_routed_versioned_strict_plus`

### Metrics

Primary:

- judge accuracy

Secondary:

- exact match
- token F1
- average input tokens
- evidence recall where available
- case-study contrast counts

## 5. Current Results

### Clean LongMemEval-S500

On clean S500, old-version trigger is `0/500`.

Strict plus is exactly equivalent to relevance top-k under the current detector:

```text
k=8:  0/500 selected-memory mismatches
k=16: 0/500 selected-memory mismatches
k=32: 0/500 selected-memory mismatches
```

| Method | Budget | Judge Acc | EM | F1 | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 16 | 0.3780 | 0.1900 | 0.2551 | 26,642 |
| ours_coverage | 16 | 0.3700 | 0.1760 | 0.2537 | 26,642 |
| strict_plus | 16 | 0.3780 | 0.1900 | 0.2551 | 26,642 |

Interpretation:

The route does not hurt clean behavior because it does not activate stale filtering without detected old-version records.

### Naturalized Conflict/Update Stress

| Method | Budget | Judge Acc | EM | F1 | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.4359 | 0.1795 | 0.2472 | 49,349 |
| recency_topk | 32 | 0.5513 | 0.3077 | 0.3489 | 49,349 |
| strict_plus | 16 | 0.5385 | 0.2821 | 0.3366 | 23,710 |

Interpretation:

Strict plus strongly beats brute-force relevance@32 and nearly matches recency@32 while using about half the tokens.

### Mixed Temporal Stress

| Method | Budget | Overall Judge | Knowledge-Update | Multi-Session | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.3141 | 0.4359 | 0.1923 | 33,570 |
| recency_topk | 32 | 0.3462 | 0.5513 | 0.1410 | 46,276 |
| strict_plus | 16 | 0.3462 | 0.5385 | 0.1538 | 14,879 |

Interpretation:

Strict plus matches recency@32 overall while using about 32% of its tokens. It is close to recency on update-conflict and better than recency on the recent-distractor multi-session half.

## 6. Case Studies

Available case report:

```text
results/analysis/strict_plus_mixed_cases.md
```

Mixed temporal contrast counts:

| Contrast | Count |
| --- | ---: |
| strict_plus@16 correct, relevance@32 wrong | 18 |
| strict_plus@16 correct, recency@32 wrong | 17 |
| strict_plus@16 wrong, recency@32 correct | 17 |

These cases should be used to support two qualitative claims:

1. Selection quality can beat larger brute-force retrieval.
2. More memory can hurt when it introduces stale or distracting evidence.

## 7. Supported Claim

The strongest currently supported claim is:

> A lightweight routed selector can preserve clean retrieval behavior, improve robustness to stale update conflicts, and match a larger recency baseline on mixed temporal stress while using substantially fewer tokens.

This is a solid MVP/V2 claim.

It is not yet enough for a main-conference claim by itself.

## 8. What Not To Claim Yet

Do not claim:

- full Versioned Memory Graph has been implemented;
- the method solves general multi-session reasoning;
- the method is model-universal;
- memory-count budget is equivalent to token budget;
- rule-based stale detection is sufficient for real deployment;
- LongMemEval stress variants alone prove broad long-context reasoning gains.

## 9. Limitations

Current limitations:

1. Old-version detection is rule-based.
2. Memory representation is still raw text, not `(entity, attribute, value, time, confidence)`.
3. Budget is memory-count based.
4. Relevance is lexical, not semantic.
5. Multi-session reasoning remains weak in absolute accuracy.
6. Reader-aware composition produced negative results and is not part of the current main method.

## 10. Roadmap To Main-Conference Version

### Short-Term Experiments

1. Token-budget selection:
   - replace memory-count budget with token budget;
   - compare at 1024 / 2048 / 4096 / 8192 tokens.

2. Historical-query stress:
   - create cases where the correct answer is older, not newest;
   - test whether recency fails and routed temporal selection helps.

3. Stronger case studies:
   - selected memories;
   - model prediction;
   - gold answer;
   - why baseline fails.

4. Cross-model check:
   - DeepSeek-V4-Flash;
   - one local 7B model;
   - one stronger reasoning or chat model if budget allows.

### Method Upgrade

Move from rule-based old-version filtering to a Versioned Memory Graph:

```text
(entity, attribute, value, time, confidence)
```

This enables:

- update detection;
- stale suppression;
- historical queries;
- temporal constraints;
- conflict-aware selection.

### Theoretical Framing

Frame selection as budgeted submodular utility maximization:

```text
U(S | q) =
    relevance(S, q)
  + temporal_validity(S, q)
  - conflict_risk(S, q)
  - redundancy(S)
```

subject to:

```text
cost(S) <= B
```

Then use greedy approximation as the practical selector.

## 11. Next Concrete Step

The next implementation step should be:

```text
Token-budget strict_plus selection
```

Reason:

- it aligns directly with the paper's budgeted-memory framing;
- it makes the token-saving claim cleaner;
- it turns the current memory-count MVP into a stronger experimental protocol.

Recommended first run:

```text
clean S500 + mixed temporal stress
budgets: 2048, 4096, 8192
methods: relevance_topk, recency_topk, strict_plus
model: deepseek-v4-flash
```
