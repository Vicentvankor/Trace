# Experiment Protocol

## Goal

The experiments test the central hypothesis:

> Under a fixed memory budget, memory selection quality matters more than simply increasing the amount of context.

The current experiments focus on LongMemEval-S500 and stress variants designed around update conflicts and temporal distractors.

## Model

Reader model:

```text
deepseek-v4-flash
```

Prompt mode:

```text
strict_answer
```

Generation:

- short final answer only;
- low output token budget;
- no training;
- no model weight updates.

Judging:

- DeepSeek judge using `src/judge_predictions.py`;
- semantic correctness rather than exact match only;
- EM and F1 are still tracked as secondary metrics.

## Data

### Clean LongMemEval-S500

Source:

```text
data/processed/longmemeval_s_500.jsonl
```

Purpose:

- test ordinary long-term memory behavior;
- check whether routing introduces clean-task regression.

Key sanity result:

```text
old-version trigger = 0/500
strict_plus vs relevance selected-memory mismatch:
  k=8:  0/500
  k=16: 0/500
  k=32: 0/500
```

Therefore, on clean S500:

```text
strict_plus == relevance_topk
```

under the current detector.

### Naturalized Conflict/Update Stress

Source:

```text
data/processed/longmemeval_s500_knowledge_update_natural_conflict4.jsonl
```

Construction:

- start from LongMemEval-S500 knowledge-update samples;
- inject 4 stale old-version records per sample;
- use naturalized old-record templates rather than the explicit synthetic marker.

Example templates:

```text
I found an older note about this question...
There is a previous memory related to this...
Before my latest update, my record for this was...
An outdated profile note mentioned this question...
```

Purpose:

- test stale/conflicting memory handling;
- avoid relying only on exact synthetic markers;
- evaluate whether stale filtering beats brute-force relevance retrieval.

### Mixed Temporal Stress

Source:

```text
data/processed/longmemeval_s500_mixed_temporal_stress.jsonl
```

Construction:

- 78 naturalized knowledge-update conflict samples;
- 78 recent-distractor multi-session samples.

Recent distractors:

- selected from non-answer memories from other samples;
- injected at the end of the memory bank;
- designed to make naive recency less reliable.

Purpose:

- test whether the method is only a weak recency heuristic;
- evaluate both update-conflict handling and non-versioned distractor robustness.

## Methods

### Baselines

#### Relevance Top-k

```text
relevance_topk
```

Ranks memories by lexical relevance to the query and selects top-k.

Role:

- standard naive retrieval baseline;
- strong for multi-session distractor cases;
- vulnerable to stale high-overlap records.

#### Recency Top-k

```text
recency_topk
```

Selects the most recent k memories.

Role:

- strong baseline for update-style questions;
- vulnerable to recent distractors and historical queries.

#### Ours Coverage

```text
ours_coverage
```

Greedy coverage selector:

```text
score = relevance + coverage_gain - redundancy
```

Role:

- early V2 baseline;
- useful for clean comparison;
- weak on mixed temporal multi-session distractor stress.

### Main Method

```text
ours_routed_versioned_strict_plus
```

Routing:

```text
if old-version records detected:
    remove stale old-version records
    run version-aware budgeted selection
else:
    run relevance-heavy top-k fallback
```

Role:

- current paper-facing method;
- training-free;
- inference-time only;
- API-compatible.

## Budgets

Current MVP uses memory-count budgets:

```text
k = 16
k = 32
```

Main comparisons:

- `ours_routed_versioned_strict_plus@16`
- `relevance_topk@32`
- `recency_topk@32`

Why this comparison is meaningful:

- ours uses half the memory-count budget;
- in mixed stress, ours also uses far fewer estimated input tokens;
- this directly tests budgeted memory selection.

Future work should switch to exact token budget:

```text
B in {256, 512, 1024, 2048}
```

or a knapsack-style token budget.

## Metrics

Primary:

```text
Judge accuracy
```

Secondary:

```text
Exact match
Token F1
Average input tokens
Average selected memories
Latency
Evidence recall
```

Analysis metrics:

- trigger rate;
- stale record selected count;
- by-type judge accuracy;
- contrastive case counts.

## Main Results

### Clean LongMemEval-S500

| Method | Budget | Judge Acc | EM | F1 | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 16 | 0.3780 | 0.1900 | 0.2551 | 26,642 |
| ours_coverage | 16 | 0.3700 | 0.1760 | 0.2537 | 26,642 |
| strict_plus | 16 | 0.3780 | 0.1900 | 0.2551 | 26,642 |

Interpretation:

- strict_plus does not trigger stale filtering on clean S500;
- clean behavior is inherited from relevance_topk;
- no clean regression under the current detector.

### Naturalized Conflict/Update Stress

| Method | Budget | Judge Acc | EM | F1 | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.4359 | 0.1795 | 0.2472 | 49,349 |
| recency_topk | 32 | 0.5513 | 0.3077 | 0.3489 | 49,349 |
| strict_plus | 16 | 0.5385 | 0.2821 | 0.3366 | 23,710 |

Interpretation:

- strict_plus beats relevance@32 by +10.26 judge points;
- strict_plus nearly matches recency@32;
- strict_plus uses about half the input tokens.

### Mixed Temporal Stress

| Method | Budget | Overall Judge | Knowledge-Update | Multi-Session | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.3141 | 0.4359 | 0.1923 | 33,570 |
| recency_topk | 32 | 0.3462 | 0.5513 | 0.1410 | 46,276 |
| strict_plus | 16 | 0.3462 | 0.5385 | 0.1538 | 14,879 |

Interpretation:

- strict_plus matches recency@32 overall;
- strict_plus uses about one third of recency@32 tokens;
- strict_plus is better than recency on the recent-distractor multi-session half;
- strict_plus remains close to recency on update-conflict.

## Case Study Protocol

We extract contrastive cases:

```text
strict_plus@16 correct, relevance@32 wrong
strict_plus@16 correct, recency@32 wrong
strict_plus@16 wrong, recency@32 correct
```

Current mixed temporal case counts:

| Contrast | Count |
| --- | ---: |
| strict_plus@16 correct, relevance@32 wrong | 18 |
| strict_plus@16 correct, recency@32 wrong | 17 |
| strict_plus@16 wrong, recency@32 correct | 17 |

Case file:

```text
results/analysis/strict_plus_mixed_cases.md
```

## Supported Claim

The current supported claim is:

> Strict plus routes between stale-version filtering and relevance-heavy retrieval. It preserves clean behavior, improves update-conflict robustness over brute-force relevance, and matches recency@32 on mixed temporal stress while using about one third of the tokens.

## What Not To Claim Yet

Do not claim:

- that this solves all long-term memory reasoning;
- that it is a full Versioned Memory Graph;
- that it beats all baselines on all subsets;
- that the old-version detector is general;
- that memory-count budget is equivalent to token budget.

## Next Experiments

### 1. Token Budget Evaluation

Move from memory-count budget to exact token budget.

Recommended budgets:

```text
1024 / 2048 / 4096 / 8192
```

LongMemEval memories are long, so 256/512 may be too small for session-level memories.

### 2. Historical Query Stress

Construct cases where old facts are correct because the query asks about the past.

Purpose:

- ensure strict stale filtering does not erase valid historical evidence;
- test current-vs-historical routing.

### 3. Versioned Memory Graph Prototype

Replace rule-based old-version detection with:

```text
(entity, attribute, value, time, confidence)
```

This is the next step toward a stronger main-conference method.

### 4. Cross-Model Validation

Run at least one additional reader:

- local Qwen 7B / 14B if available;
- another API model if cost permits.

Purpose:

- verify the finding is about memory selection, not only DeepSeek behavior.
