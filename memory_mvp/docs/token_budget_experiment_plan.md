# Token-Budget Experiment Plan

## Goal

Move the current memory-count result into a real token-budget setting.

Core question:

```text
Under the same memory-token budget, does strict_plus select better evidence than recency or relevance?
```

## Implemented Support

`src/run_baselines.py` now supports:

```text
--budget_mode token
```

Supported token-budget methods:

- `recency_topk`
- `relevance_topk`
- `ours_routed_versioned_strict_plus`

The `budget` field is interpreted as selected-memory-token budget, not total prompt tokens.

Important metrics in `summary.csv`:

- `avg_selected_memory_tokens`: selected memory tokens only;
- `avg_input_tokens`: selected memory tokens plus prompt/question overhead;
- `avg_selected`: average number of memory items selected.

## Smoke Test Already Passed

Command:

```bash
python memory_mvp/src/run_baselines.py \
  --data memory_mvp/data/processed/longmemeval_s_500.jsonl \
  --methods recency_topk relevance_topk ours_routed_versioned_strict_plus \
  --budget_mode token \
  --budgets 2048 \
  --output_dir memory_mvp/results/smoke_token_budget \
  --mock \
  --max_workers 8 \
  --no_progress
```

Expected property:

```text
avg_selected_memory_tokens <= budget
```

## Main Clean S500 Run

From repo root:

```bash
cd memory_mvp

python src/run_baselines.py \
  --data data/processed/longmemeval_s_500.jsonl \
  --methods recency_topk relevance_topk ours_routed_versioned_strict_plus \
  --budget_mode token \
  --budgets 2048 4096 8192 \
  --output_dir results/token_budget_clean_s500 \
  --max_workers 32 \
  --request_retries 5 \
  --request_retry_base 1.0
```

Judge:

```bash
python src/judge_batch.py \
  --results_dir results/token_budget_clean_s500 \
  --max_workers 32
```

## Main Mixed Temporal Run

```bash
cd memory_mvp

python src/run_baselines.py \
  --data data/processed/longmemeval_s500_mixed_temporal_stress.jsonl \
  --methods recency_topk relevance_topk ours_routed_versioned_strict_plus \
  --budget_mode token \
  --budgets 2048 4096 8192 \
  --output_dir results/token_budget_mixed_temporal \
  --max_workers 32 \
  --request_retries 5 \
  --request_retry_base 1.0
```

Judge:

```bash
python src/judge_batch.py \
  --results_dir results/token_budget_mixed_temporal \
  --max_workers 32
```

## What To Look For

The desired paper signal is not just higher absolute accuracy.

Look for:

1. `strict_plus` beats `relevance_topk` on mixed temporal stress at the same token budget.
2. `strict_plus` matches or beats `recency_topk` while using comparable or fewer selected memory tokens.
3. `recency_topk` weakens on the recent-distractor half.
4. Clean S500 does not regress versus relevance top-k.

## If Results Are Weak

Likely reasons:

- LongMemEval memory items are large session chunks, so 2048-token budget may select very few items.
- Token budget without memory chunking is too coarse.
- Mixed temporal stress still partially favors recency on knowledge-update samples.

Next fix:

```text
chunk memory sessions into smaller evidence units
```

That would make token-budget selection a fairer test of the method.
