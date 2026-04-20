# Budgeted Memory Selection MVP

Minimal research prototype for memory selection under fixed budget using DeepSeek API.

## Structure

```text
memory_mvp/
  data/
  src/
  api/
  retrieval/
  prompt/
  eval/
  results/
  notebooks/
```

## Quick Start

1. Set environment:

```bash
export DEEPSEEK_API_KEY="your_key"
# Optional
export DEEPSEEK_MODEL="deepseek-chat"
```

2. Run baselines (first runnable version):

```bash
cd memory_mvp
python src/run_baselines.py \
  --data data/sample_dataset.jsonl \
  --methods full_context recency_topk \
  --budgets 4 8 16 \
  --output_dir results
```

3. Evaluate predictions:

```bash
python src/evaluate_predictions.py \
  --predictions results/predictions_recency_topk_k8.jsonl \
  --report_csv results/summary_manual.csv
```

4. Plot accuracy vs budget:

```bash
python src/plot_accuracy_vs_budget.py \
  --summary_csv results/summary.csv \
  --output_png results/accuracy_vs_budget.png
```

## Notes

- `full_context` runs once per dataset (`budget=all`).
- `recency_topk` runs for each provided `--budgets`.
- For local smoke tests without API calls, add `--mock`.
