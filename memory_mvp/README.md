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
export DEEPSEEK_MODEL="deepseek-v4-flash"
```

2. Run baselines (first runnable version):

```bash
cd memory_mvp
python src/run_baselines.py \
  --data data/sample_dataset.jsonl \
  --methods full_context recency_topk \
  --budgets 4 8 16 \
  --output_dir results \
  --model deepseek-v4-flash \
  --thinking disabled \
  --max_output_tokens 32 \
  --max_workers 8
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

5. Download a benchmark (recommended MVP start: LongBench `qasper`):

```bash
pip install -r requirements.txt
python src/download_benchmark.py \
  --dataset THUDM/LongBench \
  --subset qasper \
  --split test \
  --max_samples 200 \
  --output_dir data/benchmarks
```

### LongMemEval (recommended for this project)

```bash
python src/download_longmemeval.py --output_dir data/benchmarks/longmemeval
```

### LongMemEval preprocessing + 20-sample smoke run

```bash
python src/prepare_longmemeval.py \
  --input_json data/benchmarks/longmemeval/longmemeval_oracle.json \
  --output_jsonl data/processed/test.jsonl \
  --max_samples 20 \
  --sort_by_date

# real API run
python src/run_baselines.py \
  --data data/processed/test.jsonl \
  --methods full_context recency_topk relevance_topk ours_min \
  --budgets 4 8 16 32 \
  --output_dir results/longmemeval20 \
  --prompt_mode strict_answer \
  --model deepseek-v4-flash \
  --thinking disabled \
  --max_output_tokens 32

# local smoke test (no API key required)
python src/run_baselines.py \
  --data data/processed/test.jsonl \
  --methods full_context recency_topk relevance_topk ours_min \
  --budgets 4 8 16 32 \
  --output_dir results/longmemeval20 \
  --prompt_mode strict_answer \
  --mock
```

`ours_min` uses a greedy objective:
`alpha * relevance + beta * recency - gamma * conflict` (normalized by token cost).
Tune with `--ours_alpha --ours_beta --ours_gamma`.

Batch sweep for `ours_min`:

```bash
python src/sweep_ours_min.py \
  --data data/processed/test_200.jsonl \
  --budgets 2 4 \
  --model deepseek-v4-flash \
  --thinking disabled \
  --max_output_tokens 32 \
  --output_root results/ours_sweep \
  --report_csv results/ours_sweep/sweep_report.csv \
  --configs 1.0,0.2,0.8 1.4,0.2,0.4 1.0,0.5,0.6 1.0,0.2,1.0
```

### By-type report + INSUFFICIENT error rates

```bash
python src/analyze_results.py \
  --predictions results/longmemeval20/predictions_full_context_kall.jsonl \
  --data data/processed/test.jsonl \
  --output_csv results/longmemeval20/by_type_full_context.csv
```

### Semantic judge evaluation

Use DeepSeek V4 Flash as a cheaper official-style semantic judge:

```bash
python src/judge_predictions.py \
  --predictions results/v4_flash_20/predictions_full_context_kall.jsonl \
  --data data/processed/test.jsonl \
  --output_jsonl results/v4_flash_20/judged_full_context.jsonl \
  --summary_csv results/v4_flash_20/judged_full_context_summary.csv \
  --model deepseek-v4-flash \
  --thinking disabled \
  --max_output_tokens 80 \
  --max_workers 8
```

## Notes

- `full_context` runs once per dataset (`budget=all`).
- `recency_topk` runs for each provided `--budgets`.
- For local smoke tests without API calls, add `--mock`.
- Use `--max_workers` to control concurrent requests; use `--no_progress` to disable progress bar output.
- Default DeepSeek model is `deepseek-v4-flash`; use `--model deepseek-v4-pro` for the stronger model.
- `--thinking disabled` is the default for short-answer memory QA to reduce output cost.
