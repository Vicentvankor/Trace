# BMS-Memory

Research code for budgeted long-term memory selection and TRACE-style task-conditioned memory compilation.

The active project lives in [`memory_mvp/`](memory_mvp/). It contains the runnable Python pipeline, experiment scripts, reproduction notes, and paper artifacts.

## Repository Layout

```text
memory_mvp/
  api/          LLM client wrappers
  data/         Tiny tracked sample dataset only; large datasets are ignored
  docs/         Method notes, experiment protocols, and release notes
  eval/         Evaluation metrics
  paper/        Paper source and selected figures/PDFs
  prompt/       Prompt and memory rendering templates
  retrieval/    Selection and compilation policies
  scripts/      Paper/report utilities and experiment wrappers
  src/          CLI entrypoints for runs, analysis, and operators
```

## Quick Start

```bash
cd memory_mvp
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/run_baselines.py \
  --data data/sample_dataset.jsonl \
  --methods full_context recency_topk \
  --budgets 2 4 \
  --output_dir results/smoke \
  --mock \
  --no_progress
```

API-backed runs read keys from environment variables or `memory_mvp/.env.local`:

```text
DEEPSEEK_API_KEY
DASHSCOPE_API_KEY
```

Copy `memory_mvp/.env.example` for local setup. Do not commit real keys.

## Public Release Notes

Large datasets, processed benchmark splits, external repositories, local environments, and generated experiment outputs are intentionally excluded from Git. The tracked sample dataset is enough for a no-API smoke run; paper-scale reproduction requires restoring the frozen inputs and result directories described in [`memory_mvp/REPRODUCTION.md`](memory_mvp/REPRODUCTION.md).
