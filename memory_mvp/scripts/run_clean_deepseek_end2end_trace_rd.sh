#!/usr/bin/env bash
set -euo pipefail

# Clean end-to-end TRACE run:
# 1) regenerate predictions with the DeepSeek reader;
# 2) rejudge every row with DeepSeek semantic judge using --overwrite;
# 3) write all artifacts under one dated directory.
#
# This script intentionally avoids cached-judge composition and selection-only
# diagnostics, so the resulting summaries can be used as clean main-result
# candidates.

MODEL="${MODEL:-deepseek-v4-flash}"
MAX_WORKERS="${MAX_WORKERS:-32}"
REQUEST_RETRIES="${REQUEST_RETRIES:-6}"
REQUEST_RETRY_BASE="${REQUEST_RETRY_BASE:-0.8}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-128}"
JUDGE_MAX_OUTPUT_TOKENS="${JUDGE_MAX_OUTPUT_TOKENS:-96}"
OUT_ROOT="${OUT_ROOT:-results/clean_deepseek_end2end_full500_20260603}"

mkdir -p "$OUT_ROOT"

run_one() {
  local name="$1"
  local data="$2"
  local out_dir="$OUT_ROOT/$name"
  local pred="$out_dir/predictions_trace_rate_distortion_code_k4096.jsonl"
  local judged="$out_dir/judged_trace_rate_distortion_code_k4096.jsonl"
  local summary="$out_dir/judged_trace_rate_distortion_code_k4096_summary.csv"

  mkdir -p "$out_dir"
  echo "[clean-run] dataset=$name data=$data model=$MODEL workers=$MAX_WORKERS"

  python src/run_baselines.py \
    --data "$data" \
    --methods trace_rate_distortion_code \
    --budgets 4096 \
    --budget_mode token \
    --composition_mode heuristic_routed_bec_v8 \
    --prompt_mode strict_answer \
    --max_output_tokens "$MAX_OUTPUT_TOKENS" \
    --output_dir "$out_dir" \
    --summary_csv "$out_dir/prediction_summary.csv" \
    --max_workers "$MAX_WORKERS" \
    --request_retries "$REQUEST_RETRIES" \
    --request_retry_base "$REQUEST_RETRY_BASE" \
    --model "$MODEL" \
    --fail_fast

  python src/judge_predictions.py \
    --data "$data" \
    --predictions "$pred" \
    --output_jsonl "$judged" \
    --summary_csv "$summary" \
    --max_workers "$MAX_WORKERS" \
    --request_retries "$REQUEST_RETRIES" \
    --request_retry_base "$REQUEST_RETRY_BASE" \
    --max_output_tokens "$JUDGE_MAX_OUTPUT_TOKENS" \
    --model "$MODEL" \
    --overwrite

  echo "[clean-run] summary for $name"
  cat "$summary"
}

run_one "s500_full500" "data/processed/longmemeval_s_500.jsonl"
run_one "m500" "data/processed/longmemeval_m_500.jsonl"
run_one "o500" "data/processed/longmemeval_o_500.jsonl"
run_one "locomo_qa500" "data/processed/locomo_qa_500_with_dates.jsonl"

python - <<'PY'
import csv
from pathlib import Path

root = Path("results/clean_deepseek_end2end_full500_20260603")
rows = []
for path in sorted(root.glob("*/judged_trace_rate_distortion_code_k4096_summary.csv")):
    dataset = path.parent.name
    with path.open() as f:
        for row in csv.DictReader(f):
            if row.get("group") == "overall":
                rows.append(
                    {
                        "dataset": dataset,
                        "n": row.get("n", ""),
                        "judge_accuracy": row.get("judge_accuracy", ""),
                        "errors": row.get("errors", ""),
                        "missing": row.get("missing", ""),
                        "summary": str(path),
                    }
                )
                break

out = root / "clean_end2end_overall_summary.csv"
with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["dataset", "n", "judge_accuracy", "errors", "missing", "summary"])
    writer.writeheader()
    writer.writerows(rows)
print(f"[clean-run] wrote {out}")
print(out.read_text())
PY
