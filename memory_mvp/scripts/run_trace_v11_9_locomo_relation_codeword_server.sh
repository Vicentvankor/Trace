#!/usr/bin/env bash
set -euo pipefail

# Run TRACE v11.9 LoCoMo relation-codeword evaluation in a network-enabled
# environment.  Requires DEEPSEEK_API_KEY in the environment or .env.local.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DATA="${DATA:-data/processed/locomo_qa_500_with_dates.jsonl}"
FALLBACK="${FALLBACK:-results/trace_v11_3_locomo_set_coverage/cached_judged_trace_v11_3_set_coverage_k4096.final.jsonl}"
OUT_DIR="${OUT_DIR:-results/trace_v11_9_locomo_relation_codeword}"
MODEL="${MODEL:-deepseek-v4-flash}"
MAX_WORKERS="${MAX_WORKERS:-32}"
TARGET_CATEGORY="${TARGET_CATEGORY:-1,2,3,4}"
BUDGET="${BUDGET:-4096}"
MAX_ROWS="${MAX_ROWS:-32}"
SOURCE_SUPPORT_FLOOR="${SOURCE_SUPPORT_FLOOR:-32}"
SUFFIX="${SUFFIX:-category1_4_high_recall_source_floor}"

mkdir -p "$OUT_DIR"

python src/run_locomo_relation_codeword.py \
  --data "$DATA" \
  --fallback_predictions "$FALLBACK" \
  --output_jsonl "$OUT_DIR/selection_only_${SUFFIX}.jsonl" \
  --target_category "$TARGET_CATEGORY" \
  --budget "$BUDGET" \
  --max_rows "$MAX_ROWS" \
  --source_support_floor "$SOURCE_SUPPORT_FLOOR" \
  --max_workers "$MAX_WORKERS" \
  --model "$MODEL" \
  --skip_reader

python src/analyze_locomo_source_coverage.py \
  --data "$DATA" \
  --categories "$TARGET_CATEGORY" \
  --entry \
    trace_v11_3="$FALLBACK" \
    trace_v11_9_relation_high_recall="$OUT_DIR/selection_only_${SUFFIX}.jsonl" \
  --output_csv "$OUT_DIR/source_coverage_comparison_${SUFFIX}.csv" \
  --output_md "$OUT_DIR/source_coverage_comparison_${SUFFIX}.md"

python src/run_locomo_relation_codeword.py \
  --data "$DATA" \
  --fallback_predictions "$FALLBACK" \
  --output_jsonl "$OUT_DIR/predictions_locomo_relation_codeword_${SUFFIX}.jsonl" \
  --target_category "$TARGET_CATEGORY" \
  --budget "$BUDGET" \
  --max_rows "$MAX_ROWS" \
  --source_support_floor "$SOURCE_SUPPORT_FLOOR" \
  --max_workers "$MAX_WORKERS" \
  --request_retries 2 \
  --request_retry_base 0.5 \
  --model "$MODEL" \
  --max_output_tokens 96

python src/judge_predictions.py \
  --data "$DATA" \
  --predictions "$OUT_DIR/predictions_locomo_relation_codeword_${SUFFIX}.jsonl" \
  --output_jsonl "$OUT_DIR/judged_locomo_relation_codeword_${SUFFIX}.jsonl" \
  --summary_csv "$OUT_DIR/judged_locomo_relation_codeword_${SUFFIX}_summary.csv" \
  --model "$MODEL" \
  --max_workers "$MAX_WORKERS" \
  --request_retries 2 \
  --request_retry_base 0.5 \
  --max_output_tokens 80 \
  --overwrite
