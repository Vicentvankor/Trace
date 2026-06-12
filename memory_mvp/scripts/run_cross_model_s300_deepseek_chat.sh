#!/usr/bin/env bash
set -euo pipefail

# Cross-model validation entrypoint.
# Answer model: deepseek-chat
# Judge model: deepseek-v4-flash
# Dataset: LongMemEval-S300 stratified subset

DATA="data/processed/longmemeval_s_300_stratified.jsonl"
OUT_ROOT="results/cross_model_s300_deepseek_chat"
BUDGET="4096"
ANSWER_MODEL="${ANSWER_MODEL:-deepseek-chat}"
JUDGE_MODEL="${JUDGE_MODEL:-deepseek-v4-flash}"
MAX_WORKERS="${MAX_WORKERS:-16}"
JUDGE_WORKERS="${JUDGE_WORKERS:-8}"

mkdir -p "${OUT_ROOT}"

python src/run_baselines.py \
  --data "${DATA}" \
  --methods relevance_topk routed_bec \
  --budgets "${BUDGET}" \
  --output_dir "${OUT_ROOT}/baselines" \
  --model "${ANSWER_MODEL}" \
  --max_workers "${MAX_WORKERS}" \
  --request_retries 5 \
  --request_retry_base 1.0

python src/run_routed_compiler.py \
  --data "${DATA}" \
  --budget "${BUDGET}" \
  --output_dir "${OUT_ROOT}/tcmc_compiler" \
  --model "${ANSWER_MODEL}" \
  --enable_slot_operators \
  --enable_versioned_update_route \
  --max_workers "${MAX_WORKERS}" \
  --request_retries 5 \
  --request_retry_base 1.0

mkdir -p "${OUT_ROOT}/judge"

python src/judge_predictions.py \
  --data "${DATA}" \
  --predictions "${OUT_ROOT}/baselines/predictions_relevance_topk_k${BUDGET}.jsonl" \
  --output_jsonl "${OUT_ROOT}/judge/judged_relevance_topk_k${BUDGET}.jsonl" \
  --summary_csv "${OUT_ROOT}/judge/judged_relevance_topk_k${BUDGET}_summary.csv" \
  --model "${JUDGE_MODEL}" \
  --max_workers "${JUDGE_WORKERS}" \
  --request_retries 8 \
  --request_retry_base 2.0

python src/judge_predictions.py \
  --data "${DATA}" \
  --predictions "${OUT_ROOT}/baselines/predictions_routed_bec_k${BUDGET}.jsonl" \
  --output_jsonl "${OUT_ROOT}/judge/judged_routed_bec_k${BUDGET}.jsonl" \
  --summary_csv "${OUT_ROOT}/judge/judged_routed_bec_k${BUDGET}_summary.csv" \
  --model "${JUDGE_MODEL}" \
  --max_workers "${JUDGE_WORKERS}" \
  --request_retries 8 \
  --request_retry_base 2.0

python src/judge_predictions.py \
  --data "${DATA}" \
  --predictions "${OUT_ROOT}/tcmc_compiler/predictions_task_conditioned_memory_compiler_versioned_update_k${BUDGET}.jsonl" \
  --output_jsonl "${OUT_ROOT}/judge/judged_tcmc_nonoracle_v4_k${BUDGET}.jsonl" \
  --summary_csv "${OUT_ROOT}/judge/judged_tcmc_nonoracle_v4_k${BUDGET}_summary.csv" \
  --model "${JUDGE_MODEL}" \
  --max_workers "${JUDGE_WORKERS}" \
  --request_retries 8 \
  --request_retry_base 2.0

echo "[done] Cross-model S300 validation written to ${OUT_ROOT}"
