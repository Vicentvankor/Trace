#!/usr/bin/env bash
set -euo pipefail

cd /home/trace_memory/memory_mvp

set -a
. /home/trace_memory/private/deepseek.env
set +a

ROOT_OUT="results/official_style_baselines_20260526"
DATA="data/processed/longmemeval_s500_heldout450_seed13.jsonl"
MODEL="${DEEPSEEK_MODEL:-deepseek-v4-flash}"
METHODS=(mem0_vector mem0_graph magma_query_aware prism_core)

mkdir -p "${ROOT_OUT}/s500_answer_v2" "${ROOT_OUT}/s500_judge_v2" logs

echo "[official-style-v2-answer-judge] start $(date)"
echo "[official-style-v2-answer-judge] data=${DATA} model=${MODEL}"

for method in "${METHODS[@]}"; do
  echo "[official-style-v2-answer-judge] answer ${method} $(date)"
  /opt/conda/bin/python src/answer_retrieved_context_predictions.py \
    --retrieval_jsonl "${ROOT_OUT}/s500_retrieval_v2/retrieval_${method}_k8192.jsonl" \
    --output_jsonl "${ROOT_OUT}/s500_answer_v2/predictions_${method}_k8192.jsonl" \
    --summary_csv "${ROOT_OUT}/s500_answer_v2/summary_${method}_k8192.csv" \
    --model "${MODEL}" \
    --max_workers 32 \
    --request_retries 6 \
    --request_retry_base 1.5 \
    --max_output_tokens 96

  echo "[official-style-v2-answer-judge] judge ${method} $(date)"
  /opt/conda/bin/python src/judge_predictions.py \
    --predictions "${ROOT_OUT}/s500_answer_v2/predictions_${method}_k8192.jsonl" \
    --data "${DATA}" \
    --output_jsonl "${ROOT_OUT}/s500_judge_v2/judged_${method}_k8192.jsonl" \
    --summary_csv "${ROOT_OUT}/s500_judge_v2/summary_${method}_k8192.csv" \
    --model "${MODEL}" \
    --max_workers 32 \
    --request_retries 6 \
    --request_retry_base 1.5 \
    --max_output_tokens 80
done

echo "[official-style-v2-answer-judge] finished $(date)"
