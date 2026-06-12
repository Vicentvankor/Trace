#!/usr/bin/env bash
set -euo pipefail

cd /home/trace_memory/memory_mvp

set -a
. /home/trace_memory/private/deepseek.env
set +a

export CUDA_VISIBLE_DEVICES=0
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false

ROOT_OUT="results/official_style_baselines_20260526"
DATA="${DATA:-data/processed/longmemeval_s500_heldout450_seed13.jsonl}"
SPLIT_NAME="${SPLIT_NAME:-s500}"
MODEL="${DEEPSEEK_MODEL:-deepseek-v4-flash}"
METHODS=(mem0_vector mem0_graph magma_query_aware)

RETR_DIR="${ROOT_OUT}/${SPLIT_NAME}_retrieval_v3"
ANS_DIR="${ROOT_OUT}/${SPLIT_NAME}_answer_v3"
JUDGE_DIR="${ROOT_OUT}/${SPLIT_NAME}_judge_v3"

mkdir -p "${RETR_DIR}" "${ANS_DIR}" "${JUDGE_DIR}" logs

echo "[official-style-v3] start $(date)"
echo "[official-style-v3] data=${DATA} split=${SPLIT_NAME} model=${MODEL} gpu=${CUDA_VISIBLE_DEVICES}"
echo "[official-style-v3] protocol=full-token-budget/full-render/non-conservative-reader"

/opt/conda/bin/python src/run_official_style_retrieval_baselines.py \
  --data "${DATA}" \
  --output_dir "${RETR_DIR}" \
  --budget 8192 \
  --methods "${METHODS[@]}" \
  --device cuda:0 \
  --batch_size 128 \
  --top_k 30 \
  --top_candidates 0 \
  --selection_cost_mode full \
  --render_mode full

for method in "${METHODS[@]}"; do
  echo "[official-style-v3] answer ${method} $(date)"
  /opt/conda/bin/python src/answer_retrieved_context_predictions.py \
    --retrieval_jsonl "${RETR_DIR}/retrieval_${method}_k8192.jsonl" \
    --output_jsonl "${ANS_DIR}/predictions_${method}_k8192.jsonl" \
    --summary_csv "${ANS_DIR}/summary_${method}_k8192.csv" \
    --model "${MODEL}" \
    --max_workers 32 \
    --request_retries 6 \
    --request_retry_base 1.5 \
    --max_output_tokens 96 \
    --prompt_mode non_conservative

  echo "[official-style-v3] judge ${method} $(date)"
  /opt/conda/bin/python src/judge_predictions.py \
    --predictions "${ANS_DIR}/predictions_${method}_k8192.jsonl" \
    --data "${DATA}" \
    --output_jsonl "${JUDGE_DIR}/judged_${method}_k8192.jsonl" \
    --summary_csv "${JUDGE_DIR}/summary_${method}_k8192.csv" \
    --model "${MODEL}" \
    --max_workers 32 \
    --request_retries 6 \
    --request_retry_base 1.5 \
    --max_output_tokens 80
done

echo "[official-style-v3] finished $(date)"
