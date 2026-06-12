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
DATA="data/processed/longmemeval_s500_heldout450_seed13.jsonl"
MODEL="${DEEPSEEK_MODEL:-deepseek-v4-flash}"
METHODS=(mem0_vector mem0_graph magma_query_aware prism_core)

mkdir -p "${ROOT_OUT}/s500_retrieval" "${ROOT_OUT}/s500_answer" "${ROOT_OUT}/s500_judge" logs

echo "[official-style] start $(date)"
echo "[official-style] data=${DATA} model=${MODEL} gpu=${CUDA_VISIBLE_DEVICES}"

/opt/conda/bin/python src/run_official_style_retrieval_baselines.py \
  --data "${DATA}" \
  --output_dir "${ROOT_OUT}/s500_retrieval" \
  --budget 8192 \
  --methods "${METHODS[@]}" \
  --device cuda:0 \
  --batch_size 128 \
  --top_k 30 \
  --top_candidates 0

for method in "${METHODS[@]}"; do
  echo "[official-style] answer ${method} $(date)"
  /opt/conda/bin/python src/answer_retrieved_context_predictions.py \
    --retrieval_jsonl "${ROOT_OUT}/s500_retrieval/retrieval_${method}_k8192.jsonl" \
    --output_jsonl "${ROOT_OUT}/s500_answer/predictions_${method}_k8192.jsonl" \
    --summary_csv "${ROOT_OUT}/s500_answer/summary_${method}_k8192.csv" \
    --model "${MODEL}" \
    --max_workers 32 \
    --request_retries 6 \
    --request_retry_base 1.5 \
    --max_output_tokens 96

  echo "[official-style] judge ${method} $(date)"
  /opt/conda/bin/python src/judge_predictions.py \
    --predictions "${ROOT_OUT}/s500_answer/predictions_${method}_k8192.jsonl" \
    --data "${DATA}" \
    --output_jsonl "${ROOT_OUT}/s500_judge/judged_${method}_k8192.jsonl" \
    --summary_csv "${ROOT_OUT}/s500_judge/summary_${method}_k8192.csv" \
    --model "${MODEL}" \
    --max_workers 32 \
    --request_retries 6 \
    --request_retry_base 1.5 \
    --max_output_tokens 80
done

echo "[official-style] finished $(date)"
