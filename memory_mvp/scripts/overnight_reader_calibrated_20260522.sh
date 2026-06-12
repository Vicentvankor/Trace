#!/usr/bin/env bash
set -euo pipefail

START_TS="$(date '+%Y-%m-%d %H:%M:%S')"
DEADLINE_SECONDS="${OVERNIGHT_SECONDS:-21600}"
START_EPOCH="$(date +%s)"
DEADLINE_EPOCH="$((START_EPOCH + DEADLINE_SECONDS))"

OUT_ROOT="results/overnight_20260522_reader_calibrated"
DATA="data/processed/longmemeval_s500_heldout450_seed42.jsonl"
JUDGE_MODEL="${JUDGE_MODEL:-deepseek-v4-flash}"
PY="${PYTHON:-python}"

mkdir -p "$OUT_ROOT"
LOG="$OUT_ROOT/overnight.log"
exec > >(tee -a "$LOG") 2>&1

echo "[start] $START_TS"
echo "[deadline_seconds] $DEADLINE_SECONDS"
echo "[cwd] $(pwd)"

time_left() {
  now="$(date +%s)"
  echo $((DEADLINE_EPOCH - now))
}

stop_if_no_time() {
  left="$(time_left)"
  if [ "$left" -le 300 ]; then
    echo "[stop] less than 5 minutes left: ${left}s"
    "$PY" scripts/summarize_overnight_reader_calibrated.py || true
    exit 0
  fi
}

run_if_missing() {
  target="$1"
  shift
  if [ -s "$target" ]; then
    echo "[skip] exists=$target"
    return 0
  fi
  stop_if_no_time
  echo "[run] $*"
  "$@"
}

judge_one() {
  model_dir="$1"
  method="$2"
  budget="$3"
  pred="$4"
  judge_dir="$OUT_ROOT/$model_dir/judge"
  mkdir -p "$judge_dir"
  judged="$judge_dir/judged_${model_dir}_${method}_k${budget}.jsonl"
  summary="$judge_dir/judged_${model_dir}_${method}_k${budget}_summary.csv"
  run_if_missing "$summary" "$PY" src/judge_predictions.py \
    --data "$DATA" \
    --predictions "$pred" \
    --output_jsonl "$judged" \
    --summary_csv "$summary" \
    --model "$JUDGE_MODEL" \
    --max_workers 16 \
    --request_retries 8 \
    --request_retry_base 2.0 \
    --max_output_tokens 96
}

run_budget_for_model() {
  model="$1"
  model_dir="$2"
  workers="$3"
  budgets=("1024" "2048" "8192")

  rel_dir="$OUT_ROOT/$model_dir/relevance_topk"
  mkdir -p "$rel_dir"
  missing=()
  for budget in "${budgets[@]}"; do
    pred="$rel_dir/predictions_relevance_topk_k${budget}.jsonl"
    if [ ! -s "$pred" ]; then
      missing+=("$budget")
    fi
  done
  if [ "${#missing[@]}" -gt 0 ]; then
    stop_if_no_time
    echo "[run] relevance_topk model=$model budgets=${missing[*]}"
    "$PY" src/run_baselines.py \
      --data "$DATA" \
      --methods relevance_topk \
      --budgets "${missing[@]}" \
      --budget_mode token \
      --output_dir "$rel_dir" \
      --model "$model" \
      --max_workers "$workers" \
      --request_retries 8 \
      --request_retry_base 2.0 \
      --max_output_tokens 64
  else
    echo "[skip] relevance_topk model=$model all requested budgets exist"
  fi

  for budget in "${budgets[@]}"; do
    tcmc_dir="$OUT_ROOT/$model_dir/tcmc/k${budget}"
    tcmc_pred="$tcmc_dir/predictions_task_conditioned_memory_compiler_k${budget}.jsonl"
    run_if_missing "$tcmc_pred" "$PY" src/run_routed_compiler.py \
      --data "$DATA" \
      --budget "$budget" \
      --output_dir "$tcmc_dir" \
      --model "$model" \
      --max_workers "$workers" \
      --request_retries 8 \
      --request_retry_base 2.0 \
      --enable_slot_operators \
      --enable_versioned_update_route \
      --versioned_update_policy auto

    rel_pred="$rel_dir/predictions_relevance_topk_k${budget}.jsonl"
    judge_one "$model_dir" "relevance_topk" "$budget" "$rel_pred"
    judge_one "$model_dir" "tcmc" "$budget" "$tcmc_pred"
    "$PY" scripts/summarize_overnight_reader_calibrated.py || true
  done
}

run_bootstrap_for_model() {
  model_dir="$1"
  data="$DATA"
  for budget in 1024 2048 8192; do
    tcmc="results/overnight_20260522_reader_calibrated/$model_dir/judge/judged_${model_dir}_tcmc_k${budget}.jsonl"
    rel="results/overnight_20260522_reader_calibrated/$model_dir/judge/judged_${model_dir}_relevance_topk_k${budget}.jsonl"
    if [ -s "$tcmc" ] && [ -s "$rel" ]; then
      for group in all knowledge-update multi-session temporal-reasoning; do
        if [ "$group" = "all" ]; then
          out="results/overnight_20260522_reader_calibrated/$model_dir/bootstrap_ci_overall_k${budget}.csv"
          run_if_missing "$out" "$PY" src/bootstrap_ci.py \
            --data "$data" \
            --a "$tcmc" \
            --b "$rel" \
            --a_name "${model_dir}_tcmc" \
            --b_name "${model_dir}_relevance" \
            --output_csv "$out" \
            --n_boot 5000 \
            --seed 42
        else
          out="results/overnight_20260522_reader_calibrated/$model_dir/bootstrap_ci_${group}_k${budget}.csv"
          run_if_missing "$out" "$PY" src/bootstrap_ci.py \
            --data "$data" \
            --a "$tcmc" \
            --b "$rel" \
            --a_name "${model_dir}_tcmc" \
            --b_name "${model_dir}_relevance" \
            --filter_group "$group" \
            --output_csv "$out" \
            --n_boot 5000 \
            --seed 42
        fi
      done
    fi
  done
}

"$PY" -m py_compile src/run_routed_compiler.py src/run_baselines.py src/judge_predictions.py src/bootstrap_ci.py scripts/summarize_overnight_reader_calibrated.py

run_budget_for_model "qwen3.5-flash" "qwen_heldout450" 8
run_bootstrap_for_model "qwen_heldout450"

run_budget_for_model "deepseek-chat" "deepseek_heldout450" 16
run_bootstrap_for_model "deepseek_heldout450"

"$PY" scripts/summarize_overnight_reader_calibrated.py
echo "[done] $(date '+%Y-%m-%d %H:%M:%S')"
