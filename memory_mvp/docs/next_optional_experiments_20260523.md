# Next Optional Experiments

Status: optional after the current paper-pass. These are not required for the frozen main claim, but they are useful if we want one more robustness point before submission.

## 1. Third cheap reader at one budget

Purpose: test whether RC-TCMC transfers beyond the two frozen readers without paying for a full budget curve.

Recommended setting:
- data: LongMemEval-S500 held-out split
- budget: 4096 only
- answer reader: a third cheap API reader, if available
- judge: DeepSeek-v4-Flash

Template:

```bash
cd <repo>/memory_mvp

python src/run_routed_compiler.py \
  --data data/processed/longmemeval_s500_heldout450_seed42.jsonl \
  --budget 4096 \
  --output_dir results/third_reader_s500_k4096/<reader_name> \
  --model <reader_model> \
  --enable_slot_operators \
  --versioned_update_policy disabled \
  --max_workers 8 \
  --request_retries 5 \
  --request_retry_base 1.0
```

If the script output is not judged inline, judge it with:

```bash
python src/judge_predictions.py \
  --data data/processed/longmemeval_s500_heldout450_seed42.jsonl \
  --predictions results/third_reader_s500_k4096/<reader_name>/predictions_task_conditioned_memory_compiler_k4096.jsonl \
  --output_jsonl results/third_reader_s500_k4096/<reader_name>/judged_tcmc_k4096.jsonl \
  --summary_csv results/third_reader_s500_k4096/<reader_name>/judged_tcmc_k4096_summary.csv \
  --model deepseek-v4-flash \
  --thinking disabled \
  --max_workers 16 \
  --request_retries 5 \
  --request_retry_base 1.0
```

## 2. LoCoMo supporting check

Purpose: keep LoCoMo as external support, not the main claim. We only need to show where memory evidence construction transfers and where multi-hop inference remains outside scope.

Recommended setting:
- data: LoCoMo QA500 with dates
- budget: 4096 only
- enable relative-time and LoCoMo temporal-duration readout

Template:

```bash
cd <repo>/memory_mvp

python src/run_routed_compiler.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --budget 4096 \
  --output_dir results/locomo_qa500_support_k4096_next \
  --model deepseek-chat \
  --enable_slot_operators \
  --enable_relative_time_normalization \
  --enable_locomo_temporal_duration \
  --locomo_duration_scope all_memory \
  --max_workers 8 \
  --request_retries 5 \
  --request_retry_base 1.0
```

## Decision rule

Run these only if the next paper-pass still leaves an obvious reviewer concern about model specificity or external validity. Otherwise, spend time on writing, figure polish, and appendix organization.
