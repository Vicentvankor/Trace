# TRACE v11.3 Set-Valued Physical Readout

TRACE v11.3 extends the rate-distortion physical codebook with a conservative
set-valued readout.  The change targets a recurring external-benchmark failure:
the selected evidence often contains enough session-local context for a
list/set answer, but the fallback decoder emits a single value or refuses.

## Mechanism

The readout is still part of the same information-compression view.  It uses
the memory bank as the source, a bounded snippet budget as the rate constraint,
and a decoder override only when the candidate reduces an identifiable
set-coverage distortion.

For a question that is detected as set-valued from its surface form, the
operator builds a compact snippet code:

1. Extract content tokens from the question and expand them with a small,
   domain-general synonym table.
2. Score memory snippets by query overlap, source diversity, and local
   value-bearing cues.
3. Render a bounded evidence code with memory ids and snippets.
4. Ask the reader to decode a JSON set answer from the code.
5. Override the fallback only when the candidate is strictly more informative:
   the fallback is empty/insufficient, or the candidate has at least two items
   while the fallback has at most one.

The guard excludes temporal, arithmetic, order, causal, and likelihood
questions.  This keeps the readout from interfering with symbolic temporal
operators or single-slot extraction.

## Results

All summaries below are paired cached evaluations: unchanged rows reuse the
v11.1 judgment, and only actual override rows are newly judged.

| Dataset | Base TRACE | v11.3 | Delta | Overrides | Fixes | Losses |
|---|---:|---:|---:|---:|---:|---:|
| LongMemEval-S500 | 0.7622 | 0.7622 | +0.0000 | 0 | 0 | 0 |
| LongMemEval-M500 | 0.6260 | 0.6280 | +0.0020 | 3 | 1 | 0 |
| LongMemEval-O500 | 0.7500 | 0.7500 | +0.0000 | 0 | 0 | 0 |
| LoCoMo-QA500 | 0.5080 | 0.5380 | +0.0300 | 26 scored, 12 empty-gold conservative | 15 | 0 |

The LoCoMo gain is concentrated in category 1 and category 4 set/list
questions.  Representative fixes include camping locations, instruments,
shelters, yoga types, music events, and named entities that require recovering
multiple values from different snippets.

## Commands

LoCoMo final predictions:

```bash
python src/run_set_coverage_readout.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --fallback_predictions results/trace_v11_1_locomo500_view_policy/rd_view_policy_clean_predictions.jsonl \
  --output_jsonl results/trace_v11_3_locomo_set_coverage/predictions_trace_v11_3_set_coverage_k4096.final.jsonl \
  --max_workers 32 \
  --model deepseek-v4-flash \
  --max_output_tokens 320 \
  --request_retries 5 \
  --request_retry_base 1.0 \
  --snippet_budget 5200
```

M500 final predictions:

```bash
python src/run_set_coverage_readout.py \
  --data data/processed/longmemeval_m_500.jsonl \
  --fallback_predictions results/trace_v11_1_m500_view_policy/rd_view_policy_clean_predictions.jsonl \
  --output_jsonl results/trace_v11_3_m500_set_coverage/predictions_trace_v11_3_set_coverage_k4096.final.jsonl \
  --max_workers 32 \
  --model deepseek-v4-flash \
  --max_output_tokens 320 \
  --request_retries 5 \
  --request_retry_base 1.0 \
  --snippet_budget 5200
```

The cached summaries are:

```text
results/trace_v11_3_locomo_set_coverage/cached_summary.final.csv
results/trace_v11_3_m500_set_coverage/cached_summary.final.csv
```

The cross-dataset audit is rebuilt with:

```bash
python src/build_trace_goal_baseline_audit.py
```

## Interpretation

v11.3 is not a new benchmark-label router.  It is a new physical decoder for a
specific distortion mode: set-valued questions lose information when a compact
view exposes only one value.  The conservative override policy makes the
decoder safe on LongMemEval while recovering multi-value evidence on LoCoMo.
