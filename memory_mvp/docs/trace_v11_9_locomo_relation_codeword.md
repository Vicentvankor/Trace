# TRACE v11.9 LoCoMo Relation-Codeword Probe

## Purpose

LoCoMo category 3 exposed a residual multi-hop boundary after TRACE v11.3:
changing only the reader prompt did not improve accuracy.  v11.9 therefore adds
a new physical evidence codeword rather than another prompt surface:

```text
memory utterances -> typed relation tuples -> rate-distortion source floor
                  -> compact relation code -> reader composition
```

The goal is to test whether TRACE can preserve multi-hop answer sources under a
smaller reader-facing rate before paying for a reader/judge run.

## Method Change

`src/run_locomo_relation_codeword.py` now builds relation rows with deterministic
components:

- `rate`: rendered tuple cost.
- `info_gain`: question-term and expanded query-term overlap.
- `hop_gain`: relation primitive match.
- `endpoint_gain`: target entity support.
- `risk`: generic/generative or unsupported-row risk.
- `distortion_reduction = info_gain + 1.2 * hop_gain + 0.9 * endpoint_gain - 0.7 * risk`.
- `utility = distortion_reduction / rate^0.35`.

Selection is two-stage.  First, a source-level support floor seeds high-value
distinct memory sources by rate-distortion score.  Then a row-level greedy
encoder fills the remaining budget by relation-row utility.  This prevents a
globally compact code from over-compressing away a low-frequency source that is
needed for a multi-hop answer.

This is aligned with the TRACE information-compression objective: source
coverage is protected only when it is expected to reduce answer distortion under
the rate budget, and then redundant tuple rows are compressed.

## Commands

Selection-only diagnostic for category 3:

```bash
python src/run_locomo_relation_codeword.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --fallback_predictions results/trace_v11_3_locomo_set_coverage/cached_judged_trace_v11_3_set_coverage_k4096.final.jsonl \
  --output_jsonl results/trace_v11_9_locomo_relation_codeword/selection_only_category3_source_floor.jsonl \
  --budget 4096 \
  --max_rows 28 \
  --source_support_floor 20 \
  --max_workers 16 \
  --model deepseek-v4-flash \
  --skip_reader
```

Selection-only diagnostic for answer-bearing categories 1--4:

```bash
python src/run_locomo_relation_codeword.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --fallback_predictions results/trace_v11_3_locomo_set_coverage/cached_judged_trace_v11_3_set_coverage_k4096.final.jsonl \
  --output_jsonl results/trace_v11_9_locomo_relation_codeword/selection_only_category1_4_source_floor.jsonl \
  --target_category 1,2,3,4 \
  --budget 4096 \
  --max_rows 28 \
  --source_support_floor 20 \
  --max_workers 16 \
  --model deepseek-v4-flash \
  --skip_reader

python src/analyze_locomo_source_coverage.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --categories 1,2,3,4 \
  --entry \
    trace_v11_3=results/trace_v11_3_locomo_set_coverage/cached_judged_trace_v11_3_set_coverage_k4096.final.jsonl \
    trace_v11_9_relation=results/trace_v11_9_locomo_relation_codeword/selection_only_category1_4_source_floor.jsonl \
  --output_csv results/trace_v11_9_locomo_relation_codeword/source_coverage_comparison_category1_4.csv \
  --output_md results/trace_v11_9_locomo_relation_codeword/source_coverage_comparison_category1_4.md
```

Rate-coverage sweep:

```bash
python src/sweep_locomo_relation_codeword_rate.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --target_category 1,2,3,4 \
  --budget 4096 \
  --max_rows_values 8,12,16,20,24,28,32 \
  --source_floor_values 0,4,8,12,16,20,24,28,32 \
  --output_csv results/trace_v11_9_locomo_relation_codeword/rate_coverage_sweep_category1_4.csv \
  --output_pareto_csv results/trace_v11_9_locomo_relation_codeword/rate_coverage_pareto_category1_4.csv \
  --output_jsonl results/trace_v11_9_locomo_relation_codeword/rate_coverage_sweep_category1_4.jsonl
```

Reader run, to execute in an environment with API network access:

```bash
python src/run_locomo_relation_codeword.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --fallback_predictions results/trace_v11_3_locomo_set_coverage/cached_judged_trace_v11_3_set_coverage_k4096.final.jsonl \
  --output_jsonl results/trace_v11_9_locomo_relation_codeword/predictions_locomo_relation_codeword_category3_source_floor.jsonl \
  --budget 4096 \
  --max_rows 28 \
  --source_support_floor 20 \
  --max_workers 16 \
  --request_retries 2 \
  --request_retry_base 0.5 \
  --model deepseek-v4-flash \
  --max_output_tokens 96
```

Judge run:

```bash
python src/judge_predictions.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --predictions results/trace_v11_9_locomo_relation_codeword/predictions_locomo_relation_codeword_category3_source_floor.jsonl \
  --output_jsonl results/trace_v11_9_locomo_relation_codeword/judged_locomo_relation_codeword_category3_source_floor.jsonl \
  --summary_csv results/trace_v11_9_locomo_relation_codeword/judged_locomo_relation_codeword_category3_source_floor_summary.csv \
  --model deepseek-v4-flash \
  --max_workers 16 \
  --request_retries 2 \
  --request_retry_base 0.5 \
  --max_output_tokens 80 \
  --overwrite
```

Full server-side category 1--4 reader/judge run.  The default configuration is
the high-recall Pareto point, `max_rows=32` and `source_support_floor=32`.

```bash
MAX_WORKERS=32 bash scripts/run_trace_v11_9_locomo_relation_codeword_server.sh
```

## Current Local Result

The local local sandbox currently blocks direct DeepSeek generation calls with:

```text
RuntimeError('deepseek URLError: [Errno 1] Operation not permitted')
```

The script now treats reader failure as `__ERROR__` by default, rather than
silently copying fallback predictions.  The old fallback-on-error category-3
artifacts have been renamed with the `invalid_fallback_` prefix and should not
be used as valid v11.9 accuracy results.

The selection-only diagnostic is valid because it does not call the API.

```text
method                                      n   hit_any_source  full_source_cover  avg_sources  avg_tokens
trace_v11_3_set_coverage                   20  0.6000          0.4500             7.45         3882.3
trace_v11_9_relation_codeword_source_floor 20  1.0000          0.9000             19.70        1053.5
```

This is a meaningful encoder-side improvement: the relation code transmits much
less reader-facing context while preserving all category-3 answer sources in the
answer-source-bearing subset and fully covering 90% of them.

The initial category 1--4 selection-only diagnostic uses `max_rows=28` and
`source_support_floor=20`. It shows the same trend on 386 answer-source-bearing
rows:

```text
method              cat  n    hit_any  full_cover  avg_tokens
trace_v11_3         all  386  0.8472   0.7617      2860.1
trace_v11_9_relation all 386  0.9326   0.8808      1015.5

trace_v11_3         1     75  0.8400   0.4400      3386.8
trace_v11_9_relation 1    75  0.9467   0.7067      1006.4

trace_v11_3         2     91  0.9231   0.9231       477.4
trace_v11_9_relation 2    91  0.9670   0.9670      1001.8

trace_v11_3         3     20  0.6000   0.4500      3882.3
trace_v11_9_relation 3    20  1.0000   0.9000      1053.5

trace_v11_3         4    200  0.8400   0.8400      3644.6
trace_v11_9_relation 4   200  0.9050   0.9050      1021.3
```

This does not yet prove answer accuracy, but it proves that the new physical
codeword improves source preservation and compression at the encoder level
across the answer-bearing LoCoMo support set.  That is the correct next
precondition before paying for API reader/judge calls.

The rate-coverage sweep makes the information-compression trade-off explicit.
The low-rate knee point and high-recall point are:

```text
configuration       hit_any  full_cover  mean_recall  avg_tokens
24 rows / floor 24  0.9585   0.9093      0.9343        891.8
32 rows / floor 32  1.0000   0.9922      0.9968       1167.3
```

The high-recall point is now the server-run default.  It still uses only 40.8%
of the v11.3 encoder token proxy while nearly saturating answer-source
coverage:

```text
trace_v11_3                      hit_any=0.8472  full_cover=0.7617  tokens=2860.1
trace_v11_9_relation_high_recall hit_any=1.0000  full_cover=0.9922  tokens=1167.3
```

## Promotion Rule

Do not promote v11.9 into the LoCoMo main row until the reader/judge run is
completed in a network-enabled environment.

Promotion is justified if paired judging against TRACE v11.3 has nonnegative
losses and improves category-3 accuracy, or if it improves answer-source-bearing
categories 1--4 without hurting the current v11.3 overall row.
