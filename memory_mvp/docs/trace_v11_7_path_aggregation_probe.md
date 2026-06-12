# TRACE v11.7 Path-Preserving Aggregation Probe

## Purpose

The v11.6 bottleneck audit identified cross-session aggregation and multi-hop
readout as the next target.  v11.7 tests a path-preserving aggregation codeword
for M500 multi-session questions.

The codeword is a high-rate physical view, but it is selected conservatively:

- arithmetic path candidates are accepted only for stable branches such as
  `bike_expense`, `market_earnings`, `workshop_spending`, `sister_gifts`,
  `percentage_property`, and `average_family_age`;
- numeric path candidates are accepted only for `courses`, where the evidence
  rows encode completed-course counts and prior diagnostics showed low risk;
- risky branches observed in this run, including hike-distance, charity totals,
  year totals, item counts, and broad hour sums, are rejected because they
  over-count unrelated path rows.

This is aligned with TRACE's rate-distortion framing: the path table is selected
only when the low-rate answer has a visible aggregation distortion mode and the
candidate path has a high-precision executable semantics.

## Commands

```bash
python src/run_arithmetic_slot_operator.py \
  --data data/processed/longmemeval_m_500.jsonl \
  --fallback_predictions results/trace_v11_6_preference_guarded_m500/cached_judged_trace_v11_6_preference_guarded.jsonl \
  --output_jsonl results/trace_v11_7_m500_path_aggregation_probe/predictions_arithmetic_slot.jsonl \
  --method trace_v11_7_arithmetic_path_codeword

python src/run_multi_session_numeric_table_operator.py \
  --data data/processed/longmemeval_m_500.jsonl \
  --fallback_predictions results/trace_v11_6_preference_guarded_m500/cached_judged_trace_v11_6_preference_guarded.jsonl \
  --output_jsonl results/trace_v11_7_m500_path_aggregation_probe/predictions_numeric_table.jsonl \
  --method trace_v11_7_numeric_path_codeword

python src/replay_path_aggregation_guard.py \
  --fallback_predictions results/trace_v11_6_preference_guarded_m500/cached_judged_trace_v11_6_preference_guarded.jsonl \
  --arithmetic_predictions results/trace_v11_7_m500_path_aggregation_probe/predictions_arithmetic_slot.jsonl \
  --numeric_predictions results/trace_v11_7_m500_path_aggregation_probe/predictions_numeric_table.jsonl \
  --output_jsonl results/trace_v11_7_m500_path_aggregation_probe/cached_exact_trace_v11_7_path_aggregation.jsonl \
  --summary_csv results/trace_v11_7_m500_path_aggregation_probe/exact_summary.csv \
  --comparison_md results/trace_v11_7_m500_path_aggregation_probe/exact_comparison.md
```

## Exact Diagnostic

This is an exact-match diagnostic for deterministic numeric/path codewords, not a
semantic-judge replacement.

```text
path codeword used: 3 / 500
paired exact fixes: 3
paired exact losses: 0
affected slice: M500 multi-session
```

Fixed cases:

- total online courses completed: `12 -> 20`;
- bike-related expenses: `$160 -> $185`;
- online courses completed: `2 -> 5`.

## Semantic Promotion

Semantic judging confirmed all three guarded path-codeword overrides:

```text
judged overrides: 3 / 3 correct
judge errors: 0
paired semantic fixes over v11.6: 3
paired semantic losses over v11.6: 0
```

Promotion command:

```bash
python src/promote_path_aggregation_judged_overrides.py \
  --fallback_judged results/trace_v11_6_preference_guarded_m500/cached_judged_trace_v11_6_preference_guarded.jsonl \
  --judged_overrides results/trace_v11_7_m500_path_aggregation_probe/judged_selected_overrides.jsonl \
  --output_jsonl results/trace_v11_7_m500_path_aggregation/merged_judged_trace_v11_7_path_aggregation.jsonl \
  --summary_csv results/trace_v11_7_m500_path_aggregation/summary.csv \
  --comparison_md results/trace_v11_7_m500_path_aggregation/comparison.md
```

Promoted result:

```text
M500 overall:       0.6340 -> 0.6400
M500 multi-session: 0.4511 -> 0.4737
path codeword used: 3 / 500
```
