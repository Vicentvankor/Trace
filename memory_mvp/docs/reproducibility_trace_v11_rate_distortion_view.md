# TRACE v11 Rate-Distortion Physical-View Diagnostic

This note records the LongMemEval-O500 diagnostic that turns the prior O500
boundary into a rate-distortion physical-view selection result.

## Purpose

The single-view TRACE row is strong in noisy-memory settings but underuses the
oracle-source O500 setting, where answer-source sessions are already isolated.
TRACE v11 treats the available reader-facing surfaces as a physical evidence
codebook and selects the view with the best rate-distortion utility:

```text
utility(view) = expected_distortion_reduction(view)
                - rate_weight * log(1 + rendered_rate(view))
```

The expected-distortion term combines contract-view compatibility with a
decoder-risk penalty for unsupported abstention.  The selector uses the query,
the no-label contract route, rendered rates, view profiles, and candidate
predictions.  It does not use benchmark question-type labels, gold answers,
answer-source ids, judge outputs, or judge labels.

## Inputs

```text
data/processed/longmemeval_o_500.jsonl
results/longmemeval_o500_20260525/judge/judged_rc_tcmc_no_label4096.jsonl
results/external_memory_adapters_o500_20260525/judge/judged_prism_adapted_k8192.jsonl
```

The second input provides the TRACE compiled-evidence candidate view.  The third
input provides the compact relation-path candidate view.  Both are existing
candidate-reader outputs; the v11 diagnostic selects between them without
looking at their judge labels.

## Command

Clean prediction artifact:

```bash
python src/compose_trace_rate_distortion_view_policy.py \
  --data data/processed/longmemeval_o_500.jsonl \
  --view trace=results/longmemeval_o500_20260525/judge/judged_rc_tcmc_no_label4096.jsonl \
  --view compact=results/external_memory_adapters_o500_20260525/judge/judged_prism_adapted_k8192.jsonl \
  --view_profile trace=trace_compiled \
  --view_profile compact=compact_path \
  --output_jsonl results/trace_v11_o500_view_policy/rd_view_policy_clean_predictions.jsonl \
  --summary_csv results/trace_v11_o500_view_policy/rd_view_policy_clean_summary.csv \
  --summary_json results/trace_v11_o500_view_policy/rd_view_policy_clean_summary.json \
  --method trace_v11_rd_physical_view_policy
```

Cached judged artifact for offline analysis:

```bash
python src/compose_trace_rate_distortion_view_policy.py \
  --data data/processed/longmemeval_o_500.jsonl \
  --view trace=results/longmemeval_o500_20260525/judge/judged_rc_tcmc_no_label4096.jsonl \
  --view compact=results/external_memory_adapters_o500_20260525/judge/judged_prism_adapted_k8192.jsonl \
  --view_profile trace=trace_compiled \
  --view_profile compact=compact_path \
  --keep_judge_fields \
  --output_jsonl results/trace_v11_o500_view_policy/rd_view_policy_cached_judged.jsonl \
  --summary_csv results/trace_v11_o500_view_policy/rd_view_policy_summary.csv \
  --summary_json results/trace_v11_o500_view_policy/rd_view_policy_summary.json \
  --method trace_v11_rd_physical_view_policy
```

## Outputs

```text
results/trace_v11_o500_view_policy/rd_view_policy_clean_predictions.jsonl
results/trace_v11_o500_view_policy/rd_view_policy_cached_judged.jsonl
results/trace_v11_o500_view_policy/rd_view_policy_summary.csv
results/trace_v11_o500_view_policy/rd_view_policy_cost_accounting.csv
results/trace_v11_o500_view_policy/stable_view_comparison.md
results/trace_v11_o500_view_policy/rd_view_policy_benefit_breakdown.csv
results/trace_v11_o500_view_policy/rd_view_policy_benefit_examples.md
```

## Result

```text
TRACE v11 RD-view: 0.7500 overall, 387 selected-view tokens
Compact path view: 0.6580 overall, 169 selected-view tokens
Raw 8192:          0.5980 overall, 4018 selected-view tokens
```

The two-view diagnostic selects the compact view for 386 examples and the TRACE
view for 114 examples.  If both candidate views are decoded before the
risk-aware selection, the candidate-readout context is 1132 tokens per query on
average.

Benefit decomposition:

```text
v11 fixes compact-path errors: 50
v11 fixes single-view TRACE errors: 85
v11 loses to compact path: 4
v11 loses to single-view TRACE: 7
```
