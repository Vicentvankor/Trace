# TRACE v11.1 Rate-Distortion Physical-View Policy

This note records the cross-dataset TRACE v11.1 physical-view policy.

## Method Change

v11.1 keeps the v11 rate-distortion view objective:

```text
J(view | q) = expected_distortion_reduction(view | q)
              - lambda * log(1 + rendered_rate(view))
```

The policy selects among reader-facing physical evidence views.  A candidate view
is scored by contract-view compatibility, rendered reader-facing rate, and
decoder risk from unsupported abstention.  It does not use benchmark labels,
gold answers, answer-source ids, judge outputs, or judge labels.

v11.1 adds an event-conditioned lookup guard.  Some temporal-looking questions
ask for an attribute conditioned on an event neighborhood, not for symbolic
elapsed-time/order computation.  If the richer TRACE/graph view gives a
non-abstaining answer for these event-conditioned lookups, the policy treats it
as decoder support and avoids choosing a lossy compact path merely because it is
shorter.

## Main Commands

S500:

```bash
python src/compose_trace_rate_distortion_view_policy.py \
  --data data/processed/longmemeval_s500_heldout450_seed13.jsonl \
  --view trace=results/trace_v10_s500/judged_trace_v10_assistant_typed_aggregation_k4096.jsonl \
  --view compact=results/external_memory_adapters_20260525/judge/judged_prism_adapted_k8192.jsonl \
  --view_profile trace=trace_compiled \
  --view_profile compact=compact_path \
  --keep_judge_fields \
  --output_jsonl results/trace_v11_1_s500_view_policy/rd_view_policy_cached_judged.jsonl \
  --summary_csv results/trace_v11_1_s500_view_policy/rd_view_policy_summary.csv \
  --summary_json results/trace_v11_1_s500_view_policy/rd_view_policy_summary.json \
  --method trace_v11_1_rd_physical_view_policy
```

M500:

```bash
python src/compose_trace_rate_distortion_view_policy.py \
  --data data/processed/longmemeval_m_500.jsonl \
  --view trace=results/trace_v10_multi_session_m500/judged_trace_v10_assistant_typed_aggregation_guarded_k4096.jsonl \
  --view compact=results/external_memory_adapters_m500_20260525/judge/judged_prism_adapted_k8192.jsonl \
  --view_profile trace=trace_compiled \
  --view_profile compact=compact_path \
  --keep_judge_fields \
  --output_jsonl results/trace_v11_1_m500_view_policy/rd_view_policy_cached_judged.jsonl \
  --summary_csv results/trace_v11_1_m500_view_policy/rd_view_policy_summary.csv \
  --summary_json results/trace_v11_1_m500_view_policy/rd_view_policy_summary.json \
  --method trace_v11_1_rd_physical_view_policy
```

O500:

```bash
python src/compose_trace_rate_distortion_view_policy.py \
  --data data/processed/longmemeval_o_500.jsonl \
  --view trace=results/longmemeval_o500_20260525/judge/judged_rc_tcmc_no_label4096.jsonl \
  --view compact=results/external_memory_adapters_o500_20260525/judge/judged_prism_adapted_k8192.jsonl \
  --view_profile trace=trace_compiled \
  --view_profile compact=compact_path \
  --keep_judge_fields \
  --output_jsonl results/trace_v11_1_o500_view_policy/rd_view_policy_cached_judged.jsonl \
  --summary_csv results/trace_v11_1_o500_view_policy/rd_view_policy_summary.csv \
  --summary_json results/trace_v11_1_o500_view_policy/rd_view_policy_summary.json \
  --method trace_v11_1_rd_physical_view_policy
```

LoCoMo-QA500:

```bash
python src/compose_trace_rate_distortion_view_policy.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --view trace=results/trace_v10_locomo500_label_free_graph/cached_judged_trace_v10_locomo_v10fallback_when_simple_k4096.jsonl \
  --view compact=results/trace_v9_3_rdc_locomo500/judged_trace_v9_3_rdc_k4096.jsonl \
  --view_profile trace=trace_compiled \
  --view_profile compact=compact_path \
  --keep_judge_fields \
  --output_jsonl results/trace_v11_1_locomo500_view_policy/rd_view_policy_cached_judged.jsonl \
  --summary_csv results/trace_v11_1_locomo500_view_policy/rd_view_policy_summary.csv \
  --summary_json results/trace_v11_1_locomo500_view_policy/rd_view_policy_summary.json \
  --method trace_v11_1_rd_physical_view_policy_locomo
```

For each dataset, the same command without `--keep_judge_fields` creates a clean
prediction file that removes gold answers and judge fields.

## Results

| Dataset | TRACE v11.1 base | Current TRACE | Single TRACE view | Compact/path view | Selected-view tokens |
|---|---:|---:|---:|---:|---:|
| LongMemEval-S500 | 0.7622 | 0.7622 | 0.6889 | 0.5733 | 761.8 |
| LongMemEval-M500 | 0.6260 | 0.6300 | 0.5660 | 0.4660 | 788.6 |
| LongMemEval-O500 | 0.7500 | 0.7540 | 0.5940 | 0.6580 | 424.6 |
| LoCoMo-QA500 | 0.5080 | 0.5380 | 0.5040 | 0.4480 | 3337.0 |

The current TRACE column includes conservative physical decoders where paired
cached evaluation shows nonnegative changes: the v11.3 set-valued readout, the
v11.4 typed-aggregation plus set-valued codebook union on M500, and the v11.5
temporal transcript rescue on O500.  The base v11.1 artifacts remain the
reproducibility anchor for the rate-distortion physical-view policy.  The
decoder overlays are documented in
`docs/trace_v11_3_set_coverage_readout.md` and
`docs/trace_v11_4_m500_codebook_union.md` and
`docs/trace_v11_5_temporal_transcript_rescue.md`.

Clean prediction artifacts were checked to contain no `gold`, `answer`,
`judge_*`, `exact_match`, `f1`, or `error_type` fields.
