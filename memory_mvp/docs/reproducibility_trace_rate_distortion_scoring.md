# TRACE Rate-Distortion Scoring Audit

This note records the explicit evidence-level rate-distortion scoring layer used
to audit TRACE's query-time selector.

## Purpose

TRACE treats conversational memory access as a compressed evidence-code problem.
The memory store is the source, rendered reader-facing evidence is the rate, and
answer error is the distortion to reduce.  The selector therefore scores each
candidate memory by marginal expected distortion reduction per rendered token,
rather than by topical relevance alone.

For each candidate memory, the exported trace includes:

- `rate`: incremental rendered evidence-code tokens.
- `base_contract_gain`: normalized source signal compatible with the selected
  evidence contract.
- `query_information_gain`: new query-aligned content not already covered.
- `slot_coverage_gain`: new contract slots, event anchors, aggregation rows, or
  constraints covered by the candidate.
- `decoder_support_gain`: evidence that makes a calibrated or typed readout more
  executable, including temporal anchors, aggregation support, recency for state
  resolution, and source diversity.
- `redundancy_risk`: overlap with already selected evidence.
- `conflict_staleness_risk`: stale, conflicting, or unsupported topical evidence.
- `expected_distortion_reduction`: the final marginal utility proxy.
- `utility_per_rate`: expected distortion reduction normalized by rendered rate.

The paper-facing cost model is:

```text
expected_distortion_reduction =
  lambda_b * base_contract_gain
  + lambda_i * query_information_gain
  + lambda_c * slot_coverage_gain
  + lambda_x * decoder_support_gain
  - lambda_red * redundancy_risk
  - lambda_stale * conflict_staleness_risk
```

The concrete deterministic implementation expands `decoder_support_gain` into
source diversity, recency, temporal operator support, and aggregation operator
support.  The deployed values are frozen in `retrieval/selectors.py` and the
selector chooses by `expected_distortion_reduction / rate^eta`, with a small
support-floor phase for contracts that require multiple evidence rows.

The scoring layer uses no benchmark question-type labels, held-out answers,
answer-source ids, judge outputs, or judge labels.

## S500 Command

```bash
python src/export_rate_distortion_trace.py \
  --data data/processed/longmemeval_s500_heldout450_seed13.jsonl \
  --budget 4096 \
  --output_jsonl results/trace_rate_distortion_audit_s500/trace_rd_decisions_k4096.jsonl \
  --summary_csv results/trace_rate_distortion_audit_s500/summary_k4096.csv \
  --max_trace_candidates 0
```

## Larger-Store Commands

```bash
python src/export_rate_distortion_trace.py \
  --data data/processed/longmemeval_m_500.jsonl \
  --budget 4096 \
  --output_jsonl results/trace_rate_distortion_audit_m500/trace_rd_decisions_k4096.jsonl \
  --summary_csv results/trace_rate_distortion_audit_m500/summary_k4096.csv \
  --max_trace_candidates 0

python src/export_rate_distortion_trace.py \
  --data data/processed/longmemeval_o_500.jsonl \
  --budget 4096 \
  --output_jsonl results/trace_rate_distortion_audit_o500/trace_rd_decisions_k4096.jsonl \
  --summary_csv results/trace_rate_distortion_audit_o500/summary_k4096.csv \
  --max_trace_candidates 0
```

## Outputs

```text
results/trace_rate_distortion_audit_s500/trace_rd_decisions_k4096.jsonl
results/trace_rate_distortion_audit_s500/summary_k4096.csv
```

The JSONL file contains one row per query, including the selected memory ids and
the complete per-step rate-distortion trace for selected codewords.  Setting
`--max_trace_candidates` above zero additionally stores top rejected alternatives
for each greedy step.  The summary reports selected-code rate, raw source-token
footprint, expected distortion reduction, mean information gain, mean slot
coverage gain, mean decoder-support gain, mean redundancy/staleness risk, mean
utility per rate, and answer-source recall diagnostics when answer-source ids are
available.

## S500 Audit Summary

```text
examples: 450
avg selected evidence rows: 7.629
avg compiled-code rate: 3411.564 tokens
avg raw selected-memory footprint: 13941.256 tokens
avg expected distortion reduction: 11.449736
avg information gain: 0.916487
avg slot coverage gain: 0.210749
avg decoder support gain: 0.419070
avg redundancy risk: 0.108765
avg conflict/staleness risk: 0.000250
avg utility per rate: 0.185830
answer-source hit rate: 0.9444
answer-source full-cover rate: 0.5156
```

## Paper Accounting Table

The compact paper table is generated from the `overall` row of the three audit
summaries:

```text
Workload  Code   Raw     EDR    I/C/X           Risk
S500      3.41K  13.94K  11.45  .92/.21/.42    .109/.000
M500      3.47K  14.11K  11.00  .97/.24/.43    .114/.001
O500      1.47K  4.23K   4.28   1.31/.70/.42  .086/.006
```

`I/C/X` denotes mean information gain, slot-coverage gain, and decoder-support
gain across selected codewords. `Risk` denotes redundancy risk and
conflict/staleness risk.

## M500 / O500 Audit Summary

```text
M500 examples: 500
avg selected evidence rows: 6.922
avg compiled-code rate: 3471.360 tokens
avg raw selected-memory footprint: 14107.134 tokens
avg expected distortion reduction: 11.001040
avg information gain: 0.968436
avg slot coverage gain: 0.239886
avg decoder support gain: 0.429281
avg redundancy risk: 0.114495
avg conflict/staleness risk: 0.000586
avg utility per rate: 0.189033
answer-source hit rate: 0.7060
answer-source full-cover rate: 0.2800

O500 examples: 500
avg selected evidence rows: 1.884
avg compiled-code rate: 1465.692 tokens
avg raw selected-memory footprint: 4232.206 tokens
avg expected distortion reduction: 4.278280
avg information gain: 1.311337
avg slot coverage gain: 0.699148
avg decoder support gain: 0.422301
avg redundancy risk: 0.085739
avg conflict/staleness risk: 0.005730
avg utility per rate: 0.246409
answer-source hit rate: 1.0000
answer-source full-cover rate: 0.9900
```

The refresh command reruns the selector from the processed dataset and produces
the same summary, confirming that the audit is generated from the deterministic
rate-distortion scorer rather than copied from judged prediction artifacts.
