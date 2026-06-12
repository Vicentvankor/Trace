# TRACE ICDE System-Credibility Package

This document is the current ICDE-facing artifact index for TRACE.  It separates
four credibility closures: deployed-method reproducibility, systems behavior,
evaluation reliability, and baseline fairness.

## One-Command Audit

```bash
python3 memory_mvp/scripts/audit_icde_system_credibility.py \
  --root memory_mvp \
  --output_md memory_mvp/results/trace_rd_physical_clean_full500_20260603/icde_system_credibility_audit.md
```

Current result:

```text
PASS: 24  WARN: 0  FAIL: 0
```

The independent double-blind annotation requirement is now completed: the
aggregate annotation summary reports 900 paired examples, 1800 binary
judgments, pooled raw agreement 0.9972, Cohen's kappa 0.9944, and
Krippendorff's alpha 0.9944.

## Method Closure

- Method-boundary and RD optimizer closure:
  `memory_mvp/docs/trace_method_boundary_and_rd_closure_20260604.md`
- Human-readable deployed algorithm spec:
  `memory_mvp/docs/trace_deployed_algorithm_spec_20260604.md`
- Machine-readable spec:
  `memory_mvp/results/trace_rd_physical_clean_full500_20260603/trace_deployed_algorithm_spec_20260604.json`
- RD optimizer sensitivity:
  `memory_mvp/docs/trace_rd_optimizer_sensitivity_20260604.md`
  and `memory_mvp/results/trace_rd_sensitivity_20260604/trace_rd_sensitivity_summary.csv`

The spec records the no-label inference flags, contract-policy guard order,
candidate access path, RD scoring constants, route support floors, contract
facets, typed operator flags, and view-policy constants for the deployed
RD-codebook row.
The sensitivity diagnostic perturbs one optimizer constant at a time on S500,
M500, and O500 without reader or judge calls, showing that source recall is
stable for rate exponent, utility cutoff, pool cap, and moderate coverage
changes, while support floor and aggressive risk penalties expose the expected
completeness/risk trade-off.

## Systems Closure

- Scaling script:
  `memory_mvp/src/benchmark_trace_system_scaling.py`
- Scaling report:
  `memory_mvp/docs/trace_icde_system_scaling_20260604.md`
- Deterministic scaling outputs:
  `memory_mvp/results/trace_rd_physical_clean_full500_20260603/icde_system_scaling/`
- Index-interaction script:
  `memory_mvp/src/benchmark_trace_index_interaction.py`
- Index-interaction report:
  `memory_mvp/docs/trace_icde_index_interaction_20260604.md`
- Index-interaction outputs:
  `memory_mvp/results/trace_rd_physical_clean_full500_20260603/icde_index_interaction/`

Key system findings:

- No-index 10K stress is dominated by candidate access-path scanning.
- TRACE rendering and append-only maintenance remain small in the no-API
  scaling runs.
- TRACE adds no persistent per-record embedding, profile, graph, or learned
  summary state beyond the underlying memory records.  The evidence view is
  query-time materialization; optional backend indexes are accounted for
  separately in the index-interaction diagnostic.
- A lightweight inverted index reduces 10K query-time compile cost from 19.26s
  to 1.68s excluding build, while exposing that candidate recall remains a
  backend access-path responsibility.

## Evaluation Reliability Closure

- Completed 250-example human-verified judge audit:
  `memory_mvp/results/evaluation_trust_20260524/heldout450_routed_bec_vs_adaptive_stale8192_model_assisted_audit_250_summary.md`
- Double-blind readiness audit:
  `memory_mvp/results/evaluation_trust_20260526/double_blind/readiness_audit.md`
- Double-blind summarizer:
  `memory_mvp/scripts/summarize_double_blind_annotations.py`
- Aggregate double-blind summarizer:
  `memory_mvp/scripts/summarize_all_double_blind_annotations.py`
- Aggregate double-blind summary:
  `memory_mvp/results/evaluation_trust_20260526/double_blind/all_double_blind_annotation_summary.md`
- Readiness checker:
  `memory_mvp/scripts/audit_double_blind_readiness.py`

Current status: both the completed 250-example judge audit and the stronger
two-annotator double-blind study are complete.  The aggregate double-blind
summary reports 900 paired examples and 1800 binary judgments across TRACE vs
MAGMA, TRACE vs raw 8192, and TRACE vs the operation-aware LLM compiler, with
pooled raw agreement 0.9972, Cohen's kappa 0.9944, Krippendorff's alpha 0.9944,
and 4 exported disagreement cases.

To regenerate the double-blind summary, run:

```bash
python3 memory_mvp/scripts/summarize_all_double_blind_annotations.py \
  --root memory_mvp/results/evaluation_trust_20260526 \
  --output_md memory_mvp/results/evaluation_trust_20260526/double_blind/all_double_blind_annotation_summary.md \
  --output_csv memory_mvp/results/evaluation_trust_20260526/double_blind/all_double_blind_annotation_summary.csv
```

The output gives pooled and per-comparison raw agreement, Cohen's kappa,
Krippendorff's alpha, correctness counts, and disagreement files.

## Baseline Fairness Closure

- External adapter protocol:
  `memory_mvp/docs/external_adapter_protocol_20260525.md`
- Baseline implementation:
  `memory_mvp/src/run_external_memory_baselines.py`
- Goal-facing baseline audit:
  `memory_mvp/src/build_trace_goal_baseline_audit.py`
- Table-row source map:
  `memory_mvp/docs/trace_s500_row_protocol_sources_20260604.md`

The paper now labels Mem0/Mem0g/MAGMA rows as best-effort same-protocol
reimplementations, not official author-provided runs.  It also includes
external-selector TRACE rendering controls and typed temporal operator controls
so that the final comparison is not only TRACE's full pipeline against weaker
raw surfaces.
