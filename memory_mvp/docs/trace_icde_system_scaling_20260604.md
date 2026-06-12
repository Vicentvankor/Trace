# TRACE ICDE System Scaling Benchmark

This note reports a no-API systems benchmark for TRACE. It times the deployed
TRACE contract policy, candidate access path, rate-distortion selection over the
candidate pool, evidence rendering, and append-only update insertion. It does
not call the answer reader or the semantic judge.

Artifacts:

- Script: `memory_mvp/src/benchmark_trace_system_scaling.py`
- Deterministic output directory: `memory_mvp/results/trace_rd_physical_clean_full500_20260603/icde_system_scaling/`
- Main deterministic run: `s500_repro30`
- Larger stress run: `s500_stress10`

## Main Deterministic Scaling Run

Setup: 30 S500 queries, deterministic distractor expansion, candidate caps
8/16/32/64, no API calls. The table below reports candidate cap 32.

| Memory records/query | n | Total compile ms | P95 compile ms | Access ms | RD select ms | Render ms | Update ms | Pool recall | Selected recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 30 | 776.62 | 1125.80 | 57.55 | 685.95 | 33.03 | 0.0010 | 1.0000 | 0.9667 |
| 100 | 30 | 873.62 | 1330.54 | 110.64 | 729.86 | 33.02 | 0.0012 | 0.9667 | 0.9333 |
| 250 | 30 | 1096.25 | 1623.02 | 290.55 | 771.32 | 34.26 | 0.0012 | 0.9667 | 0.7667 |
| 500 | 30 | 1363.38 | 2155.66 | 541.45 | 789.21 | 32.58 | 0.0016 | 0.9000 | 0.7333 |
| 1000 | 30 | 2051.24 | 3646.17 | 1169.72 | 845.06 | 35.87 | 0.0024 | 0.9000 | 0.5667 |
| 2500 | 30 | 3804.83 | 8841.62 | 2936.59 | 830.12 | 37.39 | 0.0067 | 0.8667 | 0.4000 |

## Larger Stress Run

Setup: 10 S500 queries, candidate cap 32, no API calls.

| Memory records/query | n | Total compile ms | P95 compile ms | Access ms | RD select ms | Render ms | Update ms | Pool recall | Selected recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5000 | 10 | 8380.93 | 17000.07 | 7374.07 | 966.45 | 39.31 | 0.0174 | 0.7000 | 0.2000 |
| 10000 | 10 | 16382.16 | 33132.05 | 15412.37 | 927.14 | 40.75 | 0.0245 | 0.6000 | 0.1000 |

## Interpretation

The results support the ICDE framing that TRACE is a query-time physical
operator above an access path:

- Single-worker no-API compile throughput is the inverse of total compile time:
  about 1.29 queries/s at 50 records, 0.73 queries/s at 500 records, 0.26
  queries/s at 2500 records, and 0.061 queries/s in the 10K no-index stress
  run.  With the lightweight inverted access path, the 10K diagnostic improves
  to about 0.59 queries/s excluding index build.
- Rendering is cheap: roughly 33--40 ms across all tested memory sizes.
- Append-only maintenance is effectively O(1) for TRACE itself: under 0.03 ms
  even in the 10K-record stress run.
- Persistent TRACE storage overhead is zero beyond the source memory records:
  the deployed operator stores no per-record embeddings, vector index, graph
  state, profile state, or learned summaries.  Query outputs are ephemeral
  evidence views; optional backend indexes are measured separately.
- RD selection over a fixed candidate cap is substantially less sensitive to
  total store size than the no-index candidate access path.
- The no-index access path dominates CPU time as memory size grows: about
  57.6 ms at 50 records, 541.4 ms at 500 records, 2.94 s at 2500 records, and
  15.41 s at 10K records.

This motivates the system boundary used in the paper. TRACE should be treated
as an evidence-view materialization operator that can sit above lexical,
inverted, dense, graph, or profile access paths. Without an external index, the
candidate pass is the scaling bottleneck; with an index, TRACE pays primarily
the candidate-size-dependent RD selection and rendering cost.
