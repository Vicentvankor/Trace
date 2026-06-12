# TRACE ICDE Index Interaction Diagnostic

This note records the no-API index-interaction diagnostic for the ICDE TRACE
paper.  The benchmark compares the deployed no-index candidate scan with a
lightweight in-memory inverted index.  Both access paths feed the same TRACE
rate-distortion selector and renderer, so the diagnostic isolates the backend
candidate-proposal boundary from the evidence-code operator.

## Command

```bash
python3 memory_mvp/src/benchmark_trace_index_interaction.py \
  --data memory_mvp/data/processed/longmemeval_s500_heldout450_seed13.jsonl \
  --output_dir memory_mvp/results/trace_rd_physical_clean_full500_20260603/icde_index_interaction \
  --dataset_name s500_index30 \
  --sample_limit 30 \
  --memory_sizes 100 500 2500 10000 \
  --candidate_cap 64
```

The benchmark does not call the answer reader or semantic judge.

## Summary

| Memory records | No-index total ms | Indexed total ms excl. build | Indexed build ms | No-index pool recall | Indexed pool recall |
|---:|---:|---:|---:|---:|---:|
| 100 | 1641.33 | 1490.11 | 64.24 | 0.9556 | 1.0000 |
| 500 | 2437.13 | 1547.02 | 354.89 | 0.7444 | 0.8667 |
| 2500 | 5969.24 | 1680.22 | 1579.65 | 0.7000 | 0.7000 |
| 10000 | 19264.42 | 1682.83 | 6847.69 | 0.5667 | 0.5222 |

At 10K records, moving candidate proposal from a no-index scan to the inverted
access path reduces query-time compile cost from 19.26s to 1.68s excluding the
one-time build.  Append-only index update cost is 0.021ms on average at 10K.

The diagnostic is intentionally not presented as an accuracy result.  Candidate
recall is an access-path property: the indexed path is much faster, but its
10K pool recall is slightly lower than the no-index scan in this simple
implementation.  This supports the paper's systems boundary claim: TRACE is the
evidence-view operator above an access path; production performance depends on
jointly optimizing backend candidate recall and compiled result representation.

## Artifacts

- Details: `memory_mvp/results/trace_rd_physical_clean_full500_20260603/icde_index_interaction/s500_index30_trace_index_interaction_details.csv`
- Summary: `memory_mvp/results/trace_rd_physical_clean_full500_20260603/icde_index_interaction/s500_index30_trace_index_interaction_summary.csv`
- Markdown report: `memory_mvp/results/trace_rd_physical_clean_full500_20260603/icde_index_interaction/s500_index30_trace_index_interaction.md`
