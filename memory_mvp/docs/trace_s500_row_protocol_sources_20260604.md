# TRACE S500 Row-Level Protocol Sources

This file records the source artifacts for the ICDE Table II S500 comparison.
The paper text reports the protocol at a high level; this document is the
supplemental row-source map.  Stable artifact ids are used in the main map so
that the supplement reads as a submission artifact rather than an experiment
history log.  A final provenance section maps those ids to repository outputs.

## Shared settings

- Reader: DeepSeek-v4-Flash API through the `deepseek-chat` alias.
- Primary judge: DeepSeek-v4-Flash semantic judge with a separate judge prompt.
- Reader temperature: 0.0 for deterministic LLM rewriting/reranking paths and
  default deterministic DeepSeek client configuration for ordinary answer calls.
- Token accounting: `Ctx.` is rendered reader-facing context tokens, not total
  system wall-clock cost.
- Rows with `N=450` use the prespecified S500 comparison split; the final
  RD-codebook row uses the full S500 no-label run.

## Table II row map

| Row | N | Artifact id | Input / protocol |
|---|---:|---|---|
| full context | 450 | `S500-FULLCTX-450` | S500 comparison split, full transcript |
| relevance top-k | 450 | `S500-RELEVANCE-450` | 4096-token relevance retrieval |
| adaptive stale raw | 450 | `S500-STALE-RAW-450` | 8192-token stale-filtered raw retrieval |
| LLM reranker | 450 | `S500-RERANK-450` | DeepSeek reranking over stale-filtered candidates |
| query compaction | 450 | `S500-COMPACT-450` | DeepSeek query-focused compaction baseline |
| LLM evidence compiler | 450 | `S500-LLM-EVID-450` | generic support/stale/missing evidence compiler prompt |
| contract-aware LLM compiler | 450 | `S500-CONTRACT-LLM-450` | operation-aware contract-schema compiler prompt |
| Mem0 | 450 | `S500-MEM0-450` | same-protocol dense memory reimplementation |
| Mem0g | 450 | `S500-MEM0G-450` | same-protocol graph/profile memory reimplementation |
| MAGMA | 450 | `S500-MAGMA-450` | same-protocol query-aware graph aggregation reimplementation |
| TRACE reader-only | 450 | `S500-TRACE-READER-450` | compiled evidence without typed readout |
| TRACE single-view | 450 | `S500-TRACE-SINGLE-450` | compiled evidence plus typed readout |
| TRACE RD-codebook | 500 | `S500-TRACE-RD-500` | full-S500 no-label rate--distortion physical-codebook run |

## Notes

The Mem0/Mem0g/MAGMA rows are same-protocol reimplementations, not official author-provided runs.
They are included to compare memory-system access-path
patterns while fixing the LongMemEval split, reader, judge, and context budget.
Different-protocol published numbers are treated as background references and
are not mixed into Table II.

Selected-ID rendering controls and typed-operator controls use separate
control-packet selected sets; they are not the row sources for the main
same-protocol ranking table.

## Provenance map

These paths are provided for artifact verification only.  They are not meant as
paper-facing method names.

| Artifact id | Summary output |
|---|---|
| `S500-FULLCTX-450` | `results/full_context_s500_20260525/judge/judged_full_context_kall_summary.csv` |
| `S500-RELEVANCE-450` | `results/step1_non_oracle/relevance_topk/judged_relevance_topk_k4096_summary.csv` |
| `S500-STALE-RAW-450` | `results/reviewer_strong_baselines_20260524/judge/judged_adaptive_stale_filtered_relevance_k8192_summary.csv` |
| `S500-RERANK-450` | `results/llm_reranker_baseline_20260525/judge/judged_llm_reranker_k8192_summary.csv` |
| `S500-COMPACT-450` | `results/compaction_baseline_20260524/query_compaction_judge/judged_query_compaction_k8192_summary.csv` |
| `S500-LLM-EVID-450` | `results/structured_evidence_baseline_20260525/judge/judged_structured_evidence_compiler_k8192_summary.csv` |
| `S500-CONTRACT-LLM-450` | `results/operation_aware_llm_compiler_v2_20260525/judge/judged_operation_aware_llm_compiler_k8192_summary.csv` |
| `S500-MEM0-450` | `results/external_memory_adapters_20260525/judge/judged_mem0_style_k8192_summary.csv` |
| `S500-MEM0G-450` | `results/external_memory_adapters_20260525/judge/judged_mem0g_style_k8192_summary.csv` |
| `S500-MAGMA-450` | `results/external_memory_adapters_20260525/judge/judged_magma_style_k8192_summary.csv` |
| `S500-TRACE-READER-450` | `results/trace_nonrule_20260525/compose_heuristic_v4/summary.csv` |
| `S500-TRACE-SINGLE-450` | `results/trace_v10_s500/summary.csv` |
| `S500-TRACE-RD-500` | `results/trace_rd_physical_clean_full500_20260603/s500_full500_trace_rd_codebook/judged_trace_rd_codebook_summary.csv` |
