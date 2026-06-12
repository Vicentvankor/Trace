# External Memory-System Adapter Protocol

This note documents the same-protocol LongMemEval-S500 adapters used for the
Mem0/Mem0g/MAGMA/PRISM rows in the paper. These rows are not official
author-provided reproductions. They are method-style adapters designed to test
whether retrieval-heavy, graph/profile, query-aware aggregation, or structured
retrieval-plus-compression baselines close the gap under the same split, reader,
judge, and token accounting as RC-TCMC.

Shared protocol:

- Dataset: `data/processed/longmemeval_s500_heldout450_seed13.jsonl`.
- Budget: 8192 adapter-side memory tokens.
- Reader: DeepSeek-v4-Flash via the `deepseek-chat` alias.
- Judge: DeepSeek-v4-Flash semantic judge.
- No benchmark question-type labels, gold answers, answer-source ids, or judge
  outputs are used at inference time.
- Implementation: `src/run_external_memory_baselines.py`.
- Artifacts: `results/external_memory_adapters_20260525/`.

Adapter definitions:

- `mem0_style`: flat memory-store retrieval using BM25, TF-IDF similarity,
  entity overlap, and a small recency term. The reader sees a chronological raw
  memory bundle.
- `mem0g_style`: graph/profile-style retrieval using the flat memory score plus
  seed-neighborhood overlap from the top lexical/dense candidates. The reader
  sees a chronological raw graph/profile bundle.
- `magma_style`: query-aware aggregation using lexical/dense similarity, entity
  overlap, temporal-anchor features, update/recency features, count features,
  and stale-marker penalties. The reader sees a chronological raw aggregation
  bundle.
- `prism_adapted`: structured retrieval scoring with neighborhood/path and
  intent bonuses, followed by a compact support/suppress/missing/order evidence
  compilation prompt and a short answer prompt.

Interpretation:

These rows are fair same-protocol stress tests, not claims about the official
systems' published performance. The relevant comparison is whether a family of
stronger retrieval/graph/structured-memory adaptations removes the need for
reader-facing evidence-object compilation on the same LongMemEval-S500 examples.
