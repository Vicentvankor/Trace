# RC-TCMC v8 Assistant-Recall Iteration

Date: 2026-05-25

## Goal

The M500 badcase analysis showed that the largest deployable generalization gap is single-session assistant recall. v3 routed these questions to the default raw/chronological path and missed answer sources frequently.

## Implementation

v8 adds a targeted assistant-recall branch while keeping the existing RC routes for preference, user-fact, update, multi-session, and temporal questions.

- Router: `src/compose_adaptive_task_router.py::classify_heuristic_v8`
  - maps assistant-recall cues to `assistant-recall` instead of `default`.
- Selector: `retrieval/selectors.py::select_assistant_recall_evidence_token_budget`
  - scores assistant-turn spans for direct prior assistant answers;
  - adds neighbor-style candidate expansion inspired by PRISM/Mem0 adapters;
  - adds exact phrase and ordinal/list-item boosts for questions like "what was the 7th item".
- Rendering: `prompt/template.py::assistant_recall_evidence_table`
  - renders compact prior-assistant-answer rows;
  - preserves numbered list items as `list_item_N`;
  - instructs the reader to use `list_item_N` when the question asks for the Nth item.
- Runner progress: `src/run_baselines.py`
  - replaced silent `as_completed` waiting with heartbeat progress showing done/total, elapsed time, and pending futures.

This is still one RC evidence-object pipeline. It does not use PRISM/Mem0 predictions as an ensemble.

## Baseline Adapter Note

The external baselines in this repo are same-protocol adapters, not official full-system reproductions:

- Mem0-style uses BM25, TF-IDF cosine similarity, lexical entity overlap, and recency.
- Mem0g-style adds seed-neighbor expansion over lexical/TF-IDF candidate seeds.
- MAGMA-style adds task-aware temporal, recency, count, and stale-marker features.
- PRISM-adapted uses the same lexical/TF-IDF/neighbor candidate proposal, then an LLM evidence compiler/readout.

These adapters do not use a persistent vector database. They also do not call an embedding API. The "dense" score in the adapter code is local TF-IDF cosine similarity via scikit-learn, not neural embeddings.

## M500 Assistant Results

Subset: `single-session-assistant`, 56 examples from LongMemEval-M500.

| Method | Judge Acc. | Source Recall | Notes |
| --- | ---: | ---: | --- |
| RC v3 | 0.5536 | 0.5714 | existing deployable route; assistant recall falls to default |
| v8 initial | 0.7321 | 0.8929 | explicit assistant-recall route + compact assistant evidence |
| v8 + ordinal/list item | 0.8036 | 0.9107 | adds numbered-list and exact-phrase support |
| PRISM-adapted | 0.9286 | 1.0000 | same-protocol adapter, not official PRISM reproduction |
| Mem0-style | 0.9821 | 1.0000 | same-protocol adapter; raw chronological reader |

The v8 iteration closes a large part of the assistant-recall gap: +0.2500 absolute judge accuracy over v3 on this slice.

## Current Interpretation

The assistant-recall bottleneck was real and mostly retrieval/surface related:

- v3 often missed the answer source.
- v8 now retrieves the answer source in most assistant-recall cases.
- The remaining gap is mostly direct-readout precision, especially final-decision/name questions and a few remaining source misses.

## Next Step

Before promoting v8 to the main table:

1. Run v8 on full M500 and S500.
2. Check that preference/user/update/multi-session do not regress.
3. Add an ablation:
   - v8 without assistant-recall route;
   - v8 without ordinal/list-item rendering;
   - v8 assistant candidates rendered raw.
4. Then add temporal pair-completion as the next v8 module.
