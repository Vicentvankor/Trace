# RC-TCMC v8 Badcase Mechanism Plan

Date: 2026-05-25

This note summarizes cross-method badcase analysis for designing a deployable RC-TCMC v8. The goal is not to ensemble predictions from PRISM/Mem0/MAGMA. The goal is to identify which mechanisms they solve better, then fold those mechanisms into a single RC evidence-object pipeline.

## Artifacts

- Analysis script: `src/analyze_cross_method_badcases.py`
- Output directory: `results/cross_method_badcases_20260525/`
- S500 target: `results/rc_tcmc_iteration_20260525/nonoracle_adaptive_v4_seed13/judged_nonoracle_adaptive_v4_k4096_seed13.jsonl`
- M500 target: `results/longmemeval_m500_20260525/judge/judged_heuristic_routed_bec_v3_k4096.jsonl`
- O500 target: `results/longmemeval_o500_20260525/judge/judged_rc_tcmc_no_label4096.jsonl`

## What The Cross-Method Analysis Says

### S500: current RC is strong, but the remaining gap is targeted

Against PRISM-adapted on S500, RC is better overall: 0.6111 vs 0.5733. The advantage is concentrated in multi-session and preference:

| Slice | RC | PRISM | RC - PRISM |
| --- | ---: | ---: | ---: |
| overall | 0.6111 | 0.5733 | +0.0378 |
| multi-session | 0.6500 | 0.4583 | +0.1917 |
| single-session-preference | 0.4074 | 0.1111 | +0.2963 |
| single-session-assistant | 0.8600 | 0.9400 | -0.0800 |
| temporal-reasoning | 0.2917 | 0.3667 | -0.0750 |

The remaining S500 losses are mostly temporal chain completion and assistant direct recall. In PRISM wins, RC source recall is much lower than PRISM source recall: 0.5603 vs 0.9957.

Implication: do not replace RC globally. Add targeted high-recall candidate proposal for assistant recall and temporal pair completion, then keep RC evidence-object readout.

### M500: generalization failure is mainly assistant source recall

Against PRISM-adapted on M500, RC loses overall: 0.3980 vs 0.4660. The decisive slice is single-session assistant:

| Slice | RC | PRISM | RC - PRISM | RC SrcRec | PRISM SrcRec |
| --- | ---: | ---: | ---: | ---: | ---: |
| overall | 0.3980 | 0.4660 | -0.0680 | 0.5584 | 0.7098 |
| single-session-assistant | 0.5536 | 0.9286 | -0.3750 | 0.5714 | 1.0000 |
| temporal-reasoning | 0.1203 | 0.2782 | -0.1579 | 0.3078 | 0.6479 |
| multi-session | 0.3083 | 0.2857 | +0.0226 | 0.5660 | 0.5733 |
| single-session-preference | 0.3333 | 0.1333 | +0.2000 | 0.4667 | 0.5000 |
| single-session-user | 0.7143 | 0.6857 | +0.0286 | 0.7571 | 0.8000 |

The opportunity summary is unambiguous: `source_miss_vs_competitor_hit` dominates M500, with 112 counts in single-session assistant alone across compared baselines. Representative cases show RC often routes to `default`, spends about 4K tokens on irrelevant histories, and answers `INSUFFICIENT`; PRISM/Mem0 select the answer source and answer directly.

Implication: v8 needs an explicit assistant-recall retrieval branch. This is not a readout tweak. The current selector is missing the source.

### O500: when sources are available, remaining losses are readout/schema

O500 is oracle-source diagnostic, so it is not deployable. It is useful because it separates source recall from evidence/readout:

| Slice | RC | PRISM | RC - PRISM | RC SrcRec | PRISM SrcRec |
| --- | ---: | ---: | ---: | ---: | ---: |
| overall | 0.5940 | 0.6580 | -0.0640 | 0.9011 | 0.9781 |
| multi-session | 0.4361 | 0.6541 | -0.2180 | 0.9546 | 0.9475 |
| temporal-reasoning | 0.2782 | 0.3910 | -0.1128 | 0.6924 | 0.9702 |
| single-session-preference | 0.7333 | 0.3333 | +0.4000 | 1.0000 | 1.0000 |
| single-session-user | 0.9571 | 0.8857 | +0.0714 | 1.0000 | 1.0000 |

The multi-session gap is not retrieval: RC source recall is slightly higher than PRISM on that slice. The main diagnosis is `aggregation_readout_or_schema`. Temporal has both partial-chain miss and date-reasoning errors.

Implication: v8 should not only add high-recall retrieval. It also needs a cleaner row-wise multi-session/temporal readout surface, especially for counting, elapsed-time, and chain-completion questions.

## Mechanism Diagnosis

### Weak area 1: assistant direct recall

Current behavior:

- Many assistant-recall queries go through `default` or the wrong contract.
- Selector overweights broad topical overlap and misses the exact prior assistant answer.
- The model then says `INSUFFICIENT` even when a high-recall external memory adapter finds the answer source.

What competitors do better:

- PRISM/Mem0-style adapters expose high-recall candidate sources for "you said / you recommended / remind me / previous chat" questions.
- They often render a tiny compiled answer surface after selecting many candidate tokens.

v8 fix:

- Add an explicit `assistant-recall` contract.
- Trigger from query-only cues such as "you said", "you mentioned", "you recommended", "you wrote", "remind me", "previous conversation/chat", "what was the ... you ...".
- Use high-recall candidate proposal before budgeted compilation:
  - lexical phrase/entity overlap over user and assistant turns;
  - answer-like assistant turns with lists, names, titles, exact numbers, quoted values;
  - neighbor expansion around high-overlap memories;
  - lower penalty for long source memories during candidate proposal, but keep compact rendering.
- Render answer-source snippets as quote/value rows, not raw chronological context.

Acceptance target:

- M500 single-session-assistant should move from 0.5536 to at least 0.80 without dropping S500 overall below current RC.

### Weak area 2: temporal pair completion

Current behavior:

- Temporal examples frequently include only one of two required event anchors.
- Even when one anchor is present, the readout often returns `INSUFFICIENT`.
- In O500, several PRISM wins include both answer sources while RC includes only one.

What competitors do better:

- PRISM-style compact graph bundles often include both event anchors.
- The rendered surface is short, which may reduce reader distraction.

v8 fix:

- Split temporal into two contracts:
  - `temporal-anchor`: find dated events.
  - `temporal-pair`: ensure both endpoints for elapsed/comparison questions are present.
- Add pair-completion expansion: once one dated event is selected, search for another memory matching the other event phrase/entity and a date expression.
- Render a temporal table with columns: event phrase, normalized date, session/time index, source id, evidence quote.
- Add an explicit date-operation readout: before final answer, compute difference/comparison from the table only.

Acceptance target:

- M500 temporal should move from 0.1203 to at least 0.20.
- O500 temporal should improve without increasing `INSUFFICIENT` on full-source cases.

### Weak area 3: multi-session aggregation/readout under oracle-source conditions

Current behavior:

- S500 deployable multi-session is a strength.
- O500 exposes a schema/readout weakness: when source recall is high, RC still loses many multi-session cases to PRISM.

What competitors do better:

- PRISM often gives a concise compiled surface. It does not necessarily retrieve better in O500 multi-session; it renders better.

v8 fix:

- Keep the current multi-session evidence chain, but add a stricter aggregation contract:
  - one row per session/source;
  - normalized value column;
  - operation column: count, latest, compare, list, intersection;
  - final answer must cite row ids used.
- For count/list questions, forbid free-form narrative readout before table aggregation.
- Add a fallback "compact support surface" only when the selected chain is complete but the reader would otherwise answer `INSUFFICIENT`.

Acceptance target:

- Do not regress S500 multi-session.
- Improve O500 multi-session enough to show that the weakness is understood, but do not let this dominate the deployable claim.

### Strong areas to preserve

RC is consistently better on preference and user-fact slices, especially under O500 where source recall is saturated. These routes should remain RC-native and should not be routed into PRISM/Mem0-style high-recall surfaces by default.

Guardrail:

- If the query is preference/user-fact/update with stale alternatives, keep current RC suppression/missing-evidence behavior.
- Candidate-union proposal may add candidates, but it should not replace the evidence-object contract.

## v8 Design

RC-TCMC v8 should be a candidate-union evidence compiler:

1. Route to a contract using query-only cues.
2. Propose candidates from several deterministic sources:
   - existing RC selector;
   - assistant-recall high-recall proposer;
   - temporal pair-completion proposer;
   - graph/neighbor proposer inspired by PRISM/Mem0 adapters.
3. Score candidates with the RC utility objective, adding route-specific coverage features for assistant recall and temporal pair completion.
4. Compile one evidence object `E_z = (z, S_z, A_z, R_z, N_z)`.
5. Render one reader-facing prompt and produce one final answer.

This is not a prediction ensemble because no baseline final answer is used. External adapters only motivate candidate proposal features. The final answer still comes from a single RC evidence object.

## Required Ablations

To prove v8 is a mechanism improvement rather than a hidden ensemble, run:

| Variant | Purpose |
| --- | --- |
| v8 full | proposed pipeline |
| v8 without assistant-recall proposer | isolates assistant recall gain |
| v8 without temporal pair completion | isolates temporal chain gain |
| v8 without graph/neighbor candidate union | tests whether gains come from high-recall proposal |
| v8 candidates rendered raw | tests whether evidence-object rendering still matters |
| v8 on S500/M500/O500 | checks deployable, generalization, and oracle-source behavior |

Report accuracy, answer-source recall, average rendered context tokens, and per-slice deltas.

## Implementation Order

1. Inspect current router/selector/compiler code and identify the narrow hook for adding candidate proposers.
2. Implement `assistant-recall` route and high-recall candidate proposer first.
3. Run S500 and M500 without new API if possible by reusing existing reader/judge scripts; otherwise run DeepSeek-v4-Flash with concurrency.
4. Add temporal pair completion only after assistant-recall improves source recall.
5. Add multi-session aggregation readout if O500 remains the main weakness.
6. Promote v8 to paper main table only if it improves M500/generalization without hurting S500 preference/user/multi-session strengths.

## Code Hooks

The current pipeline can support v8 without a rewrite:

- Router hook: `src/compose_adaptive_task_router.py::classify_heuristic_v5`.
  Add `classify_heuristic_v8` with an explicit `assistant-recall` route instead of mapping assistant-recall cues back to `default`.
- Selection hook: `retrieval/selectors.py`.
  Add `select_assistant_recall_evidence_token_budget` and `select_temporal_pair_evidence_token_budget`. These should return selected memories only; they should not call the reader or use judged outputs.
- Baseline runner hook: `src/run_baselines.py::select_memories`.
  Add method `heuristic_routed_bec_v8`, route to the new selectors, and keep existing RC selectors for preference/user/update/multi-session.
- Rendering hook: `prompt/template.py`.
  Add `assistant_recall_evidence_table` and optionally `temporal_pair_evidence_table`. These should render compact evidence rows, not raw chronological memory lists.
- Evaluation hook: existing judge scripts can evaluate the resulting prediction JSONL. The key additional metric is answer-source recall, already produced by the badcase script.

## Decision Criteria

Use v8 as the new main method only if:

- S500 overall is at least current RC v4, around 0.61 or higher.
- M500 overall beats PRISM-adapted or closes most of the gap.
- M500 assistant improves from 0.5536 to at least 0.80.
- M500 temporal improves from 0.1203 to at least 0.20.
- Preference and user slices do not regress materially.
- Average rendered context stays far below raw 8192-token baselines.

If these conditions fail, keep v4 as the main method and present v8 as a diagnostic iteration showing that the remaining gap is high-recall assistant retrieval plus temporal pair completion.
