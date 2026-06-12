# Non-Oracle V3 Improvement

Last updated: 2026-05-24

Purpose: close the deployable non-oracle gap and improve the temporal/preference weak slices without using benchmark `question_type` at inference time.

## Method Change

Added:

```text
src/compose_adaptive_task_router.py::classify_heuristic_v5
src/run_baselines.py --methods heuristic_routed_bec_v2
src/run_baselines.py --methods heuristic_routed_bec_v3
```

Key changes:

- Remove the global memory-bank update marker trigger from the deployable router.
- Add explicit `single-session-preference` route for recommendation/tips/advice questions.
- Add an assistant-recall guard so previous-chat questions remain on the raw chronological/default route.
- Add query-driven personal-fact/update routing for user-memory questions.
- Use `preference_recommendation_answer` automatically for the preference route.
- Use v3 temporal policy with the v5 router plus stale-filtered temporal evidence for temporal questions.

## Main Result

Artifacts:

```text
results/nonoracle_improvement_20260524/nonoracle_v3_main_table.md
results/nonoracle_improvement_20260524/heuristic_routed_bec_v3_merged/judged_heuristic_routed_bec_v3_merged_k4096.jsonl
```

Heldout450, DeepSeek-Chat reader, DeepSeek-v4-Flash semantic judge:

| Method | Overall | KU | MS | Assistant | Preference | User | Temporal | Rendered tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| relevance top-k 4096 | 0.1933 | 0.1429 | 0.1167 | 0.8800 | 0.0000 | 0.1587 | 0.0750 | 3925.88 |
| strongest raw 8192 | 0.3044 | 0.4714 | 0.1667 | 0.9000 | 0.0000 | 0.3810 | 0.1250 | 7989.81 |
| old no-label heuristic | 0.3778 | 0.6143 | 0.3000 | 0.6800 | 0.0000 | 0.5238 | 0.2000 | 1914.05 |
| `heuristic_routed_bec_v3_merged` | 0.5200 | 0.8000 | 0.3667 | 0.9000 | 0.3333 | 0.8571 | 0.2167 | 1447.57 |
| label-assisted routed_bec | 0.5267 | 0.8286 | 0.3917 | 0.9000 | 0.1481 | 0.8889 | 0.2250 | 1482.89 |

Interpretation:

- The deployable no-label gap is now small: `0.5200` versus `0.5267`, delta `-0.0067`.
- The old no-label row improves by `+0.1422`.
- Preference improves from `0.0000` in the old no-label row to `0.3333`.
- Temporal improves only modestly from old no-label `0.2000` to `0.2167`, and remains below a strong solved-task threshold.

## Pairwise Against Label-Assisted Row

Artifact:

```text
results/nonoracle_improvement_20260524/v3_merged_vs_label_assisted_pairwise.md
```

| Slice | n | V3 no-label | Label-assisted | Delta | V3 wins | Label wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 450 | 0.5200 | 0.5267 | -0.0067 | 14 | 17 |
| knowledge-update | 70 | 0.8000 | 0.8286 | -0.0286 | 1 | 3 |
| multi-session | 120 | 0.3667 | 0.3917 | -0.0250 | 6 | 9 |
| assistant | 50 | 0.9000 | 0.9000 | 0.0000 | 1 | 1 |
| preference | 27 | 0.3333 | 0.1481 | +0.1852 | 5 | 0 |
| user | 63 | 0.8571 | 0.8889 | -0.0317 | 0 | 2 |
| temporal | 120 | 0.2167 | 0.2250 | -0.0083 | 1 | 2 |

This supports replacing the earlier weak no-label row with the v3 deployable row.

## Remaining Boundary

Temporal remains the main unsolved category:

- V3 temporal: `0.2167`.
- Label-assisted temporal: `0.2250`.
- Both remain low despite the selector/rendering changes.

Paper-safe claim:

> The deployable router now largely closes the label-assisted routing gap on heldout450. RC-TCMC is strongest on update, user-memory, and preference-recommendation readout; temporal ordering and elapsed-time reasoning remain open failure modes.
