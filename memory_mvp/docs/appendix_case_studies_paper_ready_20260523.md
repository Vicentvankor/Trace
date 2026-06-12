# Appendix Case Studies: Paper-Ready Version

Purpose: provide qualitative examples for the supplement that explain why compiled evidence helps under budget. These are not anecdotal proof; they illustrate mechanisms already supported by the S500, budget-curve, same-selection, and ablation results.

## Pairwise Setup

Reader: DeepSeek-Chat
Comparison: `RC-TCMC@2048` versus `relevance_topk@8192`

Pairwise counts:

| Outcome | Count |
| --- | ---: |
| RC-TCMC correct, relevance wrong | 135 |
| relevance correct, RC-TCMC wrong | 27 |
| both correct | 112 |
| both wrong | 176 |

Interpretation:

> A smaller compiled evidence context often beats a much larger raw relevance context, indicating that the bottleneck is not only source depth but reader-usable evidence construction.

## Case 1: Knowledge Update / Stale Evidence

QID: `08e075c7`

Question:

> How long have I been using my Fitbit Charge 3?

Gold answer:

> 9 months

| Method | Budget | Prediction | Judge | Approx. input tokens |
| --- | ---: | --- | --- | ---: |
| RC-TCMC | 2048 | 9 months | correct | 873 |
| relevance top-k | 8192 | 6 months | incorrect | 7776 |

Mechanism:
- Raw relevance retrieves older plausible evidence plus distractors.
- RC-TCMC exposes the current answer evidence and suppresses stale alternatives.
- The reader receives an update-oriented evidence object rather than a mixed memory list.

Paper-safe takeaway:

> Update memory requires current-value exposure and stale suppression; deeper relevance retrieval can preserve stale evidence rather than resolve it.

## Case 2: Knowledge Update / Accumulated Count

QID: `01493427`

Question:

> How many new postcards have I added to my collection since I started collecting again?

Gold answer:

> 25

| Method | Budget | Prediction | Judge | Approx. input tokens |
| --- | ---: | --- | --- | ---: |
| RC-TCMC | 2048 | 25 | correct | 754 |
| relevance top-k | 8192 | 17 | incorrect | 8265 |

Mechanism:
- Raw relevance favors earlier or adjacent collection facts.
- RC-TCMC compiles the updated count into a compact evidence object.
- The reader sees the latest accumulated value instead of reconciling scattered versions.

Paper-safe takeaway:

> Versioned user facts require operation-specific evidence, not just semantically similar snippets.

## Case 3: Multi-Session Aggregation / Distractor Overload

QID: `00ca467f`

Question:

> How many doctor's appointments did I go to in March?

Gold answer:

> 2

| Method | Budget | Prediction | Judge | Approx. input tokens |
| --- | ---: | --- | --- | ---: |
| RC-TCMC | 2048 | 2 | correct | 1644 |
| relevance top-k | 8192 | INSUFFICIENT | incorrect | 8149 |

Mechanism:
- Raw relevance fills context with medical-looking but non-countable snippets.
- RC-TCMC compiles a countable evidence chain across sessions.
- The reader receives aggregation-ready evidence.

Paper-safe takeaway:

> Multi-session memory often fails because the reader lacks an aggregation object, not because the raw context is too short.

## Case 4: Preference Readout Boundary

QID: `06878be2`

Question:

> Can you suggest some accessories that would complement my current photography setup?

Gold answer:

> The user would prefer Sony-compatible accessories or high-quality photography gear.

| Method | Budget | Prediction | Judge | Approx. input tokens |
| --- | ---: | --- | --- | ---: |
| RC-TCMC | 2048 | flash protection, external battery pack, camera bags | correct | 1136 |
| relevance top-k | 8192 | INSUFFICIENT | incorrect | 8261 |

Mechanism:
- RC-TCMC can surface user-specific preference evidence.
- However, preference remains a known weak slice in the frozen main method.
- Recommendation-oriented readout is promising but reported only as diagnostic.

Paper-safe takeaway:

> Preference memory requires a readout objective aligned with recommendation, not only profile extraction.

## Suggested Supplement Layout

1. Start with the pairwise counts table.
2. Show three cases: update stale evidence, update accumulated count, multi-session aggregation.
3. Put preference as a boundary case, not a main success claim.
4. End with a short note: qualitative cases illustrate mechanisms; quantitative claims are from held-out S500, budget curves, same-selection control, and bootstrap CIs.

## Source Artifacts

- `docs/cases_deepseek_tcmc2048_vs_relevance8192.md`
- `docs/cases_qwen_tcmc2048_vs_relevance8192.md`
- `figures/rc_tcmc_showcase_panel.pdf`
