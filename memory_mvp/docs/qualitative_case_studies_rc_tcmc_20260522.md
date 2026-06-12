# Qualitative Case Studies for RC-TCMC

Purpose:

> Provide paper-ready qualitative evidence that RC-TCMC succeeds because it compiles reader-usable evidence, not because it simply uses more context.

The main contrast below is:

```text
DeepSeek-Chat reader
RC-TCMC@2048 vs relevance_topk@8192
```

Overall pairwise counts:

```text
RC-TCMC@2048 wins: 135
relevance@8192 wins: 27
both correct: 112
both wrong: 176
```

This is the strongest qualitative claim:

> A smaller compiled evidence context beats a much larger relevance-retrieved context on many examples.

## Case 1: Knowledge Update / Stale Evidence

QID:

```text
08e075c7
```

Question:

```text
How long have I been using my Fitbit Charge 3?
```

Gold:

```text
9 months
```

Predictions:

| Method | Budget | Prediction | Judge | Estimated input tokens |
| --- | ---: | --- | --- | ---: |
| RC-TCMC | 2048 | 9 months | correct | 873 |
| relevance top-k | 8192 | 6 months | incorrect | 7776 |

What happened:

- relevance@8192 retrieved an older answer evidence item and many unrelated distractors;
- RC-TCMC selected the newer/current evidence and rendered it as a personal-fact evidence table;
- the reader answered the updated value rather than the stale value.

Paper takeaway:

> More retrieved context can preserve stale evidence; task-conditioned evidence compilation can suppress stale readings even with fewer tokens.

## Case 2: Knowledge Update / Numeric Accumulation

QID:

```text
01493427
```

Question:

```text
How many new postcards have I added to my collection since I started collecting again?
```

Gold:

```text
25
```

Predictions:

| Method | Budget | Prediction | Judge | Estimated input tokens |
| --- | ---: | --- | --- | ---: |
| RC-TCMC | 2048 | 25 | correct | 754 |
| relevance top-k | 8192 | 17 | incorrect | 8265 |

What happened:

- relevance@8192 selected an earlier evidence item and multiple semantically adjacent but irrelevant conversations;
- RC-TCMC selected the update evidence and compiled it into a compact personal-fact table;
- the reader used the latest accumulated count.

Paper takeaway:

> Long-horizon memory questions often require version-aware evidence, not just semantically similar snippets.

## Case 3: Multi-Session Count / Distractor Overload

QID:

```text
00ca467f
```

Question:

```text
How many doctor's appointments did I go to in March?
```

Gold:

```text
2
```

Predictions:

| Method | Budget | Prediction | Judge | Estimated input tokens |
| --- | ---: | --- | --- | ---: |
| RC-TCMC | 2048 | 2 | correct | 1644 |
| relevance top-k | 8192 | INSUFFICIENT | incorrect | 8149 |

What happened:

- relevance@8192 filled most of the context with generic or unrelated medical-looking text;
- RC-TCMC routed the query to a multi-session evidence/aggregation schema;
- the reader saw the relevant appointment evidence as a countable chain rather than as scattered snippets.

Paper takeaway:

> Multi-session memory is not just retrieval; the model needs a constructed evidence chain that exposes countable events.

## Case 4: Preference Recommendation / Readout Mismatch

QID:

```text
06878be2
```

Question:

```text
Can you suggest some accessories that would complement my current photography setup?
```

Gold:

```text
The user would prefer Sony-compatible accessories or high-quality photography gear.
```

Predictions:

| Method | Budget | Prediction | Judge | Estimated input tokens |
| --- | ---: | --- | --- | ---: |
| RC-TCMC | 2048 | flash protection, external battery pack, camera bags | correct | 1136 |
| relevance top-k | 8192 | INSUFFICIENT | incorrect | 8261 |

What happened:

- relevance@8192 failed to surface the user-specific camera setup strongly enough for the reader;
- RC-TCMC selected a compact preference-related session and produced a concrete personalized recommendation;
- this case motivated the `preference_recommendation_answer` operator.

Paper takeaway:

> Preference memory requires recommendation-oriented readout, not merely preference profile extraction.

## How to Use These in the Paper

Use two examples in the main paper:

1. Case 1 or Case 2 for stale/update memory.
2. Case 3 for multi-session aggregation.

Move Case 4 to appendix or limitations/future-work:

> It shows a real weakness and a concrete next operator, but the recommendation operator is not yet part of the frozen main result.

## Source Artifacts

Full extracted case dumps:

```text
docs/cases_deepseek_tcmc2048_vs_relevance8192.md
docs/cases_qwen_tcmc2048_vs_relevance8192.md
```
