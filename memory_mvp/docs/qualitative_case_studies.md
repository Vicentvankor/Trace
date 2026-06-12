# Qualitative Case Studies

Last updated: 2026-05-21

## Purpose

These cases are meant to support the mechanism claim behind TCMC:

> The main improvement often does not come from selecting entirely different memories. It comes from compiling the selected memories into the right evidence schema and applying the right readout operator.

Full raw case dumps:

- `results/paper_freeze_20260521/cases_s500_tcmc_v4_vs_routed_bec.md`
- `results/cross_model_s300_deepseek_chat/cases_tcmc_v4_vs_unconditional_compiler_v2.md`
- `results/paper_freeze_20260521/cases_locomo_temporal_duration_vs_routed_bec.md`

## Case Set 1: LongMemEval-S500, TCMC vs routed_bec

Pairwise counts:

```text
A = TCMC_nonoracle_v4
B = routed_bec
n = 500
A correct, B wrong = 54
B correct, A wrong = 11
both correct = 258
both wrong = 177
```

Representative wins:

| qid | Question | Gold | TCMC | routed_bec | Mechanism |
| --- | --- | --- | --- | --- | --- |
| 6d550036 | How many projects have I led or am currently leading? | 2 | 2 | 1 | multi-session aggregation readout |
| gpt4_d84a3211 | Total money spent on bike-related expenses? | $185 | $185 | INSUFFICIENT | sum-money operator |
| 46a3abf7 | How many tanks do I currently have? | 3 | 3 | 2 | distinct count / current-state aggregation |
| 28dc39ac | How many hours have I spent playing games in total? | 140 hours | 140 hours | 105 hours | sum-duration operator |

Important detail: in these examples, the selected memories are often shared between TCMC and routed_bec. The difference is that TCMC uses a multi-session evidence chain and task-specific readout, while routed_bec asks the reader to infer the aggregation directly.

This supports:

```text
Selection alone is not enough; memory must be compiled into a readable task schema.
```

## Case Set 2: Cross-Model S300, TCMC vs Unconditional compiler_v2

Pairwise counts:

```text
A = TCMC_nonoracle_v4
B = compiler_v2_unconditional
n = 300
A correct, B wrong = 33
B correct, A wrong = 1
both correct = 167
both wrong = 99
```

Representative wins:

| qid | Question | Gold | TCMC | compiler_v2_unconditional | Mechanism |
| --- | --- | ---: | ---: | --- | --- |
| 01493427 | How many new postcards have I added since collecting again? | 25 | 25 | INSUFFICIENT | ordinary KU should use personal fact table, not versioned table |
| 07741c44 | Where do I initially keep my old sneakers? | under my bed | under my bed | INSUFFICIENT | versioned schema over-filters evidence |
| 0e4e4c46 | Current highest score in Ticket to Ride? | 132 | 132 | INSUFFICIENT | unconditional versioned readout misses ordinary evidence |

This supports:

```text
Specialized compilers are harmful when applied unconditionally.
The router is a core method component, not engineering glue.
```

## Case Set 3: LoCoMo Temporal, temporal_duration vs routed_bec

Pairwise counts:

```text
A = locomo_temporal_duration
B = routed_bec
n = 500
A correct, B wrong = 22
B correct, A wrong = 11
both correct = 204
both wrong = 263
```

Representative wins:

| qid | Question | Gold | temporal_duration | routed_bec | Mechanism |
| --- | --- | --- | --- | --- | --- |
| conv-26_qa_0001 | When did Melanie paint a sunrise? | 2022 | 2022 | 8 May 2023 | temporal reference resolution |
| conv-26_qa_0006 | When is Melanie planning on going camping? | June 2023 | June 2023 | INSUFFICIENT | temporal evidence readout |
| conv-26_qa_0010 | How long has Caroline had her current group of friends? | 4 years | 4 years | INSUFFICIENT | duration operator |
| conv-26_qa_0012 | How long ago was Caroline's 18th birthday? | 10 years ago | 10 years ago | INSUFFICIENT | duration operator |

Again, the selected memories are often identical. The improvement comes from the temporal readout instruction/operator.

## Current Failure Signal

The large both-wrong count on LoCoMo, 263/500 for temporal_duration vs routed_bec and 276/500 in the bottleneck taxonomy, is not a small bug. It means the current compiler is incomplete for LoCoMo.

Main missing pieces:

- entity-event chains for single-hop and multi-hop QA
- stronger source selection for open-domain questions
- explicit relative-date arithmetic
- reader-aware evidence layout for long dialogue sessions

## Paper Use

Use these cases in the paper as follows:

1. Main text: include one TCMC win over routed_bec for multi-session aggregation.
2. Main text: include one router win over unconditional compiler_v2.
3. Appendix: include LoCoMo temporal wins and LoCoMo both-wrong failures.
