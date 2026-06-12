# RC-TCMC v7 Recall/Temporal Hybrid Diagnostic

Date: 2026-05-25

This note records a method-iteration diagnostic motivated by the M500/O500 comparisons against retrieval-heavy adapters. It is not promoted to the paper's main method because the overall improvement over the current deployable RC-TCMC row is small and not statistically stable.

## Motivation

The external adapter diagnostics identify two weak regions for RC-TCMC:

- Single-session assistant recall: retrieval-heavy raw/graph memory surfaces often retrieve the exact answer source better than the RC selector.
- Temporal reasoning: PRISM-adapted compact structured evidence often has better temporal source exposure, although elapsed-time reasoning remains difficult.

RC-TCMC remains stronger on preference readout, user-memory readout, and many multi-session aggregation cases.

## Protocol

- Dataset: `data/processed/longmemeval_s500_heldout450_seed13.jsonl`
- No new API calls: this composes already judged prediction artifacts.
- Base source: `nonoracle_adaptive_v4_seed13` RC-TCMC.
- `default` route: Mem0-style adapter, mostly capturing assistant-recall/default cases.
- `temporal-reasoning` route: PRISM-adapted structured compiler.
- All other routes: RC-TCMC.
- Router: existing no-label `heuristic_v5`; it uses question text and memory text, not benchmark question-type labels.

## Results

| Method | Overall | Ctx Tok. | KU | MS | Assistant | Preference | User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RC-TCMC adaptive v4 | 0.6111 | 1485 | 0.7571 | 0.6500 | 0.8600 | 0.4074 | 0.8730 | 0.2917 |
| Mem0-style adapter | 0.5289 | 8120 | 0.7429 | 0.3083 | 0.9800 | 0.2593 | 0.8889 | 0.3083 |
| PRISM-adapted | 0.5733 | 208 | 0.7857 | 0.4583 | 0.9400 | 0.1111 | 0.8571 | 0.3667 |
| Hybrid v7 | 0.6267 | 1996 | 0.7143 | 0.6500 | 0.9800 | 0.4444 | 0.8571 | 0.3250 |

Hybrid v7 versus RC-TCMC adaptive v4:

- Overall delta: +0.0156, paired-bootstrap 95% CI [-0.0133, 0.0444].
- Assistant delta: +0.1200, CI [0.0400, 0.2200].
- Temporal delta: +0.0333, CI [-0.0583, 0.1250].
- KU delta: -0.0429, CI [-0.1000, 0.0000].
- User delta: -0.0159, CI [-0.0476, 0.0000].

Hybrid v7 versus PRISM-adapted:

- Overall delta: +0.0533, paired-bootstrap 95% CI [0.0111, 0.0956].
- Gains come from multi-session (+0.1917), preference (+0.3333), and assistant (+0.0400).
- PRISM remains stronger on temporal by -0.0417, CI [-0.1000, 0.0083].

## Decision

Do not replace the main RC-TCMC row with v7 yet. The hybrid confirms the weak subdomains, but it is a method mixture with higher context cost and a non-significant overall gain over the current main method. It is better used as an iteration note and future-direction evidence:

1. Add an explicit assistant-recall retrieval branch in a future RC-TCMC implementation.
2. Improve temporal readout with symbolic/date computation rather than only PRISM-style compact rendering.
3. Preserve RC-TCMC's preference, user-memory, and multi-session evidence object strengths.

Artifacts:

- `results/rc_tcmc_iteration_20260525/hybrid_v7_recall_temporal/comparison_table.md`
- `results/rc_tcmc_iteration_20260525/hybrid_v7_recall_temporal/pairwise_hybrid_v7_vs_rc.md`
- `results/rc_tcmc_iteration_20260525/hybrid_v7_recall_temporal/pairwise_hybrid_v7_vs_prism.md`
