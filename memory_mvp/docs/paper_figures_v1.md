# Paper Figures v1

Last updated: 2026-05-22, Asia/Shanghai

This file freezes the current figure/table plan for the first paper draft.

## Figure 1: TCMC Overview

Status: generated as SVG.

File:

- `docs/figures/tcmc_pipeline_overview.svg`

Content:

```text
memory bank + query
  -> task router
  -> budgeted evidence selector
  -> task-conditioned evidence compiler
  -> reader
  -> answer
```

Purpose:

- show that TCMC is not a plain retriever;
- separate selection from evidence compilation;
- introduce specialist schemas and conservative routing.

Suggested caption:

> Overview of Task-Conditioned Memory Compilation. Instead of retrieving a single relevance-ranked context, TCMC routes each query to a task-specific evidence compiler under a token budget.

## Figure 2: Accuracy vs Budget

Status: generated.

Files:

- `results/paper_freeze_20260521/tcmc_v4_budget_curve.png`
- `results/paper_freeze_20260521/tcmc_v4_budget_curve.csv`
- `results/paper_freeze_20260521/tcmc_v4_budget_curve.md`

Key numbers:

| Dataset | Budget | relevance_topk | routed_bec | TCMC_nonoracle_v4 |
| --- | ---: | ---: | ---: | ---: |
| LongMemEval-S500 | 1024 | 0.1160 | 0.2420 | 0.3380 |
| LongMemEval-S500 | 2048 | 0.1520 | 0.4320 | 0.5240 |
| LongMemEval-S500 | 4096 | 0.1920 | 0.5380 | 0.6240 |
| LongMemEval-S500 | 8192 | 0.3060 | 0.5340 | 0.6140 |
| LongMemEval-Mixed-Stress | 1024 | 0.0897 | 0.2308 | 0.4103 |
| LongMemEval-Mixed-Stress | 2048 | 0.0962 | 0.4038 | 0.5321 |
| LongMemEval-Mixed-Stress | 4096 | 0.1218 | 0.4744 | 0.6603 |
| LongMemEval-Mixed-Stress | 8192 | 0.2564 | 0.4872 | 0.6603 |

Purpose:

- show the budgeted-memory claim directly;
- show that TCMC is strongest at realistic budgets;
- show that simply increasing relevance_topk budget is not enough.

Suggested caption:

> Accuracy under different token budgets. TCMC consistently improves over relevance top-k and budgeted evidence coverage, especially on the mixed stress set where irrelevant, stale, or task-mismatched evidence makes naive retrieval brittle.

## Table 1: Main Results

Status: generated.

Files:

- `results/paper_freeze_20260521/final_main_table.md`
- `results/paper_freeze_20260521/final_main_table.csv`

Use this as the main quantitative table.

Purpose:

- report LongMemEval-S500;
- report mixed stress;
- report LoCoMo targeted generalization.

Key LoCoMo result:

| Method | Overall | Temporal | Multi-hop |
| --- | ---: | ---: | ---: |
| `routed_bec` | 0.4300 | 0.2967 | 0.4091 |
| `TCMC_temporal_entity_event_graph_gate_v2` | 0.5040 | 0.6923 | 0.4091 |

Interpretation:

- strong temporal generalization;
- no multi-hop solution claim.

## Table 2: Component Ablation

Status: generated.

Files:

- `results/paper_freeze_20260521/component_ablation_table.md`
- `results/paper_freeze_20260521/component_ablation_table.csv`
- `results/paper_freeze_20260521/component_ablation_pairwise.md`
- `results/paper_freeze_20260521/component_ablation_pairwise.csv`
- `results/paper_freeze_20260521/component_ablation_ci_summary.md`

Purpose:

- show which components matter;
- show why unconditional specialist operators are unsafe;
- justify conservative routing.

Key takeaways:

- LongMemEval-S500: `TCMC_v4` beats `compiler_v2` by +0.0920, 95% CI [+0.0640, +0.1220].
- Mixed stress: task-conditioned compiler beats routed BEC by +0.1090, 95% CI [+0.0641, +0.1603].
- Mixed stress: slot/table operators beat versioned readout by +0.0513, 95% CI [+0.0192, +0.0897].

## Figure 3: Failure Boundary / Multi-Hop Bottleneck

Status: write from existing tables; optional plot later.

Source:

- `docs/multihop_bottleneck_conclusion.md`
- `results/entity_event_graph_reader_temporal_gate_v2/locomo_temporal_graph_gate_v2_by_category.md`

Core evidence:

| Variant | LoCoMo Multi-hop Accuracy |
| --- | ---: |
| `routed_bec` | 0.4091 |
| `tcmc_temporal` | 0.4091 |
| `graph_gate_v1` | 0.4091 |
| `graph_gate_v2` | 0.4091 |

Purpose:

- make the limitation explicit;
- show that TCMC improves evidence construction but does not solve all reasoning;
- motivate future relation-aware inferential readout.

## Figure 4: Qualitative Evidence Compilation Cases

Status: source cases exist; final visual layout pending.

Source:

- `results/paper_freeze_20260521/cases_s500_tcmc_v4_vs_routed_bec.md`
- `results/paper_freeze_20260521/cases_locomo_temporal_duration_vs_routed_bec.md`
- `docs/qualitative_case_studies.md`

Purpose:

- show that gains are not just from retrieving different memories;
- show how compiled evidence changes the reader's behavior;
- provide interpretable examples for knowledge updates, multi-session aggregation, and temporal reasoning.
