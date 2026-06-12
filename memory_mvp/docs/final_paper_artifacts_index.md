# Final Paper Artifacts Index

Last updated: 2026-05-23, Asia/Shanghai

This file is the current paper-facing artifact index. Use it when writing the paper draft.

## Frozen Claim

- `docs/paper_claim_freeze.md`
- `docs/paper_draft_v1.md`
- `docs/main_paper_v2_plan.md`
- `docs/next_steps_after_v2.md`
- `paper/main.tex`
- `paper/supplement.tex`
- `paper/references.bib`
- `docs/figure_system_20260523.md`
- `docs/reviewer_attack_response_paper_ready_20260523.md`
- `docs/appendix_case_studies_paper_ready_20260523.md`
- `docs/reproducibility_appendix_paper_ready_20260522.md`
- `docs/references_and_terminology_audit_20260523.md`
- `docs/submission_readiness_checklist_20260523.md`
- `REPRODUCTION.md`

Core claim:

> Long-horizon assistant memory is not only a retrieval problem. Under a token budget, systems must compile task-appropriate evidence for the reader.

## Main Tables

- `results/paper_freeze_20260521/final_main_table.md`
- `results/paper_freeze_20260521/final_main_table.csv`

Use for:

- LongMemEval-S500 main results;
- LongMemEval mixed stress main results;
- LoCoMo-QA500 targeted generalization results.

## Ablation Tables

- `results/paper_freeze_20260521/component_ablation_table.md`
- `results/paper_freeze_20260521/component_ablation_table.csv`
- `results/paper_freeze_20260521/component_ablation_pairwise.md`
- `results/paper_freeze_20260521/component_ablation_pairwise.csv`
- `results/paper_freeze_20260521/component_ablation_ci_summary.md`

Use for:

- component contribution;
- pairwise wins/losses;
- bootstrap confidence intervals.

## Figures

- `paper/figures/rc_tcmc_overview_case_guided_final.pdf`
- `paper/figures/rc_tcmc_budget_curve.pdf`
- `paper/figures/rc_tcmc_ablation_waterfall.pdf`
- `paper/figures/rc_tcmc_showcase_panel.pdf`
- `results/paper_freeze_20260521/tcmc_v4_budget_curve.png`
- `docs/figure_system_20260523.md`

Use for:

- method overview;
- budget curve across LongMemEval-S500 and mixed stress;
- component mechanism;
- qualitative appendix cases;
- figure/table naming and palette consistency.

## Method Docs

- `docs/paper_draft_v1.md`
- `docs/related_work_v1.md`
- `docs/method_v3_tcmc.md`
- `docs/method_formal_tcmc.md`
- `docs/task_conditioned_memory_compiler.md`

Use `docs/method_v3_tcmc.md` as the primary source for the current Method section.
Use `docs/paper_draft_v1.md` as the current full-paper draft.

## Analysis Docs

- `docs/reviewer_attack_response_paper_ready_20260523.md`
- `docs/appendix_case_studies_paper_ready_20260523.md`
- `docs/reproducibility_appendix_paper_ready_20260522.md`
- `docs/figure_system_20260523.md`
- `docs/references_and_terminology_audit_20260523.md`
- `docs/submission_readiness_checklist_20260523.md`
- `REPRODUCTION.md`
- `docs/paper_results_v1.md`
- `docs/reproducibility_appendix_v1.md`
- `docs/cross_model_validation_protocol_v1.md`
- `docs/multihop_bottleneck_conclusion.md`
- `docs/multihop_decision_memo.md`
- `docs/locomo_targeted_validation.md`
- `docs/qualitative_case_studies.md`
- `docs/results_section_tcmc.md`
- `docs/stress_benchmark_protocol.md`
- `docs/stress_benchmark_protocol_v1.md`
- `docs/mixed_stress_protocol.md`

Use for:

- failure analysis;
- LoCoMo temporal/multi-hop boundary;
- stress benchmark protocol;
- qualitative examples.
