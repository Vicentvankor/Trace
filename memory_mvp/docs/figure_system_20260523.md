# Figure and Table System

Last updated: 2026-05-23

Purpose: keep the paper figures, tables, captions, and appendix artifacts aligned around one story:

> Long context is not memory; under budget, memory must be compiled into reader-usable task evidence.

## Main Figure/Table Roles

| Paper slot | Artifact | Role | Reviewer-facing question |
| --- | --- | --- | --- |
| Figure 1 | `paper/figures/rc_tcmc_overview_case_guided_final.pdf` | Method overview with running case | What is RC-TCMC, and why is it not raw retrieval? |
| Figure 2 | `paper/figures/rc_tcmc_budget_curve.pdf` | Accuracy vs budget | Does compiled evidence beat deeper raw relevance retrieval? |
| Figure 3 | `paper/figures/rc_tcmc_ablation_waterfall.pdf` | Component contribution | Which pieces matter: coverage, compilation, calibration? |
| Figure 4 / Appendix | `paper/figures/rc_tcmc_showcase_panel.pdf` | Qualitative mechanism | What does a difficult long-memory case look like? |
| Table 1 | `results/paper_freeze_20260521/final_main_table.csv` | Main held-out result | Does RC-TCMC generalize across two API readers? |
| Table 2 | same-selection rendering control | Representation control | Is the gain beyond selection/reranking? |
| Table 3 | calibration regression / ablation | Reader calibration | Why is reader-specific calibration necessary? |
| Appendix table | `results/paper_validation/*audit*` | Judge reliability | Is the semantic judge credible enough for the reported claims? |
| Appendix table | case-study docs | Failure/success cases | Where does the method help and where does it still fail? |

## Visual Hierarchy

The figures should follow this order in the reader's mind:

1. **Figure 1: method object**
   - Visual center: `Compiled Evidence Object E_z`.
   - Message: RC-TCMC compiles memories into an intermediate representation, not a longer prompt.
   - Baseline Top-k should remain a small inset.

2. **Budget curve: empirical thesis**
   - Visual center: RC-TCMC curve crossing or exceeding relevance at larger budgets.
   - Message: smaller compiled evidence can outperform larger raw retrieval.

3. **Ablation: mechanism**
   - Visual center: stepwise contribution from evidence coverage, schema compilation, and calibration.
   - Message: gains are not one magic prompt; they come from evidence construction and reader calibration.

4. **Case study: interpretability**
   - Visual center: raw memory conflict versus compiled answer evidence.
   - Message: the method resolves stale/update, aggregation, and distractor failures in concrete long-memory cases.

## Palette and Style

Use one consistent academic palette:

| Semantic role | Color suggestion | Use |
| --- | --- | --- |
| RC-TCMC / compiled evidence | muted teal `#0B6B6B` | method boxes, main curve |
| Budget / selection | muted amber `#B7791F` | budget selector, budget annotations |
| Baselines / raw context | neutral gray `#6B7280` | relevance top-k, recency, naive raw memory |
| Failure or suppressed evidence | soft gray/dashed lines, not red | stale/distractor suppression |
| Background | white or very light gray | no gradients, no dark panels |

Avoid red warning labels, large slogan banners, decorative icons, and all-caps promotional text.
Use mathematical labels and small structural icons only when they clarify the algorithmic object.

## Naming Rules

Use these names consistently:

- `RC-TCMC`, not mixed variants like `ours`, `compiler`, or `current_best` in final paper figures.
- `relevance top-k`, not `relevance@k` except inside compact plot legends.
- `compiled evidence`, not `formatted prompt` or `structured prompt`.
- `raw memory list`, not `full context` when the baseline is relevance-rendered selected memories.
- `reader calibration`, not `validation trick`.

## Caption Rules

Every caption should answer one concrete question.

- Figure 1 caption: define the method object.
- Budget curve caption: state the budget-efficiency result.
- Ablation caption: state the mechanism decomposition.
- Case caption: state that cases illustrate mechanisms and are not standalone evidence.

Avoid captions that only describe what is visually obvious.

## Appendix Figure/Table Placement

Recommended supplement order:

1. Evidence schema table.
2. Frozen split/artifact table.
3. Main held-out result table.
4. Pairwise case-study count table.
5. Qualitative case table and showcase panel.
6. Reviewer-risk control table.
7. Judge audit paths and summary.

This keeps the appendix aligned with the main paper rather than becoming a dump of late-stage experiments.

## Remaining Visual Debt

1. **Figure 1 is currently image-generated PDF.**
   - It is acceptable for drafting and visual alignment.
   - For final submission, rebuild as editable vector in Figma/TikZ/SVG to prevent font and alignment artifacts.

2. **Budget curve needs final palette pass.**
   - RC-TCMC should use muted teal.
   - Relevance top-k should use gray.
   - If DeepSeek/Qwen readers appear in the same plot, distinguish by line style rather than introducing many colors.

3. **Ablation figure should match budget curve style.**
   - Use the same teal/amber/gray palette.
   - Avoid dense labels inside bars; put exact values in the caption or table.

4. **Appendix tables should be compact.**
   - Use schema-level summaries, not long raw examples.
   - Put full raw cases in markdown artifacts if needed.

## Current Best Figure Assets

| Asset | Status |
| --- | --- |
| `paper/figures/rc_tcmc_overview_case_guided_final.pdf` | Current Figure 1 candidate |
| `paper/figures/rc_tcmc_showcase_panel.pdf` | Appendix case-study panel |
| `paper/figures/rc_tcmc_ablation_waterfall.pdf` | Main/appendix ablation candidate |
| `paper/figures/rc_tcmc_budget_curve.pdf` | Current Figure 2 candidate |
| `results/analysis/paper_budget_curves.png` | Older budget curve; do not use in final draft |
| `results/analysis/current_best_budget_curve_s500.png` | Diagnostic curve; do not use in final draft |
