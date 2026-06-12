# Minimal Reproduction Path

Last updated: 2026-05-23

This file records the paper-facing reproduction path for RC-TCMC.
It intentionally separates the minimal submission package from the broader exploratory workspace.

## Scope

The minimal path reproduces the current paper draft from cached predictions, judged files, and frozen CSV artifacts.
It does not rerun all API generations by default.

## Environment

Use the local conda environment for Python scripts.
API keys are read from environment variables and are not committed:

```text
DEEPSEEK_API_KEY
DASHSCOPE_API_KEY
```

The LaTeX toolchain is TinyTeX:

```bash
export PATH=<TinyTeX>/bin/universal-darwin:$PATH
```

For Matplotlib scripts, use the project-local config directory:

```bash
export MPLCONFIGDIR=<repo>/memory_mvp/.mplconfig
```

## Frozen Inputs

Main data splits:

```text
data/processed/longmemeval_s500_calibration50_seed42.jsonl
data/processed/longmemeval_s500_heldout450_seed42.jsonl
data/processed/longmemeval_s_500.jsonl
data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl
data/processed/locomo_qa_500_with_dates.jsonl
```

Frozen result directory:

```text
results/paper_freeze_20260521/
```

Reader-calibrated budget curve directory:

```text
results/overnight_20260522_reader_calibrated/
```

## Rebuild Tables

From `memory_mvp/`:

```bash
python scripts/build_paper_freeze_tables.py
python scripts/build_component_ablation_table.py
python scripts/build_bootstrap_summary.py
```

## Rebuild Figures

From `memory_mvp/`:

```bash
MPLCONFIGDIR=<repo>/memory_mvp/.mplconfig python scripts/plot_reader_calibrated_budget_curve.py --summary_csv results/overnight_20260522_reader_calibrated/summary.csv --output_png paper/figures/rc_tcmc_budget_curve.png --output_pdf paper/figures/rc_tcmc_budget_curve.pdf
MPLCONFIGDIR=<repo>/memory_mvp/.mplconfig python scripts/plot_ablation_waterfall.py
MPLCONFIGDIR=<repo>/memory_mvp/.mplconfig python scripts/build_showcase_panel.py
```

Figure 1 is currently supplied as:

```text
paper/figures/rc_tcmc_overview_case_guided_final.pdf
```

For final submission, it should ideally be rebuilt as an editable vector asset.

## Compile Paper

From `memory_mvp/paper/`:

```bash
PATH=<TinyTeX>/bin/universal-darwin:$PATH latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
PATH=<TinyTeX>/bin/universal-darwin:$PATH latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
```

Expected outputs:

```text
paper/main.pdf          # 8 pages
paper/supplement.pdf    # 4 pages
```

## Paper-Facing Indexes

```text
docs/final_paper_artifacts_index.md
docs/reproducibility_appendix_paper_ready_20260522.md
docs/figure_system_20260523.md
docs/submission_readiness_checklist_20260523.md
```

## Release Cleanup Still Needed

Before public artifact release:

1. Move exploratory scripts and scratch results out of the minimal release path.
2. Add a small `scripts/reproduce_paper.sh` wrapper after paths are finalized.
3. Provide a small cached sample for smoke testing without API calls.
4. Document how to rerun API-based judgments separately from cached-result reproduction.
