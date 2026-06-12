# Paper Compile Notes

Last updated: 2026-05-22, Asia/Shanghai

## Current Status

`paper/main.tex` builds as a real LaTeX PDF with the official ICML 2026 style.
`paper/supplement.tex` builds as a standalone supplementary PDF.

Generated PDF:

```text
paper/main.pdf
paper/supplement.pdf
```

The current main build is an 8-page ICML-format draft. The supplement is 4 pages.
Both compile successfully. Remaining LaTeX messages are layout warnings, not fatal build errors.

## Installed Toolchain

TinyTeX was installed locally under:

```text
<TinyTeX>
```

The binaries are available by prepending this path:

```bash
export PATH=<TinyTeX>/bin/universal-darwin:$PATH
```

The following packages were installed for the ICML template:

```bash
tlmgr install microtype mathtools
tlmgr install eso-pic forloop
tlmgr install caption
tlmgr install courier psnfss
```

## Conference Style

The ICML 2026 style package was downloaded from the official ICML style zip and copied into `paper/`:

```text
paper/icml2026.sty
paper/icml2026.bst
paper/algorithm.sty
paper/algorithmic.sty
paper/fancyhdr.sty
```

`paper/main.tex` uses:

```latex
\usepackage{icml2026}
\bibliographystyle{icml2026}
```

## Rebuild Command

From `memory_mvp/paper`:

```bash
PATH=<TinyTeX>/bin/universal-darwin:$PATH latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
PATH=<TinyTeX>/bin/universal-darwin:$PATH latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
```

Clean rebuild:

```bash
PATH=<TinyTeX>/bin/universal-darwin:$PATH latexmk -C main.tex
PATH=<TinyTeX>/bin/universal-darwin:$PATH latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## Rebuild Paper Figures

From `memory_mvp/`:

```bash
MPLCONFIGDIR=<repo>/memory_mvp/.mplconfig python scripts/plot_reader_calibrated_budget_curve.py --summary_csv results/overnight_20260522_reader_calibrated/summary.csv --output_png paper/figures/trace_budget_curve.png --output_pdf paper/figures/trace_budget_curve.pdf
MPLCONFIGDIR=<repo>/memory_mvp/.mplconfig python scripts/plot_ablation_waterfall.py
MPLCONFIGDIR=<repo>/memory_mvp/.mplconfig python scripts/build_showcase_panel.py
```

## Notes

Homebrew-based `tectonic` installation failed earlier because Homebrew hit an internal Ruby error while upgrading `ca-certificates`. BasicTeX cask installation also failed because the macOS installer required an interactive `sudo` password. TinyTeX avoided both issues and is now the working LaTeX toolchain for this project.
