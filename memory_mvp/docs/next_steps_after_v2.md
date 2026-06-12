# Next Steps After Paper v2

Last updated: 2026-05-22, Asia/Shanghai

## Current Position

The project is now around the `paper v2 preparation` stage.

Completed:

- paper draft v1;
- LaTeX skeleton;
- Related Work v1;
- Figure 1;
- reproducibility appendix;
- human-verified judge audit;
- mixed-stress metadata manifest;
- cross-model S300 protocol.

## Next Priority Order

### 1. Compile and polish LaTeX

Tasks:

- convert SVG Figure 1 to PDF if needed;
- ensure LaTeX compiles;
- compress tables for 9-page format;
- move long tables to appendix.

### 2. Add Algorithm 1 polish

Current Algorithm 1 is inserted but still generic.

Improve:

- define route-specific score function;
- explicitly mention conservative routing;
- separate framework from implementation details.

### 3. Final citation cleanup

Tasks:

- replace all arXiv placeholders with official BibTeX;
- verify author lists;
- verify venue names;
- remove weak or unnecessary citations.

### 4. Human audit finalization

Tasks:

- preserve current 100-example human-verified audit;
- optionally have a second person review flagged disagreement cases;
- write one sentence in the main paper and details in appendix.

### 5. Cross-model 7B validation

Tasks:

- run local 7B on S300 if feasible;
- otherwise run one more API answer model;
- keep judge fixed for comparability;
- report paired bootstrap CI.

### 6. Stress protocol hardening

Tasks:

- release deterministic construction script;
- add per-stress-family table;
- explicitly state gold-source ids are hidden from methods;
- include metadata manifest in appendix.

## What Not To Do Next

Do not prioritize:

- new heuristic selectors;
- more LoCoMo multi-hop prompt variants;
- full reruns unless they change a table;
- expanding experiments before LaTeX v2 is readable.

## Best Immediate Next Action

```text
Make paper/main.tex compile cleanly and produce a readable PDF draft.
```

This is now more valuable than running another experiment.
