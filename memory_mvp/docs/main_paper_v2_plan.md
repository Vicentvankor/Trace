# Main Paper v2 Plan

Last updated: 2026-05-22, Asia/Shanghai

## Goal

Move from a complete technical draft to a reviewer-facing main-conference manuscript.

Current status:

```text
paper_draft_v1 = complete technical skeleton
paper/main.tex = LaTeX skeleton
```

v2 target:

```text
clearer claim, tighter method, cleaner experiments, less engineering sprawl
```

## v2 Main Claim

Use this as the paper's central statement:

```text
Long-horizon assistant memory should be optimized as task-conditioned evidence
compilation under budget, not as generic relevance retrieval or raw long-context
prompting.
```

## What Goes in the Main Paper

### Main text

1. Problem framing:
   - long context is not usable memory;
   - relevance retrieval loses task structure;
   - full context can increase reader burden.
2. TCMC method:
   - router;
   - budgeted selector;
   - evidence compiler;
   - readout/operator.
3. Main results:
   - LongMemEval-S500;
   - LongMemEval Mixed-Stress;
   - LoCoMo-QA500 category breakdown.
4. Core ablation:
   - relevance -> BEC;
   - BEC -> compiler;
   - compiler -> router;
   - LoCoMo graph gate.
5. Boundary analysis:
   - LoCoMo temporal improves;
   - LoCoMo multi-hop does not improve.

### Appendix

1. Full budget curve tables.
2. Full component ablation tables.
3. Cross-model S300 details.
4. Judge validation protocol.
5. Stress suite metadata manifest.
6. Qualitative examples.
7. Reproducibility details.

## v2 Required Edits

### Introduction

Already improved. Next edit:

- shorten by 15-25%;
- make novelty sharper;
- cite LongMemEval / LoCoMo / Lost-in-the-Middle directly.

### Method

Current method is readable but needs more formal structure:

1. Define `task-conditioned utility`.
2. State that TCMC approximates utility using schema-specific evidence functions.
3. Add Algorithm 1.
4. Separate generic framework from implemented schemas.
5. Explain conservative routing as risk control.

### Experiments

Needed cleanup:

1. Merge main table and budget curve into concise main results.
2. Move long per-category tables to appendix.
3. Add bootstrap CI sentence under each main result.
4. Explicitly state which methods are deployable and which are oracle-like.

### Related Work

Needed cleanup:

1. Replace placeholder BibTeX entries.
2. Add precise citations.
3. Avoid claiming too much about concurrent ICLR 2025 work unless final venue is verified.

### Limitations

Keep limitations direct:

- heuristic router;
- API judge;
- diagnostic stress suite;
- limited cross-model validation;
- LoCoMo multi-hop unsolved.

This helps credibility rather than weakening the paper.

## v2 Experiments Still Worth Doing

Priority 1:

- human/judge validation on the exported 100-case sample.

Priority 2:

- one additional answer model, ideally local 7B or another API model.

Priority 3:

- per-stress-family breakdown after metadata is finalized.

Do not prioritize:

- more prompt-only LoCoMo multi-hop variants;
- new heuristic rerankers without a clear ablation role;
- full benchmark reruns unless a table changes.

## v2 Acceptance Risk

Current strongest points:

- clear empirical gains on LongMemEval-S500 and mixed stress;
- strong ablation evidence;
- clear LoCoMo temporal generalization;
- honest multi-hop boundary.

Current weakest points:

- method may look like an engineered router unless formalized well;
- stress suite may look tuned unless metadata and construction are transparent;
- judge reliance needs validation;
- BibTeX/citations need cleanup.

## Immediate Next Action

The next concrete step should be:

```text
Convert paper/main.tex from skeleton into v2 manuscript:
1. add Algorithm 1;
2. insert Figure 1;
3. replace placeholder citations;
4. move appendix details into appendix sections;
5. tighten main text to a 9-page conference style.
```
