# Reviewer Attack Response: Paper-Ready Version

Purpose: prepare concise, paper-safe answers to likely ICML / ICLR / NeurIPS reviewer objections. The intended use is introduction/method wording, rebuttal drafting, and supplement organization.

## Core Thesis

Long-horizon assistant memory is not only a retrieval problem. Under a token budget, the system must construct a reader-facing intermediate representation:

```text
E_z = (operation, slots, support, suppressed alternatives, missing evidence)
```

RC-TCMC studies how to construct this compiled evidence object for frozen readers. The method is not defined by a prompt template, a fixed weighted scorer, or a specific operator; those are replaceable realizations of the evidence-object interface.

## Attack 1: "This is just prompt engineering."

**Response.** Prompt text is only the rendering of `E_z`. The technical object is the compiled evidence representation: support memories, suppressed stale/distractor alternatives, task slots, event/aggregation structure, and missing-evidence fields.

**Evidence.**
- Same-selection rendering control fixes selected memory IDs and changes only the representation.
- Accuracy improves from `0.4620` to `0.5380`.
- Rendered memory tokens drop from `9225` to `1485`.

**Paper-safe sentence.**
> The prompt is a surface realization of the compiled evidence object; the controlled same-selection ablation shows that changing the representation alone improves accuracy and reduces context cost.

## Attack 2: "This is ordinary RAG or a reranker."

**Response.** RAG returns retrieved evidence sets. RC-TCMC adds a memory-operation layer and compiles selected sources into a task-conditioned evidence object before reading.

Assistant memory requires operations that relevance alone does not model:
- update resolution;
- multi-session aggregation;
- temporal ordering;
- preference readout;
- abstention / missing evidence.

**Evidence.**
- `RC-TCMC@2048` exceeds `relevance@8192` for both readers.
- Same-selection control separates representation from retrieval.

**Paper-safe sentence.**
> A memory can be relevant but stale, relevant but redundant, or topically related but insufficient; RC-TCMC transforms selected sources into operation-specific evidence rather than passing a relevance-ranked list to the reader.

## Attack 3: "This overlaps with PRISM."

**Response.** PRISM and RC-TCMC are complementary but target different technical objects.

| Axis | PRISM | RC-TCMC |
| --- | --- | --- |
| Layer | Retrieval-side structured memory | Reader-side evidence representation |
| Object | Graph search path / compact evidence bundle | Compiled evidence object `E_z` |
| Question | Which structured memories should be retrieved/compressed? | How should selected sources be represented for a frozen reader? |
| Key defense | Pareto-efficient structured retrieval | Same-selection rendering control |

**Paper-safe sentence.**
> PRISM reinforces the accuracy-cost frontier for long-horizon memory, while RC-TCMC studies a complementary reader-side layer: even with the same selected memory IDs, compiled evidence is more accurate and cheaper than raw rendering.

## Attack 4: "This is a heuristic pipeline."

**Response.** The paper does not claim a trained universal memory model. The contribution is a problem formulation and a training-free instantiation of an evidence-object interface. The implementation is intentionally simple to isolate whether representation under budget matters.

**Evidence.**
- Formal object `E_z=(z,S_z,A_z,R_z,N_z)`.
- Component ablation separates coverage, schema compilation, and calibration.
- Calibration regression shows that blindly adding specialists hurts.

**Paper-safe sentence.**
> The current router and selector are replaceable implementations; the claim is that long-horizon memory should be optimized as reader-calibrated evidence-object construction under budget.

## Attack 5: "The semantic judge may be unreliable."

**Response.** The main metric uses an API semantic judge, but the paper includes a stratified 100-example model-assisted, human-verified audit.

**Evidence.**
- RC-TCMC judge-audit agreement: `99/100`.
- Baseline judge-audit agreement: `99/100`.

**Paper-safe sentence.**
> We treat the audit as a reliability sanity check, not as a substitute for large-scale human evaluation.

## Attack 6: "LongMemEval is not enough / benchmark-specific."

**Response.** The main claim is intentionally narrow: held-out LongMemEval-S500 under fixed token budgets across two readers. Mixed Stress and LoCoMo are not main benchmarks; they analyze mechanisms and external behavior.

**Evidence.**
- LongMemEval-S500 calibration-to-heldout protocol.
- Two reader families: Qwen3.5-Flash and DeepSeek-Chat.
- Mixed Stress amplifies stale/distractor/redundancy failures.
- LoCoMo temporal slice improves, while multi-hop remains unsolved.

**Paper-safe sentence.**
> We use LongMemEval-S500 as the controlled assistant-memory protocol, Mixed Stress as mechanism analysis, and LoCoMo as external support rather than a broad SOTA claim.

## Attack 7: "Reader calibration leaks labels."

**Response.** The route policy is selected on a 50-example stratified calibration split and frozen before evaluation on a disjoint 450-example held-out split.

**Evidence.**
- Calibration and held-out split files are fixed.
- Main table reports held-out only.
- Uncalibrated versioned route hurts DeepSeek-Chat; calibration prevents this regression.

**Paper-safe sentence.**
> Calibration is not post-hoc test selection; it is a reader-specific validation step performed before held-out evaluation.

## Attack 8: "Why are preference and LoCoMo multi-hop weak?"

**Response.** These failures are real and should be framed as method boundaries. RC-TCMC improves evidence construction; it does not solve all downstream reasoning or recommendation objectives.

**Evidence.**
- Qwen preference remains weak in the frozen main method.
- LoCoMo temporal improves, but multi-hop remains flat.

**Paper-safe sentence.**
> These failures separate memory evidence construction from stronger inferential or recommendation-oriented readout, which we leave for future work.

## Highest-Value Defensive Evidence

1. Same-selection rendering control.
2. `RC-TCMC@2048 > relevance@8192`.
3. Cross-reader S500 held-out gains.
4. Reader calibration regression.
5. Judge audit.
6. PRISM positioning as complementary reader-side representation.

## One-Sentence Rebuttal

> RC-TCMC is not a prompt or reranker; it formulates long-horizon assistant memory as reader-calibrated construction of a task-conditioned evidence object under budget, and the same-selection ablation shows that this representation matters even when retrieved memory IDs are fixed.
