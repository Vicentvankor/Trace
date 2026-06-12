# Reviewer Response One-Pager

Purpose: compress the main reviewer-risk defenses into paper-safe language.

## Core Position

**Long context is not memory.** The paper is not claiming a universal trained memory model or broad SOTA. The claim is narrower and testable: under fixed token budgets, long-horizon assistant memory improves when retrieved memories are compiled into reader-usable, task-conditioned evidence objects instead of passed as deeper relevance-ranked context.

Method shorthand:

```text
q, M, B -> operation z -> evidence set S_B -> compiled object E_z -> calibrated reader/operator -> y
```

The key object is `E_z`, not a prompt template and not a weighted reranking score.

## 1. Not Just Prompt Engineering

RC-TCMC changes the full memory pipeline, not only the wording of the prompt:

- it routes queries to memory operations;
- it selects evidence under a token budget;
- it compiles selected memories into route-specific evidence objects;
- it enables specialist readout only after reader calibration.

Paper-safe response: prompt text is the surface form of the compiled evidence object. The method's claim is about evidence construction under budget, supported by component ablations and the finding that `RC-TCMC@2048` beats `relevance@8192`.

Use in paper: "The prompt is only a rendering of `E_z`; the method is the construction of `E_z`."

New controlled evidence: a same-selection rendering ablation fixes the exact `selected_memory_ids` from `routed_bec@4096` and changes only the rendering. Compiled evidence improves LongMemEval-S500 judge accuracy from `0.4620` to `0.5380`, while reducing average rendered memory tokens from `9225` to `1485`. This directly supports the claim that the gain is not only from retrieving different memories or changing prompt wording.

## 2. Not Ordinary RAG

Standard RAG retrieves text chunks and appends them to context. Assistant memory queries often require operations: update resolution, multi-session aggregation, temporal anchoring, preference readout, or abstention. Relevance top-k ignores which operation the query requires.

Paper-safe response: RC-TCMC is a task-conditioned layer above retrieval. It turns memories into evidence schemas before the reader sees them.

Use in paper: "A memory can be relevant but stale, relevant but redundant, or topically related but insufficient."

## 2a. Difference from PRISM / Concurrent Structured Memory Retrieval

PRISM is close enough that reviewers may ask about overlap. The clean distinction is by technical object:

- PRISM: intent-aware graph-structured retrieval and evidence compression for Pareto-efficient memory retrieval.
- RC-TCMC: reader-calibrated task-conditioned evidence compilation; the central object is `E_z`, the reader-facing intermediate representation.

Paper-safe response: PRISM supports the broad premise that long-horizon memory needs accuracy-cost optimization. RC-TCMC asks a complementary question: even when the selected memory sources are fixed, does the reader perform better when those memories are compiled into operation-specific evidence schemas?

Use in paper: the same-selection rendering ablation fixes `selected_memory_ids`; compiled evidence still improves accuracy from `0.4620` to `0.5380` and reduces rendered memory tokens from `9225` to `1485`.

## 2b. Not a Naive Weighted Reranker

Do not center the method around a long weighted sum with many lambdas. That makes the contribution look like a heuristic reranker.

Paper-safe response: the method is a constrained evidence construction framework. The selector is one implementation of the evidence-set construction step; the paper's central contribution is the operation-conditioned transformation from raw memories to `E_z`.

## 3. Why Calibration Is Necessary

Specialist schemas are not universally safe. On S500, uncalibrated specialist readout regresses from `0.5680` to `0.5320`, while reader-calibrated routing recovers to `0.6240`. This makes calibration a core mechanism rather than a cosmetic validation step.

Paper-safe response: the route policy is selected on a 50-example calibration split and frozen before evaluation on a disjoint 450-example held-out split.

Use in paper: "Specialist operators are enabled only when the target reader can use them."

## 4. Role of Mixed Stress

Mixed Stress is not presented as a replacement benchmark. It is a diagnostic suite derived from LongMemEval to isolate failure modes: stale conflicts, distractors, redundancy, temporal anchoring, multi-session aggregation, and missing evidence.

Paper-safe response: the main claim is LongMemEval-S500 held-out. Mixed Stress explains mechanisms and shows where raw relevance retrieval is structurally weakest.

## 5. Role of LoCoMo

LoCoMo is external supporting evidence, not the central claim. The method improves temporal LoCoMo questions, but does not solve multi-hop conversational inference.

Paper-safe response: this boundary is valuable because it separates memory evidence construction from general multi-hop reasoning.

## 6. Judge Reliability

The main metric uses an API semantic judge. A stratified 100-example model-assisted, human-verified audit finds 99/100 agreement for both RC-TCMC and baseline predictions.

Paper-safe response: this is a reliability sanity check, not a substitute for large-scale human evaluation. The paper should state this limitation explicitly.

## 6b. Why the Main Figure Uses a Running Case

The running case is not anecdotal evidence. It is a compact visualization of the failure mode: raw top-k can return old values, updates, temporary facts, preferences, and distractors together, leaving the reader to resolve the operation. RC-TCMC instead produces an update+temporal evidence object with support and suppressed alternatives.

Paper-safe response: quantitative claims come from S500 and bootstrap CIs; the figure's case explains the mechanism.

## 7. What Not To Overclaim

- Do not claim SOTA on LongMemEval or LoCoMo.
- Do not claim longer context always hurts.
- Do not claim versioned updates always help.
- Do not claim preference memory is solved.
- Do not claim the current heuristic router is the final routing model.

## Submission Framing

The safest high-level framing is:

> Long-horizon assistant memory should be evaluated and optimized as reader-calibrated, task-conditioned evidence compilation under budget.
