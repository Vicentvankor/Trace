# Rebuttal-Style Checklist

Last updated: 2026-05-22

Purpose: prepare short, paper-safe responses to likely ICML/ICLR/NeurIPS reviewer objections. This is an internal rebuttal draft, not a paper section.

## Core Claim

**Thesis:** Long context is not memory. Under a fixed token budget, long-horizon assistants need reader-calibrated task-conditioned evidence compilation, rather than deeper relevance-ranked raw context.

**Method object:** `E_z`, the compiled evidence object. The prompt is only one rendering of this object.

```text
q, M, B -> operation z -> selected evidence S_B -> compiled evidence E_z -> calibrated reader/operator -> answer
```

## Reviewer Attacks and Responses

| Reviewer concern | Short rebuttal | Evidence in current draft | Remaining risk |
| --- | --- | --- | --- |
| This is just prompt engineering. | RC-TCMC changes selection, evidence structure, route policy, and calibrated readout; the prompt is only the surface form of `E_z`. | Figure 1, Algorithm 1, component ablation, `RC-TCMC@2048 > relevance@8192`. | Need keep Method centered on `E_z`, not prompt wording. |
| This is a heuristic pipeline. | The paper does not claim a trained universal memory model. It formalizes assistant memory as constrained evidence construction and validates each component. | Ablation: relevance 0.1920, BEC 0.5380, compiler 0.5680, RC-TCMC 0.6240. | Avoid overselling the current router as final. |
| Why not ordinary RAG? | RAG retrieves chunks; assistant memory needs operation-specific evidence: update, temporal order, aggregation path, preference state, or missing slot. | Related Work RAG paragraph; Figure 1 running case; failure cases. | Need maintain clear distinction between relevance and evidence compilation. |
| Are results judge artifacts? | We include a stratified 100-example model-assisted, human-verified audit with 99/100 agreement for both systems. | Appendix judge audit table. | Still not a full human evaluation; state this explicitly. |
| Did calibration leak held-out data? | Route policy is selected on 50 calibration examples and frozen before the disjoint 450 held-out evaluation. | Main Result caption, Method calibration protocol, Appendix artifacts. | Keep all main claims on held-out only. |
| Does this generalize across readers? | The formal protocol tests Qwen3.5-Flash and DeepSeek-Chat; both improve under the same budget. Calibration explicitly allows reader-specific route safety. | Main table and bootstrap CI table. | Two readers is good for MVP paper, not exhaustive model universality. |
| Is Mixed Stress cherry-picked? | Mixed Stress is diagnostic, not the main benchmark. The main claim is LongMemEval-S500 held-out. | Experiments paragraph and Appendix Mixed Stress Protocol. | Do not call it a new benchmark unless protocol is expanded. |
| Why is LoCoMo not a main result? | LoCoMo supports external validity for temporal memory but exposes a boundary: multi-hop conversational inference is not solved by evidence construction alone. | LoCoMo table and Limitations. | Keep LoCoMo as supporting evidence. |
| Preference performance is weak. | Correct. Frozen RC-TCMC mainly improves update, multi-session, and user-memory. Preference likely needs recommendation-oriented readout; current result is diagnostic. | Diagnostic preference paragraph and Limitations. | Do not include preference diagnostic as a main claim. |
| Why does more memory sometimes hurt? | More raw memory increases unresolved conflict, redundancy, and operation mismatch. RC-TCMC improves by changing the evidence object, not by adding context. | Budget curve and qualitative cases. | Avoid claiming longer context always hurts. |

## Rebuttal Snippets

**Prompt engineering:**
“We agree that prompt realization matters, but RC-TCMC is not defined by a prompt template. The method constructs a route-specific evidence object `E_z` by selecting memories under budget, compiling them into operation-specific slots, and enabling specialist readout only after reader calibration.”

**Heuristic concern:**
“The current implementation is intentionally training-free, but the contribution is not a particular weighted scoring rule. We formulate long-horizon assistant memory as constrained evidence construction and show via ablation that selection, compilation, and calibration each account for distinct behavior.”

**Judge concern:**
“The main metric uses a semantic judge, so we include a stratified 100-example human-verified audit. The audit finds 99/100 agreement for both RC-TCMC and baseline labels. We present this as a reliability sanity check rather than a replacement for large-scale human evaluation.”

**Generalization concern:**
“We intentionally keep the primary claim narrow: held-out LongMemEval-S500 under fixed token budgets across two reader families. LoCoMo and Mixed Stress are used to analyze external behavior and mechanisms, not to claim broad SOTA.”

## Do Not Claim

- Do not claim broad SOTA.
- Do not claim long context always hurts.
- Do not claim the router is final.
- Do not claim preference or multi-hop conversational reasoning is solved.
- Do not claim the judge audit replaces full human evaluation.
- Do not present Mixed Stress as a standalone public benchmark yet.

## Final Paper-Safe Sentence

“RC-TCMC suggests that the bottleneck in long-horizon assistant memory is not only retrieving relevant text, but compiling the right task-conditioned evidence object for the target reader under budget.”
