# Reviewer Attack Checklist

Purpose:

> Anticipate main-conference reviewer objections and write paper-safe responses.

## 1. Is this just a heuristic pipeline?

Likely objection:

> RC-TCMC looks like a collection of hand-built heuristics rather than a principled method.

Paper-safe response:

RC-TCMC is not presented as a trained universal memory model. It is a training-free inference-time framework that decomposes long-horizon assistant memory into a constrained evidence construction problem:

```text
route -> select -> compile -> calibrated readout
```

The contribution is the problem formulation and empirical finding that task-conditioned evidence objects outperform raw relevance retrieval under budget. The component ablation shows that gains come from identifiable modules rather than an opaque collection of tricks:

- relevance -> budgeted evidence coverage: +0.3460 on S500;
- evidence coverage -> compiler: +0.0300;
- deployable routing further improves to 0.6240.

What to improve:

- Emphasize objective formulation in Method.
- Keep ablation table prominent.
- Avoid claiming the heuristic router is final.

## 2. Is this just prompt engineering?

Likely objection:

> The method may only be a better prompt format.

Paper-safe response:

Prompt format is one part of the compiler, but not the full method. The system changes:

1. which memories are selected under budget;
2. how selected memories are transformed into evidence objects;
3. which readout/operator is used for the query type;
4. whether a specialist route is enabled for a specific reader.

The strongest evidence is budget efficiency:

```text
RC-TCMC@2048 > relevance@8192
```

for both Qwen3.5-Flash and DeepSeek-Chat. This indicates the gain is not simply longer prompts.

## 3. Why not compare to full context?

Likely objection:

> Full context should be the obvious baseline.

Paper-safe response:

The paper studies memory under realistic token budgets. Full context is often infeasible for deployed assistants and does not isolate selection quality. Early MVP experiments included full context, but the main experiments compare methods under the same token budget.

Optional note:

If page space allows, mention full context as an exploratory baseline but keep the main claim on fixed-budget comparisons.

## 4. Is LongMemEval enough?

Likely objection:

> The method might overfit LongMemEval.

Paper-safe response:

LongMemEval is the primary benchmark because it directly targets long-horizon assistant memory: knowledge updates, multi-session reasoning, temporal reasoning, user facts, preference, and abstention.

The paper also includes:

- mixed stress suite derived from LongMemEval for controlled failure modes;
- LoCoMo-QA500 as external conversational-memory support;
- cross-reader validation across Qwen3.5-Flash and DeepSeek-Chat.

Do not overclaim:

LoCoMo is supporting evidence, not the main claim.

## 5. Is the semantic judge reliable?

Likely objection:

> Results depend on DeepSeek-v4-Flash as judge.

Paper-safe response:

The paper includes a stratified 100-example human-verified audit covering TCMC-only correct, baseline-only correct, both-correct, and both-wrong cases.

Audit result:

- TCMC judge-audit agreement: 99/100;
- baseline judge-audit agreement: 99/100.

Use conservative wording:

> judge reliability sanity check, not full human evaluation.

## 6. Does the method generalize across readers?

Likely objection:

> The compiler may be tuned to one answer model.

Paper-safe response:

The formal S500 protocol evaluates two different reader families:

- Qwen3.5-Flash;
- DeepSeek-Chat.

Both improve substantially:

- Qwen: 0.2067 -> 0.5844;
- DeepSeek: 0.1978 -> 0.6333.

The versioned route regression shows that operators are not assumed to be model-invariant. RC-TCMC explicitly includes reader calibration.

## 7. Is reader calibration just using heldout labels?

Likely objection:

> Calibration may leak evaluation information.

Paper-safe response:

The formal protocol uses a stratified 50-example calibration split and a disjoint 450-example heldout split. Route policy is selected on calibration and then frozen before heldout evaluation.

What to make explicit:

- list split files;
- report heldout only as main result;
- avoid using post-hoc probes as main claims.

## 8. Why is preference weak?

Likely objection:

> The method does not solve preference memory.

Paper-safe response:

This is true and is stated as a limitation. The frozen main method improves knowledge-update, multi-session, and user-memory strongly, but preference requires a different readout objective: recommendation rather than preference-profile extraction.

Diagnostic result:

- Qwen preference clean split: 0.1111 -> 0.4074 with recommendation prompt;
- DeepSeek: 0.3704 -> 0.4815, CI crosses zero.

This is reported as diagnostic, not as a frozen main claim.

## 9. Why is LoCoMo not stronger?

Likely objection:

> LoCoMo overall gain is modest and multi-hop does not improve.

Paper-safe response:

LoCoMo is used as external support, not the main claim. The temporal slice improves substantially, but multi-hop relation inference remains a separate open problem. The paper explicitly distinguishes evidence construction from general multi-hop reasoning.

## 10. Is mixed stress a new benchmark?

Likely objection:

> The stress suite may be artificial or too small.

Paper-safe response:

The paper does not claim mixed stress replaces public benchmarks. It is a diagnostic suite derived from LongMemEval to isolate known failure modes:

- conflict update;
- distractor injection;
- redundancy overload;
- temporal anchoring;
- multi-session aggregation;
- missing evidence.

The stress suite is used to explain mechanisms, not to replace the main S500 heldout result.

## 11. What is the single-sentence paper thesis?

Recommended wording:

> Long context is not memory: under budget, long-horizon assistants need reader-calibrated task-conditioned evidence compilation, not just deeper relevance retrieval.

Chinese:

> 长上下文不等于记忆；在预算约束下，长期助手需要面向任务和读者模型的证据编译，而不是更深的相关性检索。

## Current Highest-Risk Reviewer Questions

1. Heuristic pipeline vs principled method.
2. Semantic judge reliability.
3. Benchmark overfitting to LongMemEval.
4. Preference and temporal limitations.
5. LoCoMo supporting evidence not strong enough for broad generalization.

## Current Best Defense

1. Keep the core claim narrow and strong.
2. Lead with fixed-budget S500 heldout and cross-reader results.
3. Use mixed stress to explain mechanisms.
4. Use LoCoMo only as external support.
5. Be explicit about limitations and post-hoc diagnostic components.
