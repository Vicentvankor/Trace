# Preference Recommendation Operator Clean Split

Date: 2026-05-22

Purpose:

> Test whether the preference slice failure is caused by selection or by readout/output schema.

We use a new stratified split:

```text
LongMemEval-S500
calibration = 50
heldout = 450
seed = 13
preference heldout n = 27
```

This is not yet a full new benchmark split because it still comes from LongMemEval-S500, but it avoids directly reusing the seed=42 heldout ordering used in the main table.

## Compared Operators

Old:

```text
preference_session_evidence_adaptive
composition = preference_profile_composition
prompt = preference_answer
```

New:

```text
preference_session_evidence_adaptive
composition = preference_profile_composition
prompt = preference_recommendation_answer
```

The new operator does not change retrieval/selection. It only changes readout:

> Answer the current recommendation question directly, grounded in remembered preferences, rather than only summarizing a preference profile.

## Results

| Reader | Old profile prompt | New recommendation prompt | Delta | Wins/Losses | 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-Flash | 0.1111 | 0.4074 | +0.2963 | 9/1 | [0.1102, 0.4815] |
| DeepSeek-Chat | 0.3704 | 0.4815 | +0.1111 | 5/2 | [-0.0741, 0.2963] |

## Interpretation

Qwen shows a clear positive signal: the recommendation prompt fixes many failures caused by profile-only answers.

DeepSeek improves in point estimate, but the confidence interval crosses zero because n=27 is small. This should be treated as promising but not final.

## Implication for Main Method

This supports adding a distinct `preference_recommendation_operator / 偏好推荐算子` to RC-TCMC.

However, it should not replace the frozen main result yet. To make it a main-claim component, we need one of:

1. a new held-out preference-heavy stress subset;
2. a calibration-only decision rule that selects this prompt before heldout evaluation;
3. external validation on LoCoMo or another preference-style memory benchmark.

## Artifacts

```text
data/processed/longmemeval_s500_calibration50_seed13.jsonl
data/processed/longmemeval_s500_heldout450_seed13.jsonl
results/preference_recommendation_clean_seed13/preference_subset.jsonl
results/preference_recommendation_clean_seed13/qwen_old/judged_preference_old_k4096_summary.csv
results/preference_recommendation_clean_seed13/qwen_new/judged_preference_recommendation_k4096_summary.csv
results/preference_recommendation_clean_seed13/deepseek_old/judged_preference_old_k4096_summary.csv
results/preference_recommendation_clean_seed13/deepseek_new/judged_preference_recommendation_k4096_summary.csv
results/preference_recommendation_clean_seed13/qwen_bootstrap_new_vs_old.csv
results/preference_recommendation_clean_seed13/deepseek_bootstrap_new_vs_old.csv
```
