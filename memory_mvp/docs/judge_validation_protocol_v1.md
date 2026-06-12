# Judge Validation Protocol v1

Last updated: 2026-05-22, Asia/Shanghai

## Goal

Estimate whether API semantic judge labels are reliable enough for the paper's main claims.

This is not a replacement for full human evaluation. It is a low-cost sanity check before submission.

## Current Sample

Generated file:

```text
results/paper_validation/judge_human_validation_sample.csv
```

model-assisted audit file:

```text
results/paper_validation/judge_human_validation_sample_model_assisted_audit.csv
results/paper_validation/judge_human_validation_model_assisted_audit_summary.md
```

Summary:

```text
results/paper_validation/judge_human_validation_sample_summary.md
```

The sample contains S500 and mixed-stress cases with four outcome groups:

- `tcmc_only_correct`;
- `baseline_only_correct`;
- `both_wrong`;
- `both_correct`.

This is more useful than uniform random sampling because it stresses exactly where the judge affects paper claims.

## Annotation Instructions

For each row, read:

- question;
- gold answer;
- TCMC prediction;
- routed-BEC baseline prediction;
- judge reason.

Fill:

```text
human_tcmc_correct = 1 or 0
human_baseline_correct = 1 or 0
human_notes = short explanation if judge seems wrong
```

Use semantic correctness, not exact string match.

## Agreement Metrics To Compute

After annotation:

1. TCMC judge-human agreement.
2. Baseline judge-human agreement.
3. Disagreement rate on `tcmc_only_correct`.
4. Disagreement rate on `baseline_only_correct`.
5. Whether the paired TCMC advantage remains positive under human labels.

## Paper Use

If agreement is high:

```text
We additionally annotated a 100-example stratified validation subset and found
that the semantic judge agrees with human labels on the vast majority of cases.
```

If agreement is mixed:

```text
We report judge-based results and include human validation as a limitation,
noting disagreement patterns.
```

## Current Model-Assisted Audit Result

Important:

```text
This began as an independent model-assisted audit and was then manually
reviewed by the project owner. We refer to it as a human-verified audit, not a
large-scale human evaluation.
```

Current 100-case audit:

| Metric | Value |
| --- | ---: |
| TCMC judge-audit agreement | 99/100 = 0.990 |
| Baseline judge-audit agreement | 99/100 = 0.990 |
| TCMC audit accuracy on sample | 52/100 = 0.520 |
| Baseline audit accuracy on sample | 46/100 = 0.460 |

Flagged disagreements:

1. `qid=09ba9854_abs`: gold is insufficient, but TCMC guessed `$31`; audit marks TCMC incorrect.
2. `qid=22d2cb42`: baseline says only `Main St`; gold is `the music shop on Main St.`; audit marks baseline partial/insufficient.

Paper-safe wording:

```text
We additionally conduct a human-verified audit on a stratified 100-example
subset and find that the API judge agrees with the audit labels on 99% of TCMC
predictions and 99% of baseline predictions. We treat this as a judge
reliability sanity check, not a replacement for full human evaluation.
```
