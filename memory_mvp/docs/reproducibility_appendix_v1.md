# Reproducibility Appendix v1

Last updated: 2026-05-22, Asia/Shanghai

This appendix records the current reproducibility state for the TCMC paper draft.

## Environment

Primary environment:

```text
Python: local conda environment
Project root: memory_mvp/
Answer model: deepseek-v4-flash unless otherwise specified
Judge model: deepseek-v4-flash
```

API key is read from environment variables and should not be committed:

```text
DEEPSEEK_API_KEY
DEEPSEEK_MODEL
```

Current README default:

```text
DEEPSEEK_MODEL=deepseek-v4-flash
```

## Data Files

Main processed datasets:

| Dataset | Path | Role |
| --- | --- | --- |
| LongMemEval-S500 | `data/processed/longmemeval_s_500.jsonl` | main controlled assistant-memory benchmark |
| LongMemEval-S500 chunked | `data/processed/longmemeval_s_500_chunked_256.jsonl` | chunked-memory variant |
| Mixed stress | `data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl` | diagnostic stress suite |
| LoCoMo-QA500 | `data/processed/locomo_qa_500_with_dates.jsonl` | external conversational-memory generalization |
| Cross-model S300 | `data/processed/longmemeval_s_300_stratified.jsonl` | stratified cross-model subset |

Auxiliary slices:

```text
data/processed/longmemeval_s500_knowledge_update.jsonl
data/processed/longmemeval_s500_multi_session.jsonl
data/processed/longmemeval_s500_temporal.jsonl
data/processed/longmemeval_s500_preference.jsonl
data/processed/longmemeval_s500_single_session_user.jsonl
```

## Frozen Results

Frozen result directory:

```text
results/paper_freeze_20260521/
```

Primary artifacts:

| Artifact | Path |
| --- | --- |
| Final main table | `results/paper_freeze_20260521/final_main_table.md` |
| Final main table CSV | `results/paper_freeze_20260521/final_main_table.csv` |
| Component ablation | `results/paper_freeze_20260521/component_ablation_table.md` |
| Pairwise ablation | `results/paper_freeze_20260521/component_ablation_pairwise.md` |
| Bootstrap summary | `results/paper_freeze_20260521/bootstrap_ci_summary.md` |
| Component CI summary | `results/paper_freeze_20260521/component_ablation_ci_summary.md` |
| Budget curve CSV | `results/paper_freeze_20260521/tcmc_v4_budget_curve.csv` |
| Budget curve figure | `results/paper_freeze_20260521/tcmc_v4_budget_curve.png` |
| Method manifest | `results/paper_freeze_20260521/method_freeze_manifest.json` |

## Frozen Method Paths

From `method_freeze_manifest.json`:

```text
TCMC_nonoracle S500:
results/nonoracle_adaptive_router_s500/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl

TCMC_nonoracle mixed stress:
results/nonoracle_adaptive_router_mixed_stress/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl

TCMC LoCoMo graph gate v2:
results/entity_event_graph_reader_temporal_gate_v2/cached_judged_tcmc_plus_temporal_graph_gate_v2_b512.jsonl

Oracle-like S500:
results/adaptive_task_router_s500/k4096/cached_judged_adaptive_task_router_k4096.jsonl

Oracle-like mixed stress:
results/current_best_budget_curve_mixed_stress/current_best/k4096/cached_judged_current_best_k4096.jsonl
```

## Main Paper Numbers

Use these frozen numbers in the paper:

| Setting | relevance_topk | routed_bec | TCMC | Oracle-like |
| --- | ---: | ---: | ---: | ---: |
| LongMemEval-S500 @4096 | 0.1920 | 0.5380 | 0.6240 | 0.6300 |
| Mixed stress @4096 | 0.1218 | 0.4744 | 0.6603 | 0.6603 |

LoCoMo-QA500:

| Method | Overall | Temporal | Multi-hop |
| --- | ---: | ---: | ---: |
| routed_bec | 0.4300 | 0.2967 | 0.4091 |
| graph_gate_v2 | 0.5040 | 0.6923 | 0.4091 |

## Evaluation Protocol

Primary metric:

```text
semantic judge accuracy
```

Secondary metrics:

- per-type accuracy;
- average rendered memory tokens;
- average estimated input tokens;
- paired wins/losses;
- paired bootstrap confidence intervals;
- oracle/non-oracle gap;
- failure taxonomy.

Judge:

```text
deepseek-v4-flash
```

Important caveat:

```text
Current results rely on API-based semantic judging. A final submission should
include judge consistency checks or a small human validation subset.
```

## Human-Verified Judge Audit

We performed a human-verified audit on a stratified 100-example subset.

Files:

```text
results/paper_validation/judge_human_validation_sample.csv
results/paper_validation/judge_human_validation_sample_model_assisted_audit.csv
results/paper_validation/judge_human_validation_model_assisted_audit_summary.md
```

Sampling groups:

- TCMC-only correct;
- baseline-only correct;
- both wrong;
- both correct.

Result:

| Metric | Value |
| --- | ---: |
| TCMC judge-audit agreement | 99/100 = 0.990 |
| Baseline judge-audit agreement | 99/100 = 0.990 |
| TCMC audit accuracy on sample | 52/100 = 0.520 |
| Baseline audit accuracy on sample | 46/100 = 0.460 |

Interpretation:

```text
The audit is not a replacement for full human evaluation, but it suggests that
judge noise is unlikely to explain the observed TCMC gains.
```

## Budget Settings

Main budget:

```text
4096 tokens
```

Budget curve:

```text
1024 / 2048 / 4096 / 8192
```

Token accounting uses estimated prompt/input tokens from the local pipeline. Exact API billing tokens may differ.

## Key Scripts

Preparation:

```text
python src/prepare_longmemeval.py
python src/prepare_locomo.py
```

Baselines and answer generation:

```text
python src/run_baselines.py
python src/run_routed_compiler.py
python src/run_compiler_budget_curve.py
python src/run_entity_event_graph_reader.py
```

Judging:

```text
python src/judge_predictions.py
python src/judge_batch.py
```

Analysis:

```text
python src/bootstrap_ci.py
python src/compare_judged_predictions.py
python src/diagnose_both_wrong_bottlenecks.py
```

Paper tables and figures:

```text
python scripts/build_paper_freeze_tables.py
python scripts/build_component_ablation_table.py
python scripts/build_tcmc_v4_budget_curve.py
python scripts/build_bootstrap_summary.py
```

## Reproducibility Risks

1. API models may change over time.
2. Semantic judge outputs can vary across model versions.
3. Some current scripts are research scripts rather than packaged command-line workflows.
4. The mixed stress suite is diagnostic and should be released with deterministic construction scripts before paper submission.
5. LoCoMo multi-hop remains a limitation and should not be reported as solved.

## Release Checklist

Before public release:

- freeze raw benchmark download instructions;
- freeze processed JSONL generation commands;
- add deterministic seeds for stress construction;
- publish exact model names and API dates;
- add a small human validation set for judge sanity;
- add a single command to rebuild paper tables from cached judged files;
- document that oracle-like routes are upper bounds, not deployable methods.
