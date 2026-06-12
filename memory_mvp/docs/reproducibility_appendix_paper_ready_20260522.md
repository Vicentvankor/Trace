# Reproducibility Appendix: Paper-Ready Checklist

Last updated: 2026-05-25

This document records the frozen artifacts needed to reproduce the current RC-TCMC paper draft from cached predictions and judged files. API keys are read from environment variables and must not be committed.

## 1. Environment

```text
Project root: memory_mvp/
Python: local conda environment
Answer readers: Qwen3.5-Flash, DeepSeek-Chat
Semantic judge: DeepSeek-v4-Flash
Main paper format: ICML 2026 LaTeX style
```

Required environment variables:

```text
DEEPSEEK_API_KEY
DASHSCOPE_API_KEY
```

## 2. Main Data Splits

| Split | Path | Role |
| --- | --- | --- |
| Calibration-50 | `data/processed/longmemeval_s500_calibration50_seed42.jsonl` | reader calibration |
| Heldout-450 | `data/processed/longmemeval_s500_heldout450_seed42.jsonl` | main reported S500 result |
| LongMemEval-S500 | `data/processed/longmemeval_s_500.jsonl` | full diagnostic/component tables |
| LongMemEval-M500 | `data/processed/longmemeval_m_500.jsonl` | larger-memory diagnostic |
| Mixed Stress | `data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl` | diagnostic stress suite |
| LoCoMo-QA500 | `data/processed/locomo_qa_500_with_dates.jsonl` | external conversational-memory support |

## 3. Current Paper Result Directories

```text
results/nonoracle_improvement_20260524/
results/compaction_baseline_20260524/
results/structured_evidence_baseline_20260525/
results/field_ablation_20260525/
results/longmemeval_m500_20260525/
```

Core files:

| Artifact | Path |
| --- | --- |
| Deployable no-label RC-TCMC | `results/nonoracle_improvement_20260524/heuristic_routed_bec_v3_merged/judged_heuristic_routed_bec_v3_merged_k4096.jsonl` |
| Query compaction baseline | `results/compaction_baseline_20260524/query_compaction_judge/judged_query_compaction_k8192.jsonl` |
| LLM evidence compiler baseline | `results/structured_evidence_baseline_20260525/judge/judged_structured_evidence_compiler_k8192.jsonl` |
| LLM reranker baseline | `results/llm_reranker_baseline_20260525/judge/judged_llm_reranker_k8192.jsonl` |
| Field ablation table | `results/field_ablation_20260525/field_ablation_table.csv` |
| M500 main table | `results/longmemeval_m500_20260525/m500_main_results_table.csv` |

## 4. Main Reported Results

Held-out LongMemEval-S500, DeepSeek-Chat reader, DeepSeek-v4-Flash semantic judge:

| Method | Budget | Overall |
| --- | ---: | ---: |
| relevance top-k | 4096 | 0.1933 |
| adaptive stale raw | 8192 | 0.3044 |
| LLM reranker | 8192 | 0.3756 |
| query compaction | 8192 | 0.2756 |
| LLM evidence compiler | 8192 | 0.3289 |
| historical no-label fixed branch | 4096 | 0.5200 |
| historical label-assisted fixed-branch upper bound | 4096 | 0.5267 |

Historical fixed-selection field ablation for the earlier fixed branch:

| Variant | Overall |
| --- | ---: |
| full compiled object | 0.5200 |
| support only | 0.4422 |
| no suppression field | 0.4800 |
| no missing-evidence field | 0.5089 |
| no time/order cues | 0.4667 |
| no reader calibration | 0.4800 |

LongMemEval-M500 larger-memory diagnostic:

| Method | Budget | Overall |
| --- | ---: | ---: |
| adaptive stale raw | 8192 | 0.1660 |
| LLM evidence compiler | 8192 | 0.1580 |
| no-label RC-TCMC | 4096 | 0.3980 |

## 5. Judge Reliability Audit

Audit files:

```text
results/evaluation_trust_20260524/
```

Paper-safe description:

```text
stratified 250-example model-assisted, author-verified audit;
judge-audit agreement = 245/250 for RC-TCMC and 245/250 for baseline;
used as a reliability sanity check, not as a replacement for large-scale human evaluation.
```

## 6. Rebuild Tables and Figures From Cached Files

```bash
python src/build_field_ablation_table.py --baseline full_compiled=results/nonoracle_improvement_20260524/heuristic_routed_bec_v3_merged/judged_heuristic_routed_bec_v3_merged_k4096.jsonl --entry support_only=results/field_ablation_20260525/judge/judged_field_support_only.jsonl --entry no_suppression=results/field_ablation_20260525/judge/judged_field_no_suppression.jsonl --entry no_missing=results/field_ablation_20260525/judge/judged_field_no_missing.jsonl --entry no_time_order=results/field_ablation_20260525/judge/judged_field_no_time_order.jsonl --entry no_reader_calibration=results/field_ablation_20260525/judge/judged_field_no_reader_calibration.jsonl --output_csv results/field_ablation_20260525/field_ablation_table.csv --output_md results/field_ablation_20260525/field_ablation_table.md
python src/build_main_results_table.py --entry raw8192=results/longmemeval_m500_20260525/judge/judged_adaptive_stale_filtered_relevance_k8192.jsonl --entry structured_llm_compiler8192=results/longmemeval_m500_20260525/judge/judged_structured_evidence_compiler_k8192.jsonl --entry rc_tcmc_no_label4096=results/longmemeval_m500_20260525/judge/judged_heuristic_routed_bec_v3_k4096.jsonl --output_csv results/longmemeval_m500_20260525/m500_main_results_table.csv --output_md results/longmemeval_m500_20260525/m500_main_results_table.md
```

Compile the paper:

```bash
cd paper
PATH=<TinyTeX>/bin/universal-darwin:$PATH latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## 7. Claims To Avoid

- Do not claim broad SOTA.
- Do not claim LoCoMo multi-hop is solved.
- Do not claim temporal elapsed-time reasoning is solved.
- Do not claim longer context always hurts.
- Do not claim the current heuristic router is the final routing mechanism.
- Do not claim the judge audit replaces full human evaluation.
