# Cross-Model Smoke - 2026-05-21

目的：检查当前 TCMC 编译器趋势是否只依赖 `deepseek-v4-flash` answer model。

设置：

```text
Dataset: LongMemEval mixed-stress smoke100
Composition budget: 4096 tokens
Answer model: deepseek-chat
Judge model: deepseek-v4-flash
Judge mode: API judge
Slice: 50 knowledge-update + 50 multi-session
```

结果：

| Method | n | Judge Accuracy | Knowledge-Update | Multi-Session |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk@4096 | 100 | 0.3300 | 0.5800 | 0.0800 |
| routed_bec@4096 | 100 | 0.3200 | 0.5800 | 0.0600 |
| TCMC_compiler_v2@4096 | 100 | 0.4500 | 0.6200 | 0.2800 |

Interpretation:

```text
On this small cross-model smoke slice, TCMC still improves over relevance_topk
and routed_bec after switching the answer model from deepseek-v4-flash to
deepseek-chat. The gain is mainly from multi-session, where task-conditioned
operators/readout help more than plain evidence coverage.
```

Caveat:

```text
This is not a full cross-model claim. It is a 100-sample smoke test.
For a paper-level claim, rerun at least S500 or a 300-sample stratified subset
with another answer model and paired bootstrap CI.
```

Artifacts:

```text
data/processed/longmemeval_mixed_stress_smoke100.jsonl
results/cross_model_smoke_deepseek_chat/baselines/predictions_relevance_topk_k4096.jsonl
results/cross_model_smoke_deepseek_chat/baselines/predictions_routed_bec_k4096.jsonl
results/cross_model_smoke_deepseek_chat/tcmc_compiler/predictions_task_conditioned_memory_compiler_versioned_update_k4096.jsonl
results/cross_model_smoke_deepseek_chat/judge/judged_relevance_topk_k4096_summary.csv
results/cross_model_smoke_deepseek_chat/judge/judged_routed_bec_k4096_summary.csv
results/cross_model_smoke_deepseek_chat/judge/judged_tcmc_compiler_v2_k4096_summary.csv
```
