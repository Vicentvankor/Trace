# Results Section Draft

本节是论文 Results 的中文草稿，可后续翻译成英文。

## 1. Main Results

我们首先比较通用 relevance top-k、budgeted evidence coverage baseline、TCMC_nonoracle_v4 和 oracle-like upper bound。所有方法在相同 token budget 下评估，主指标为 semantic judge accuracy。

在 LongMemEval-S500 上，TCMC_nonoracle_v4 在 4096 token budget 下达到 `0.6240`，显著高于 routed_bec 的 `0.5380` 和 relevance_topk 的 `0.1920`，并接近 TCMC_oracle_adaptive 的 `0.6300`。

在 LongMemEval Mixed-Stress 上，TCMC_nonoracle_v4 达到 `0.6603`，相比 routed_bec 的 `0.4744` 提升 `+0.1859`，相比 relevance_topk 的 `0.1218` 提升更大。同时，TCMC_nonoracle_v4 与 current_best_oracle_like 完全持平，说明在该 stress setting 下，deployable heuristic router 已经匹配 oracle-like policy。

核心表：

```text
LongMemEval-S500 @4096
relevance_topk       = 0.1920
routed_bec           = 0.5380
TCMC_nonoracle_v4    = 0.6240
TCMC_oracle_adaptive = 0.6300

LongMemEval-Mixed-Stress @4096
relevance_topk            = 0.1218
routed_bec                = 0.4744
TCMC_nonoracle_v4         = 0.6603
current_best_oracle_like  = 0.6603
```

这支持第一个结论：

```text
Generic relevance retrieval is not sufficient for long-horizon memory under budget.
```

也支持第二个结论：

```text
Task-conditioned evidence compilation gives additional gains beyond budgeted coverage.
```

## 2. Accuracy vs Budget

预算曲线显示，TCMC_nonoracle_v4 在不同 token budget 下均明显优于 relevance_topk 和 routed_bec。

Mixed-Stress：

```text
Budget 1024:
relevance_topk    = 0.0897
routed_bec        = 0.2308
TCMC_nonoracle_v4 = 0.4103

Budget 2048:
relevance_topk    = 0.0962
routed_bec        = 0.4038
TCMC_nonoracle_v4 = 0.5321

Budget 4096:
relevance_topk    = 0.1218
routed_bec        = 0.4744
TCMC_nonoracle_v4 = 0.6603

Budget 8192:
relevance_topk    = 0.2564
routed_bec        = 0.4872
TCMC_nonoracle_v4 = 0.6603
```

S500：

```text
Budget 1024:
relevance_topk    = 0.1160
routed_bec        = 0.2420
TCMC_nonoracle_v4 = 0.3380

Budget 2048:
relevance_topk    = 0.1520
routed_bec        = 0.4320
TCMC_nonoracle_v4 = 0.5240

Budget 4096:
relevance_topk    = 0.1920
routed_bec        = 0.5380
TCMC_nonoracle_v4 = 0.6240

Budget 8192:
relevance_topk    = 0.3060
routed_bec        = 0.5340
TCMC_nonoracle_v4 = 0.6140
```

观察：

- TCMC 在 low-budget setting 下已经有明显优势；
- Mixed-Stress 上 TCMC 在 4096 后平台化，说明更多 token 不一定继续带来收益；
- relevance_topk 即使到 8192 仍明显落后，说明简单扩大 retrieval depth 不能解决 stress memory。

图路径：

```text
results/paper_freeze_20260521/tcmc_v4_budget_curve.png
```

## 3. Bootstrap Confidence Intervals

我们使用 paired bootstrap 估计 TCMC_nonoracle_v4 相比 routed_bec 的提升置信区间。

结果：

```text
LongMemEval-S500:
TCMC_nonoracle_v4 = 0.6240 [0.5820, 0.6660]
routed_bec        = 0.5380 [0.4940, 0.5820]
diff              = +0.0860 [+0.0560, +0.1180]

LongMemEval-Mixed-Stress:
TCMC_nonoracle_v4 = 0.6603 [0.5897, 0.7308]
routed_bec        = 0.4744 [0.3974, 0.5513]
diff              = +0.1859 [+0.1026, +0.2692]

LoCoMo temporal:
TCMC_nonoracle_temporal = 0.3846 [0.2857, 0.4835]
routed_bec              = 0.2967 [0.2088, 0.3956]
diff                    = +0.0879 [-0.0330, +0.1981]
```

解释：

- LongMemEval-S500 和 Mixed-Stress 上，TCMC 的提升 CI 均为正；
- LoCoMo temporal 的点估计为正，但 CI 跨 0，因此只能作为外部泛化趋势，不应作为强显著性主 claim。

## 4. Oracle Gap Analysis

我们比较 deployable TCMC_nonoracle_v4 和 oracle-like policy。

S500：

```text
TCMC_nonoracle_v4 = 0.6240
TCMC_oracle       = 0.6300
gap               = 0.0060
oracle-only correct = 3/500
```

Mixed-Stress：

```text
TCMC_nonoracle_v4      = 0.6603
current_best_oracle_like = 0.6603
gap = 0.0000
oracle-only correct = 0/156
```

这说明当前 deployable router 已经接近 oracle routing upper bound。上一版 router 的主要错误来自 multi-session aggregation 被误路由到 knowledge-update/versioned_update。heuristic_v4 通过提高高置信 aggregation patterns 的优先级，基本消除了 Mixed-Stress 上的 route gap。

## 5. LoCoMo Generalization

在 LoCoMo-QA500 上，TCMC 当前主要改善 temporal slice：

```text
LoCoMo-QA500 overall:
routed_bec                  = 0.4300
TCMC_nonoracle_temporal     = 0.4480
temporal_duration_oracle    = 0.4520
TCMC_temporal_graph_gate_v2 = 0.5040

LoCoMo temporal:
routed_bec                  = 0.2967
TCMC_nonoracle_temporal     = 0.3846
temporal_duration_oracle    = 0.4066
TCMC_temporal_graph_gate_v2 = 0.6923
```

但 LoCoMo multi-hop 没有提升：

```text
routed_bec multi-hop              = 0.4091
entity_event_chain oracle_sources = 0.4091
hop_graph oracle_sources          = 0.4091
inference_chain oracle_sources    = 0.4091
```

结论：

```text
TCMC generalizes to relative-time / duration memory reasoning, but conversational multi-hop inference requires a stronger inferential readout module and should not be claimed as solved.
```

Updated graph-gate result:

```text
TCMC_temporal_graph_gate_v2 - TCMC_nonoracle_temporal:
overall diff = +0.0560, 95% CI [+0.0340, +0.0800]
temporal diff = +0.3077, 95% CI [+0.1978, +0.4176]
```

## 6. Takeaways

可以在论文中压成三条：

1. **Selection quality matters under budget**：TCMC 在 1024-4096 token budget 下显著优于 relevance_topk 和 routed_bec。
2. **Task-conditioned compilation matters beyond coverage**：Mixed-Stress 上从 routed_bec 到 TCMC 的提升说明，覆盖证据还不够，证据必须按任务编译。
3. **Deployable routing is feasible**：heuristic_v4 的 nonoracle router 在 Mixed-Stress 上追平 oracle-like policy，在 S500 上只差 0.006。

## 7. What Not To Overclaim

不要声称：

- TCMC 是 LongMemEval / LoCoMo SOTA；
- TCMC 解决了所有 long-context reasoning；
- LoCoMo multi-hop 已解决；
- 当前 heuristic router 是最终形式。

更稳的 claim：

```text
TCMC is a training-free, inference-time framework showing that task-conditioned evidence construction substantially improves long-horizon assistant memory under token budgets.
```

## 8. Cross-Model Smoke

为了检查当前结果是否只依赖 `deepseek-v4-flash` 作为 answer model，我们在 mixed-stress smoke100 上用 `deepseek-chat` 重新生成答案，并仍用 `deepseek-v4-flash` API judge。

```text
Dataset: LongMemEval mixed-stress smoke100
Budget: 4096 tokens
Answer model: deepseek-chat
Judge model: deepseek-v4-flash
```

结果：

| Method | Judge Accuracy | Knowledge-Update | Multi-Session |
| --- | ---: | ---: | ---: |
| relevance_topk | 0.3300 | 0.5800 | 0.0800 |
| routed_bec | 0.3200 | 0.5800 | 0.0600 |
| TCMC_compiler_v2 | 0.4500 | 0.6200 | 0.2800 |

解释：

```text
The cross-model smoke suggests that the TCMC gain is not purely an artifact of
the deepseek-v4-flash answer model. The improvement is concentrated in
multi-session questions, where task-conditioned readout/operator routing matters
more than generic relevance selection.
```

但这仍然只是 smoke test。论文版需要扩到 S300/S500，并做 paired bootstrap CI。

## 9. Cross-Model S300

我们进一步把 cross-model 从 smoke100 扩到 LongMemEval-S300 stratified subset。答案模型换成 `deepseek-chat`，judge 仍使用 `deepseek-v4-flash`。

```text
Dataset: LongMemEval-S300 stratified from S500
Answer model: deepseek-chat
Judge model: deepseek-v4-flash
Budget: 4096 tokens
```

主结果：

| Method | Overall | KU | MS | Temporal |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 0.2333 | 0.1667 | 0.1207 | 0.0536 |
| routed_bec | 0.5900 | 0.7963 | 0.3966 | 0.2143 |
| compiler_v2_unconditional | 0.5600 | 0.1667 | 0.7241 | 0.3571 |
| TCMC_nonoracle_v4 | 0.6667 | 0.7593 | 0.7241 | 0.3571 |

Paired bootstrap:

```text
TCMC_nonoracle_v4 - routed_bec:
diff = +0.0767, 95% CI = [+0.0367, +0.1167]

TCMC_nonoracle_v4 - relevance_topk:
diff = +0.4333, 95% CI = [+0.3767, +0.4933]
```

这个结果比 smoke100 更关键，因为它显示：

```text
Unconditional compiler_v2 is not enough. It improves multi-session and temporal,
but hurts ordinary knowledge-update. TCMC_nonoracle_v4 recovers the knowledge-update
performance by routing ordinary questions away from versioned_update while keeping
the multi-session gains.
```

因此 cross-model S300 不只是“换模型也有效”，还提供了一个更强的机制证据：

```text
The gain comes from task-conditioned routing and evidence compilation, not from
blindly applying a stronger compiler to every question.
```

## 10. Component Ablation

Component ablation shows which parts of TCMC matter.

On LongMemEval-S500:

```text
relevance_selection              = 0.1920
budgeted_evidence_coverage       = 0.5380
task_conditioned_compiler        = 0.5680
compiler_v2_unconditional        = 0.5320
TCMC_nonoracle_v4                = 0.6240
oracle_like_router               = 0.6300
```

The key S500 comparison is:

```text
TCMC_nonoracle_v4 - compiler_v2_unconditional:
diff = +0.0920, 95% CI = [+0.0640, +0.1220]
```

This means the router is not a cosmetic layer. It recovers failures caused by applying compiler_v2 indiscriminately.

On Mixed-Stress:

```text
relevance_selection              = 0.1218
budgeted_evidence_coverage       = 0.4744
task_conditioned_compiler_v1     = 0.5833
plus_versioned_update            = 0.5962
plus_slot_operators              = 0.6474
plus_multi_session_router        = 0.6603
TCMC_nonoracle_v4                = 0.6603
```

Stable component gains:

```text
compiler_v1 - routed_bec:
diff = +0.1090, 95% CI = [+0.0641, +0.1603]

plus_slot_operators - plus_versioned_update:
diff = +0.0513, 95% CI = [+0.0192, +0.0897]
```

Mixed component:

```text
plus_versioned_update - compiler_v1:
diff = +0.0128, 95% CI = [-0.0513, +0.0705]
```

Interpretation:

```text
Versioned update is useful as a routed specialist, not as a universal operator.
This supports the paper's framing: the core problem is task-conditioned memory
compilation, not simply stronger retrieval or more aggressive evidence rewriting.
```
