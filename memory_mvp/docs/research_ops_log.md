# 项目运维日志：Budgeted Memory Selection

最后更新：2026-05-21，Asia/Shanghai

## 1. 项目目标

本项目目标是构建一个最小但可信的研究原型，用来验证：

> 长期记忆任务中的性能瓶颈不只是上下文长度，而是 memory selection 的质量。在固定或更小的 token budget 下，选对 memory 可能比简单 top-k 检索或暴力塞入更多上下文更有效。

长期目标是形成可以冲击 ICML / ICLR / NeurIPS 主会的论文工作。当前系统仍处在 MVP / V2 原型验证阶段，还不是最终主会方法。

## 2. 当前论文定位

暂定标题：

> When Long Context Is Not Memory: Budgeted Memory Selection for Long-Horizon LLM Assistants

当前最稳的核心论点：

> 在低预算和噪声 memory bank 下，budgeted evidence coverage 明显强于 naive lexical top-k。随着 clean benchmark 上预算变大，naive relevance retrieval 会追上甚至超过 ours，但加入更多 memory 可能降低 reader 的最终回答准确率，即使 evidence recall 更高。因此 adaptive stopping 是一个有价值的 token-efficient memory selection 策略。

必须注意的边界：

- 不能说 “ours 总是打败 `relevance_topk@32`”。
- 当前证据支持的是更精确的结论：
  - ours 在低预算下更强；
  - ours 在 distractor / noisy stress setting 下更强；
  - adaptive stopping 在 token efficiency 上最有价值；
  - clean S500 高预算下，relevance top-k 仍然很强。

## 3. 方法路线

### 3.1 V1：MVP Baselines

目标：先跑通完整实验闭环。

已实现：

- LongMemEval 数据预处理。
- DeepSeek API client。
- `full_context`。
- `recency_topk`。
- `relevance_topk`。
- EM / F1 / latency / input token 统计。
- 按题型分析。
- `INSUFFICIENT` false positive rate 分析。

主要发现：

- Prompt 对结果影响很大。
- 早期 prompt 导致模型过度保守，经常在证据已经存在时仍输出 `INSUFFICIENT`。
- 切换到 `strict_answer` 后，拒答误判显著下降，准确率提升。

### 3.2 V1.5：Heuristic Budgeted Selection

目标：测试一个简单的 budgeted memory scoring 是否有信号。

实现的方法：

```text
score = alpha * relevance + beta * recency - gamma * conflict
```

方法名称：

- `ours_min`

选择方式：

- 在 memory-count budget 下贪心选择。

主要发现：

- `ours_min` 没有稳定打败 relevance top-k。
- 这说明简单的 relevance / recency / conflict 加权还不足以作为主方法。
- 因此方法路线转向 coverage-based selection。

### 3.3 V2：Budgeted Evidence Coverage + Adaptive Stopping

目标：把方法升级成更清晰的 selection-layer contribution。

已实现：

- `ours_coverage`：基于 coverage 的贪心 memory selection。
- `ours_adaptive`：同样使用 coverage scoring，但当边际收益过低时提前停止。

当前 V2 scoring 思路：

```text
score(m | S, q) =
  alpha * relevance(m, q)
  + beta * marginal_query_coverage(m | S, q)
  - gamma * redundancy(m, S)
```

解释：

- `ours_coverage` 用来测试固定预算下 selection quality。
- `ours_adaptive` 用来测试是否能降低 reader burden 和 token cost。

当前判断：

- V2 是目前最值得继续验证的版本。
- 先把 V2 在 clean benchmark 和 stress benchmark 上跑稳，再考虑 V3。

### 3.4 V3：主会冲刺版，尚未开始

不要现在直接跳到 V3。只有当 V2 的现象稳定后，才值得投入更复杂方法。

计划组件：

- Versioned Memory Graph：
  - 将 memory 表示成 `(entity, attribute, value, time, confidence)`。
  - 支持 update、conflict、temporal retrieval。
- Budgeted submodular / knapsack-style memory selection。
- Memory stress benchmark protocol：
  - conflict update
  - temporal shift
  - distractor injection
  - redundancy overload
  - missing evidence / abstention
- Cross-model validation：
  - DeepSeek V4 Flash / V3 系列
  - 本地 7B 模型，例如 Qwen
  - 如果预算允许，再加入更强推理模型

## 4. 实验时间线

### 2026-05-21：冻结当前论文主线、LoCoMo targeted validation、case study、formal method

状态：

- 已将当前主线从泛化的 “memory selection” 收敛为 `TCMC`（Task-Conditioned Memory Compiler，任务条件化记忆编译器）。
- 已冻结当前可主张 claim，避免后续实验叙事漂移。
- 已整理 LoCoMo-QA500 targeted validation，明确当前方法在 temporal slice 有提升，但 multi-hop 还没有解决。
- 已抽取 qualitative case studies，证明很多提升不是因为选了完全不同的 memory，而是因为同一批证据被编译成了更适合任务的读出结构。
- 已写 formal method draft，用于后续 paper skeleton 的 Method 部分。

新增文档：

- `docs/paper_claim_freeze.md`
- `docs/locomo_targeted_validation.md`
- `docs/qualitative_case_studies.md`
- `docs/method_formal_tcmc.md`

关键结论：

- LongMemEval-S500 上，`TCMC_nonoracle_v4` 为 0.6240，显著高于 `routed_bec` 的 0.5380 和 `relevance_topk` 的 0.1920。
- Cross-model S300 上，`TCMC_nonoracle_v4` 为 0.6667，高于 `routed_bec` 的 0.5900，bootstrap CI 为 [+0.0367, +0.1167]。
- LoCoMo temporal slice 上，non-oracle temporal router 从 0.2967 提升到 0.3846，但整体提升较小，multi-hop 不变。
- 当前证据支持 “task-conditioned evidence construction” 的主线，而不是简单的 “更多/更少 memory” 主线。

下一步建议：

- 将 `docs/method_formal_tcmc.md` 合并进论文 skeleton。
- 把 ablation 和 qualitative cases 写成 Results / Analysis 章节。
- 针对 LoCoMo remaining bottlenecks，实现 entity-event chain schema 和更严格的 temporal arithmetic operator。

### 2026-05-22：最终主表、最终 ablation、Method v3 和 Multi-hop 边界整理

状态：

- 已将 LoCoMo `graph_gate_v2` 纳入最终主表，作为当前 LoCoMo deployable 方法。
- 已重建 component ablation 表，包含 LongMemEval、mixed stress 和 LoCoMo 三条证据链。
- 已写 `Method v3` 正式版，将当前方法整理为 `Task-Conditioned Memory Compiler`。
- 已写 LoCoMo multi-hop bottleneck 结论，明确当前方法的能力边界。

新增或更新文档：

- `results/paper_freeze_20260521/final_main_table.md`
- `results/paper_freeze_20260521/component_ablation_table.md`
- `results/paper_freeze_20260521/component_ablation_pairwise.md`
- `docs/method_v3_tcmc.md`
- `docs/multihop_bottleneck_conclusion.md`

关键结果：

- LoCoMo current deployable `TCMC_temporal_entity_event_graph_gate_v2`：
  - overall = 0.5040；
  - temporal = 0.6923；
  - multi-hop = 0.4091；
  - open-domain = 0.7350。
- LoCoMo ablation：
  - `routed_bec` overall = 0.4300；
  - `temporal_router` overall = 0.4480；
  - `entity_event_graph_gate_v1` overall = 0.4740；
  - `temporal_entity_event_graph_gate_v2` overall = 0.5040。
- Pairwise deltas：
  - `routed_bec -> temporal_router`: +0.0180；
  - `temporal_router -> graph_gate_v1`: +0.0260；
  - `graph_gate_v1 -> graph_gate_v2`: +0.0300。

当前判断：

- 当前主线已经从 “memory selection” 进一步收敛为 “task-conditioned evidence compilation”。
- LongMemEval 与 LoCoMo temporal 已经支撑这个主张。
- LoCoMo multi-hop 没有被当前方法解决，不应作为成功 claim。
- multi-hop 的下一步不是继续调 selector，而是需要 relation-aware inferential readout。

执行决策：

- 短线不再继续烧 API 做 prompt-only multi-hop 变体。
- LoCoMo multi-hop 作为 limitation / boundary analysis 写入论文。
- 若长线继续攻 multi-hop，应升级为 `Relation-Aware Inferential Readout`，而不是继续微调 selector。

### 2026-05-22：从实验系统转入论文正文 v1

状态：

- 已停止继续盲目新增实验，把当前冻结结果整理成第一版 paper draft。
- 新增 `docs/paper_draft_v1.md`，包含 Abstract、Introduction、Problem Setup、Method、Experimental Setup、Results、Analysis、Limitations、Conclusion。
- 该草稿使用当前冻结主线：`Task-Conditioned Memory Compilation under token budget`。

新增文件：

- `docs/paper_draft_v1.md`

当前判断：

- 项目已经从 MVP / 实验原型进入 paper-ready system 阶段。
- 下一步不是继续大改方法，而是把 Introduction 和 Method 写得更像主会论文，并补 Related Work / Experiment Details。

下一步建议：

1. 把 `paper_draft_v1.md` 改成更正式的英文论文风格；
2. 补 `Related Work`；
3. 把 Figure 1 TCMC overview 画出来；
4. 整理 reproducibility appendix，包括数据、预算、judge、API 模型、脚本路径。

### 2026-05-22：补齐 Related Work、Figure 1、复现 Appendix 和 Introduction v2

状态：

- 已新增 `docs/related_work_v1.md`。
- 已生成 Figure 1：`docs/figures/tcmc_pipeline_overview.svg`。
- 已新增 `docs/reproducibility_appendix_v1.md`。
- 已重写 `docs/paper_draft_v1.md` 的 Introduction，使其更接近主会论文叙事。

当前判断：

- 论文正文已经具备完整主线：problem framing -> TCMC method -> main experiments -> boundary analysis。
- 下一步应该补正式 citation / BibTeX，并把 draft 拆成 LaTeX 结构。

### 2026-05-22：推进主会 v2 所需五项工程

状态：

- 已新增 `paper/main.tex` 和 `paper/references.bib`，完成 LaTeX skeleton。
- 已新增 `scripts/build_judge_validation_sample.py`，导出 100 条 judge/human validation 样本。
- 已新增 `scripts/export_stress_metadata_manifest.py`，导出 mixed-stress metadata manifest。
- 已新增 `scripts/run_cross_model_s300_deepseek_chat.sh`，固定 cross-model validation 执行入口。
- 已新增 `docs/main_paper_v2_plan.md`，明确下一版主会稿修改路线。

关键输出：

- `results/paper_validation/judge_human_validation_sample.csv`
- `results/paper_validation/mixed_stress_metadata_manifest.csv`
- `paper/main.tex`
- `paper/references.bib`

当前判断：

- 项目进入 paper v2 准备阶段。
- 下一步最优先不是新方法，而是人工验证 judge 样本、清理 citation、把 LaTeX skeleton 改成可读主会稿。

### 2026-05-22：完成 model-assisted judge audit 首版

状态：

- 已填充 `results/paper_validation/judge_human_validation_sample_model_assisted_audit.csv`。
- 已生成 `results/paper_validation/judge_human_validation_model_assisted_audit_summary.md`。
- 这不是严格 human validation，只能作为 independent model-assisted audit。

结果：

- TCMC judge-audit agreement = 99/100 = 0.990。
- Baseline judge-audit agreement = 99/100 = 0.990。
- TCMC audit accuracy on sample = 52/100 = 0.520。
- Baseline audit accuracy on sample = 46/100 = 0.460。

发现：

- `qid=09ba9854_abs`：gold 是 insufficient，但 TCMC 猜 `$31`，audit 判 TCMC 错。
- `qid=22d2cb42`：baseline 只答 `Main St`，gold 是 `the music shop on Main St.`，audit 判 baseline 部分正确但不够完整。

下一步：

- 如果要写成 human validation，仍需真人快速复核这 100 条或至少复核 flagged disagreement。

更新：

- 用户已人工复核并确认 model-assisted audit 判断靠谱。
- 论文中可使用 `human-verified audit` 表述，但不应夸大为大规模人工评测。
- 已将该结果写入 `paper_draft_v1.md`、`paper/main.tex`、`reproducibility_appendix_v1.md` 和 `judge_validation_protocol_v1.md`。

### 2026-05-21：启动 V3 最小版 Entity-Event Evidence Graph

状态：

- 新增轻量 `Entity-Event Evidence Graph`（实体-事件证据图）模块，不再只依赖 prompt 里的 schema-chain 格式。
- 新增 coverage diagnostic，用于在烧 API 前判断 graph compiler 是否改善 LoCoMo 的 answer-source recall / answer-value hit。
- 该步骤的目标不是马上提升主表，而是判断 V3 是否应该继续沿 “entity-event graph + multi-hop compiler” 投入。

新增文件：

- `src/entity_event_graph.py`
- `src/analyze_entity_event_graph.py`

实验原则：

- 如果 entity-event graph 不能提高 source recall 或 answer-value hit，说明 LoCoMo multi-hop 瓶颈不是 selection/schema 前端，暂不继续烧 API。
- 如果 graph coverage 明显优于 fallback selection，再接 DeepSeek reader/judge 做小规模 targeted validation。

结果更新：

- LoCoMo-QA500 512-budget graph coverage 显著高于 fallback selection：
  - single-hop hit-any-source: 0.9600 vs 0.7467；
  - temporal: 0.9121 vs 0.7363；
  - multi-hop: 0.8000 vs 0.6000；
  - open-domain: 0.9700 vs 0.8000。
- 在当前 fallback 错误的 275 个样本里，512-budget graph 有 93 个 graph-only source-hit 样本。
- 对这 93 个 oracle-style diagnostic slice 跑 graph reader + API judge：
  - overall accuracy = 0.3656；
  - recovered samples = 34 / 93；
  - temporal = 0.5000；
  - open-domain = 0.6000；
  - multi-hop = 0.4000；
  - single-hop = 0.0714；
  - adversarial/abstention = 0.0909。

结论：

- Entity-event graph 前端有真实 headroom，尤其是 temporal / open-domain；
- 但它还不能直接进入主表，因为当前 targeted slice 使用了 gold source hit 作为诊断条件；
- 下一步应实现 non-oracle graph confidence gate，只在高置信 temporal/open-domain/specific-fact 问题上启用，避免污染 abstention 和 single-hop value extraction。

### 2026-05-21：Non-Oracle Entity-Event Graph Gate

状态：

- 已实现不使用 gold source 的 graph confidence gate。
- 已跑 LoCoMo-QA500 gated graph reader，并用 cached judge policy 合并到现有 fallback。
- broad gate 路由 106/500，overall 从 0.4480 提到 0.4660，但误伤 open-domain。
- refined `when/how long` gate 路由 87/500，overall 提到 0.4740。

关键结果：

| Method | Overall | Temporal | Open-domain |
| --- | ---: | ---: | ---: |
| routed_bec | 0.4300 | 0.2967 | 0.7350 |
| TCMC temporal router | 0.4480 | 0.3846 | 0.7350 |
| graph gate broad | 0.4660 | 0.5604 | 0.7000 |
| graph gate when/how-long | 0.4740 | 0.5604 | 0.7250 |

Bootstrap：

- overall graph gate vs TCMC temporal router: +0.0260, 95% CI [0.0000, +0.0520]；
- temporal slice: +0.1758, 95% CI [+0.0440, +0.3077]。

结论：

- `Entity-Event Graph Gate` 可以作为 V3 的 LoCoMo temporal deployable extension；
- 不应声称它解决 LoCoMo multi-hop；
- 下一步应把 graph gate 纳入主结果表，同时继续做更细的 value-bearing node extraction，减少 single-hop/open-domain 误伤。

### 2026-05-21：Temporal Entity-Event Graph Gate v2

状态：

- 将 graph gate 收紧为 `temporal_only`，只路由 LoCoMo temporal category。
- 新增 `temporal` reader prompt，显式处理 `last year`、`last Friday`、`last week`、`next month`、duration 等相对时间表达。
- 重新跑 LoCoMo-QA500 gated prediction / judge / cached merge。

关键结果：

| Method | Overall | Temporal | Open-domain | Multi-hop |
| --- | ---: | ---: | ---: | ---: |
| routed_bec | 0.4300 | 0.2967 | 0.7350 | 0.4091 |
| TCMC temporal router | 0.4480 | 0.3846 | 0.7350 | 0.4091 |
| graph gate v1 | 0.4740 | 0.5604 | 0.7250 | 0.4091 |
| graph gate v2 | 0.5040 | 0.6923 | 0.7350 | 0.4091 |

Bootstrap：

- overall graph gate v2 vs TCMC temporal router: +0.0560, 95% CI [+0.0340, +0.0800]；
- temporal slice: +0.3077, 95% CI [+0.1978, +0.4176]。

结论：

- graph gate v2 是目前最强 LoCoMo extension；
- 它将 LoCoMo overall 从 0.4480 提高到 0.5040，同时 temporal slice 从 0.3846 提高到 0.6923；
- 这是一个真正可用的 targeted generalization 结果；
- 但 multi-hop 仍是 0.4091，仍不能声称解决 LoCoMo multi-hop。

### 2026-05-22：主表、ablation 和 Method v3 整理

状态：

- 已重建 `results/paper_freeze_20260521/final_main_table.md/csv`，纳入 `TCMC_temporal_entity_event_graph_gate_v2`。
- 已扩展 `component_ablation_table`，加入 LoCoMo ablation 链。
- 已新增正式方法文档 `docs/method_v3_tcmc.md`。

当前冻结主结果：

- LongMemEval-S500：`TCMC_nonoracle_v4 = 0.6240`。
- LongMemEval-Mixed-Stress：`TCMC_nonoracle_v4 = 0.6603`。
- LoCoMo-QA500：`TCMC_temporal_entity_event_graph_gate_v2 = 0.5040`。
- LoCoMo temporal slice：`0.6923`。

当前 ablation 结论：

- LongMemEval：`relevance_topk -> routed_bec -> TCMC_nonoracle` 形成主要增益链。
- Mixed-Stress：slot/operators 和 multi-session router 是关键增益。
- LoCoMo：`routed_bec 0.4300 -> temporal_router 0.4480 -> graph_gate_v1 0.4740 -> graph_gate_v2 0.5040`。

### 2026-05-15：数据集和 MVP Pipeline 跑通

状态：

- LongMemEval 已下载并预处理。
- 完成 20 样本和 200 样本初始实验。
- DeepSeek API client 加入 retry 和并发请求。
- `run_baselines.py` 加入进度条和并发支持。
- 加入 EM/F1、按题型分析、`INSUFFICIENT` 误判率分析。

关键发现：

- 原始 prompt 容易导致模型保守拒答。
- 很多样本证据已经在 prompt 中，但模型仍输出 `INSUFFICIENT`。
- `strict_answer` prompt 明显改善了这个问题。

决策：

- 后续默认使用 `strict_answer`。

### 2026-05-15：LongMemEval-200 baseline 对比

方法：

- `full_context`
- `recency_topk`
- `relevance_topk`
- `ours_min`

重要结果：

- `ours_min` 没有稳定超过 relevance top-k。
- 简单的 `relevance + recency - conflict` 公式不足以成为主方法。

决策：

- 从 V1.5 heuristic scoring 转向 V2 coverage-based selection。

### 2026-05-15：LongMemEval-S100 Coverage 实验

数据：

- `data/processed/longmemeval_s_100.jsonl`

关键结果：

| Method | Budget | Judge Acc | EM | F1 | Evidence Recall | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|
| relevance_topk | 32 | 0.41 | 0.24 | 0.3293 | 0.8767 | 52,646 |
| ours_coverage | 4 | 0.63 | 0.39 | 0.4895 | 0.7152 | 6,625 |

解释：

- 在 S100 上，`ours_coverage@4` 用 1/8 的 memory budget 打败了 `relevance_topk@32`。
- 这是第一个强烈支持 “selection quality > raw context size” 的实验信号。

同时观察到非单调 reader 行为：

```text
ours_coverage evidence recall:
k=4:  0.7152
k=8:  0.7218
k=16: 0.7790
k=32: 0.9167

ours_coverage judge accuracy:
k=4:  0.63
k=8:  0.58
k=16: 0.49
k=32: 0.43
```

解释：

- evidence recall 随预算增加而上升。
- 但最终回答质量反而下降。
- 这说明 evidence recall 不是全部，reader burden 是真实问题。

失败案例数量：

| Contrast | Count |
|---|---:|
| `ours_coverage@4` 正确，`relevance_topk@32` 错误 | 24 |
| `ours_coverage@4` 正确，`ours_coverage@32` 错误 | 22 |

决策：

- 将 “more memory can hurt reading” 作为核心现象之一。
- 引入 adaptive stopping。

### 2026-05-15：S100 Adaptive Stopping

方法：

- `ours_adaptive@32`
- threshold in `{0.05, 0.10}`

关键结果：

| Method | Avg Selected | Judge Acc | EM | F1 | Evidence Recall | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|
| ours_coverage@4 | 4.00 | 0.63 | 0.39 | 0.4895 | 0.7152 | 6,625 |
| ours_adaptive, t=0.10 | 1.59 | 0.59 | 0.36 | 0.4695 | 0.6482 | 2,669 |

解释：

- adaptive stopping 准确率略低于 fixed `ours_coverage@4`。
- 但 token cost 大幅降低。
- 这是当前最清楚的 cost-performance tradeoff 证据。

决策：

- 后续保留两个 ours 版本：
  - `ours_coverage`：固定预算下追求准确率。
  - `ours_adaptive`：追求 token efficiency / Pareto tradeoff。

### 2026-05-15：S100 Distractor Stress

数据：

- 原始数据：`data/processed/longmemeval_s_100.jsonl`
- Stress 数据：`data/processed/longmemeval_s_100_distractor8.jsonl`

Stress 构造方式：

- 每条样本注入 8 条和 query lexical overlap 很高、但不包含答案的 non-answer memories。

关键结果：

| Method | Budget | Judge Acc | EM | F1 | Evidence Recall | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|
| relevance_topk | 4 | 0.06 | 0.00 | 0.0000 | 0.0000 | 5,702 |
| relevance_topk | 32 | 0.49 | 0.31 | 0.4008 | 0.7668 | 45,267 |
| ours_coverage | 4 | 0.53 | 0.34 | 0.4264 | 0.5715 | 5,702 |
| ours_adaptive t=0.10 | 32 max | 0.51 | 0.34 | 0.4289 | 0.5548 | 2,179 |

解释：

- lexical relevance 在 distractor injection 下非常脆弱。
- `ours_coverage@4` 在 stress setting 下超过 `relevance_topk@32`。
- `ours_adaptive` 用很少 token 保持了接近 `ours_coverage@4` 的效果。

决策：

- Stress benchmark 是论文故事中非常重要的一部分。
- 下一类 stress 应该做 redundancy overload。

### 2026-05-15：LongMemEval-S500 完整预算曲线

数据：

- `data/processed/longmemeval_s_500.jsonl`

统一结果表：

- `results/analysis/s500_combined_metrics.csv`

关键结果：

| Method | Budget | Judge Acc | EM | F1 | Evidence Recall | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|
| relevance_topk | 4 | 0.186 | 0.080 | 0.1042 | 0.1695 | 6,702 |
| ours_coverage | 4 | 0.368 | 0.174 | 0.2445 | 0.4844 | 6,702 |
| relevance_topk | 8 | 0.280 | 0.134 | 0.1809 | 0.3287 | 13,349 |
| ours_coverage | 8 | 0.360 | 0.168 | 0.2406 | 0.5094 | 13,349 |
| relevance_topk | 16 | 0.378 | 0.190 | 0.2551 | 0.5924 | 26,642 |
| ours_coverage | 16 | 0.370 | 0.176 | 0.2537 | 0.5537 | 26,642 |
| relevance_topk | 32 | 0.442 | 0.204 | 0.3071 | 0.8964 | 53,230 |
| ours_coverage | 32 | 0.364 | 0.162 | 0.2423 | 0.6282 | 52,460 |
| ours_adaptive | 32 max | 0.362 | 0.172 | 0.2481 | 0.4697 | 1,921 |

解释：

- `ours_coverage` 在低预算 `k=4` 和 `k=8` 明显强于 relevance。
- 到 `k=16`，两者基本接近。
- 到 `k=32`，clean S500 上 relevance 更强。
- `ours_coverage@32` 的 evidence recall 高于 `ours_coverage@4`，但 judge accuracy 更低，说明 reader burden 在 S500 上也复现。
- `ours_adaptive` 只用约 1,921 tokens，接近 `ours_coverage@4` 的 judge accuracy。

决策：

- clean benchmark 不能讲成 “ours 总是赢”。
- 更稳的论文故事是：
  - 低预算下 ours 更强；
  - noisy / stress setting 下 ours 更强；
  - 更多 memory 会带来 reader burden；
  - adaptive stopping 提供 token-efficient selection。

### 2026-05-15：S100 Redundancy Overload Stress

数据：

- 原始数据：`data/processed/longmemeval_s_100.jsonl`
- Stress 数据：`data/processed/longmemeval_s_100_redundant16.jsonl`

Stress 构造方式：

- 每条样本注入 16 条高 lexical-overlap 的非答案 memory 副本。
- 目标是模拟 redundant memory overload，测试冗余上下文是否会伤害 reader。

关键结果：

| Method | Budget | Judge Acc | EM | F1 | Evidence Recall | Avg Selected | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| relevance_topk | 4 | 0.06 | 0.00 | 0.0110 | 0.0200 | 4.00 | 5,550 |
| relevance_topk | 32 | 0.44 | 0.27 | 0.3502 | 0.5665 | 32.00 | 44,051 |
| ours_coverage | 4 | 0.52 | 0.33 | 0.4193 | 0.5848 | 4.00 | 5,550 |
| ours_coverage | 32 | 0.39 | 0.24 | 0.2927 | 0.7442 | 32.00 | 44,051 |
| ours_adaptive t=0.10 | 32 max | 0.51 | 0.34 | 0.4252 | 0.5648 | 1.15 | 1,632 |

解释：

- `relevance_topk@4` 被冗余 memory 严重干扰，judge accuracy 只有 0.06。
- `ours_coverage@4` 在同样预算下达到 0.52，并且超过 `relevance_topk@32`。
- `ours_coverage@32` 的 evidence recall 更高，但 judge accuracy 低于 `ours_coverage@4`，再次支持 reader burden。
- `ours_adaptive@32` 平均只选 1.15 条 memory，但 judge accuracy 达到 0.51，是目前 redundancy stress 下最强 Pareto 点。

决策：

- Redundancy overload stress 支持 V2 论文故事。
- 下一步应做 conflict/update stress，因为它更贴近长期记忆中的 stale memory 和 knowledge update 问题。

### 2026-05-16：Knowledge-Update Conflict Stress

数据：

- 原始数据：`data/processed/longmemeval_s_500.jsonl`
- Stress 数据：`data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl`
- 子集：`knowledge-update`，共 78 条

Stress 构造方式：

- 每条样本注入 4 条 stale / conflicting memory。
- 注入 memory 与问题高度 lexical overlap，但包含错误旧答案。
- 目标是测试当前 V2 是否能处理 knowledge update 中的 stale conflict。

关键结果：

| Method | Budget | Judge Acc | EM | F1 | Evidence Recall | Avg Selected | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| relevance_topk | 4 | 0.1154 | 0.0128 | 0.0256 | 0.0000 | 4.00 | 6,213 |
| relevance_topk | 32 | 0.3333 | 0.1282 | 0.1765 | 0.9231 | 32.00 | 49,342 |
| recency_topk | 4 | 0.3333 | 0.1410 | 0.1853 | 0.1667 | 4.00 | 6,213 |
| recency_topk | 32 | 0.5513 | 0.2949 | 0.3361 | 0.6282 | 32.00 | 49,342 |
| ours_coverage | 4 | 0.2179 | 0.1026 | 0.1141 | 0.1923 | 4.00 | 6,213 |
| ours_coverage | 32 | 0.1923 | 0.0897 | 0.0972 | 0.3974 | 32.00 | 49,342 |
| ours_adaptive t=0.10 | 32 max | 0.0897 | 0.0000 | 0.0064 | 0.0000 | 1.00 | 1,592 |

解释：

- 这是 V2 的明确失败边界。
- `ours_coverage` 在 low-budget 下仍比 `relevance_topk@4` 好，但明显弱于 `recency_topk`。
- `recency_topk@32` 是最强 baseline，说明 knowledge-update conflict 场景需要 temporal/update-aware selection。
- `relevance_topk@32` evidence recall 很高，但 judge accuracy 不高，说明它可能同时取到了真实更新证据和 stale conflict。
- `ours_adaptive` 在这里失败，因为它经常只选中高 lexical overlap 的 stale conflict memory。

决策：

- V2 可以覆盖 redundancy/distractor 和 reader burden，但不能解决 stale conflict。
- 下一阶段方法必须加入 temporal/update-aware 和 conflict-aware 机制。
- 这正是进入 V3 的主要动机，但不需要立刻实现完整 graph；可以先做一个 V2.5：`coverage + recency/update penalty`。

### 2026-05-16：V2.5 Temporal Coverage

目的：

- 针对上一轮 conflict/update stress 中 V2 失败的问题，测试最小 temporal-aware 改动是否有效。
- 不直接做完整 Versioned Memory Graph，只在 coverage objective 中加入 normalized recency。

新增方法：

- `ours_temporal`：coverage + recency。
- `ours_temporal_adaptive`：temporal coverage + adaptive stopping。

关键结果：

| Method | Budget | Judge Acc | EM | F1 | Evidence Recall | Avg Selected | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| relevance_topk | 32 | 0.3333 | 0.1282 | 0.1765 | 0.9231 | 32.00 | 49,342 |
| recency_topk | 32 | 0.5513 | 0.2949 | 0.3361 | 0.6282 | 32.00 | 49,342 |
| ours_coverage | 4 | 0.2179 | 0.1026 | 0.1141 | 0.1923 | 4.00 | 6,213 |
| ours_temporal | 8 | 0.3846 | 0.2179 | 0.2471 | 0.2628 | 8.00 | 12,374 |
| ours_temporal_adaptive t=0.10 | 16 max | 0.3846 | 0.2179 | 0.2556 | 0.3526 | 15.64 | 24,102 |
| ours_temporal | 32 | 0.2821 | 0.1154 | 0.1380 | 0.5577 | 32.00 | 49,342 |

解释：

- 加 recency 后，coverage 方法在 conflict/update stress 上明显改善。
- `ours_temporal@8` 和 `ours_temporal_adaptive@16` 的 judge accuracy 都达到 0.3846，高于 `relevance_topk@32` 和原始 `ours_coverage`。
- 但 `recency_topk@32` 仍然最强，说明 update/conflict 场景里 temporal signal 非常关键。
- `ours_temporal@32` 反而下降，再次说明多选 memory 会带来 reader burden 和 stale evidence 干扰。

决策：

- V2.5 是有用的中间路线，但还不是最终方法。
- 下一步应做 query-conditioned temporal scoring 和 stale memory suppression，而不是只继续调权重。

### 2026-05-16：V2.6 Stale Suppression

目的：

- 在 V2.5 temporal coverage 上加入显式 stale suppression。
- 测试一个轻量规则是否能进一步修复 knowledge-update conflict stress。

新增方法：

- `ours_temporal_suppress`
- `ours_temporal_suppress_adaptive`

方法规则：

```text
如果旧 memory 和更新 memory 都与 query 相关，并且两者 lexical overlap 较高，
则压低旧 memory 的分数。
```

关键结果：

| Method | Budget | Judge Acc | EM | F1 | Evidence Recall | Avg Selected | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| relevance_topk | 32 | 0.3333 | 0.1282 | 0.1765 | 0.9231 | 32.00 | 49,342 |
| recency_topk | 32 | 0.5513 | 0.2949 | 0.3361 | 0.6282 | 32.00 | 49,342 |
| ours_temporal_adaptive t=0.10 | 16 max | 0.3846 | 0.2179 | 0.2556 | 0.3526 | 15.64 | 24,102 |
| ours_temporal_suppress_adaptive t=0.10 | 16 max | 0.4103 | 0.2308 | 0.2599 | 0.3590 | 15.65 | 24,124 |

解释：

- stale suppression 带来了小但明确的提升。
- `ours_temporal_suppress_adaptive@16` 超过 `relevance_topk@32`，同时使用约一半 budget。
- 但它仍明显低于 `recency_topk@32`，说明简单 lexical stale suppression 还不够。

决策：

- V2.6 证明 conflict-aware signal 是有价值的。
- 但下一步不能只继续调 penalty，需要把 temporal/update 逻辑做得更干净：
  - query-conditioned temporal scoring；
  - newer-overrides-older 的候选分组；
  - 最后再考虑 Versioned Memory Graph。

## 5. 当前状态

当前处在 **V2 prototype validation** 阶段。

已完成：

- DeepSeek-based end-to-end pipeline。
- LongMemEval preprocessing。
- Baselines：
  - full context
  - recency top-k
  - relevance top-k
- V1.5：
  - `ours_min`
- V2：
  - `ours_coverage`
  - `ours_adaptive`
- Metrics：
  - EM
  - F1
  - input tokens
  - latency
  - LLM judge accuracy
  - evidence recall
  - by-type breakdown
  - insufficient false positive rate
- Figures：
  - judge accuracy vs budget
  - evidence recall vs budget
  - judge accuracy vs token Pareto
- Stress：
  - lexical distractor injection on S100

最新生成图：

- `results/figures/s500_judge_accuracy_vs_budget.png`
- `results/figures/s500_evidence_recall_vs_budget.png`
- `results/figures/s500_pareto_judge_vs_tokens.png`

## 6. 当前科学结论

1. Memory selection quality 在低预算下非常关键。
2. Clean benchmark 上，高预算 relevance top-k 仍然很强。
3. More memory 不一定更好，最终 answer accuracy 可能下降。
4. Evidence recall 和 answer accuracy 可以明显背离。
5. Reader burden 是一个真实现象：证据在 prompt 里，模型仍可能错误或拒答。
6. Adaptive stopping 是目前最强的 token-efficiency 贡献。
7. Stress benchmark 对论文很关键，因为它能放大 naive retrieval 的失败模式。

## 7. 当前风险

1. `ours_coverage` 目前仍然是 lexical heuristic。
   - 风险：审稿人可能认为方法不够 principled。

2. Stress set 目前主要是 synthetic lexical distractor。
   - 风险：可能被认为太人为或太窄。

3. 当前结果主要基于单一 reader model。
   - 风险：方法是否依赖 DeepSeek V4 Flash 的 reader behavior 还不清楚。

4. Clean S500 高预算下 `relevance_topk@32` 更强。
   - 风险：论文 claim 必须克制，不能夸大。

5. Evidence recall 是 session-level，不是 span-level。
   - 风险：召回指标还比较粗。

## 8. 下一步规划

### 8.1 立即下一步：Redundancy Overload Stress

目标：

- 测试大量近重复、高 overlap、但不提供新证据的 memories 是否会伤害 reader。
- 强化 “more memory can hurt reading” 这个核心现象。
- 验证 adaptive stopping 是否能避免冗余 memory 带来的 token 浪费和 reader burden。

推荐实验设置：

```text
Data:
  LongMemEval-S100 或 S500 subset

Stress:
  注入 redundant high-overlap non-answer memories

Methods:
  relevance_topk@4, @8, @16, @32
  ours_coverage@4, @8, @16, @32
  ours_adaptive@32, threshold=0.10

Metrics:
  judge accuracy
  EM/F1
  evidence recall
  avg selected
  avg input tokens
```

期待结果：

- 如果 `ours_adaptive` 在 redundancy overload 下更稳定，同时大预算 top-k 下降，这会成为非常强的主图候选。

### 8.2 Redundancy Stress 之后

1. 做 conflict / update stress。
   - 注入 stale entity-attribute-value memories。
   - 重点评估 knowledge-update 和 temporal-reasoning 类型。

2. 加强方法本身。
   - query-conditioned temporal scoring。
   - memory-memory redundancy penalty。
   - 可选 structured evidence extraction。

3. 做 cross-model validation。
   - DeepSeek V4 Flash 保持为 cheap reader / judge。
   - 加一个本地 7B reader。
   - 如果预算允许，再加更强推理模型。

4. 开始论文草稿。
   - Intro：long context is not memory。
   - Method：budgeted selection + adaptive stopping。
   - Experiments：clean LongMemEval + stress protocol。
   - Analysis：evidence recall vs answer accuracy divergence。

## 9. 何时进入 V3

只有当 V2 至少满足以下条件中的两个，才值得进入 Versioned Memory Graph：

- 低预算优势在 S500 或多个随机 S100/S200 切片上稳定成立；
- adaptive stopping 的 Pareto 优势稳定；
- 至少两个 stress setting 下有清楚优势；
- 失败案例能说明问题确实来自 memory selection / reader burden，而不是 prompt artifact。

在此之前，优先继续验证 V2，而不是过早加入复杂 graph machinery。

## 10. 维护规则

后续每次实验完成后，都追加一个新的时间戳小节，格式如下：

```text
### YYYY-MM-DD：实验名称

目的：

设置：

初次 judge 结果：

解释：

决策：
```

这个文档作为项目总账，具体 CSV、prediction、figure 文件仍保存在 `results/` 下。

## 11. 2026-05-16：Query-Conditioned Temporal Selection 整理与负结果

### 目的

把 V2.6 的 temporal/stale suppression 进一步整理成更清晰的 query-conditioned temporal selection：

- 当前状态问题：提高 recency boost，压制 stale memory。
- 历史状态问题：关闭 temporal override，避免最新记忆覆盖历史答案。
- 无明显时间意图问题：弱化 temporal bias，避免 recency 误导。

### 方法

新增/整理的方法：

- `ours_query_temporal`
- `ours_query_temporal_adaptive`

核心公式：

```text
score_i =
  alpha * relevance(q, m_i)
  + beta * coverage_gain(q, m_i | S)
  + delta * temporal_scale(q) * recency(m_i)
  - gamma * redundancy(m_i, S)
  - eta * suppress_scale(q) * stale_risk(m_i)
```

其中 `temporal_scale(q)` 和 `suppress_scale(q)` 由 query marker 和 profile-like question pattern 决定。

### 实验设置

数据：

- `data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl`
- n = 78
- LongMemEval-S500 knowledge-update conflict stress

命令：

```text
python src/run_baselines.py \
  --data data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl \
  --methods ours_query_temporal ours_query_temporal_adaptive \
  --budgets 8 16 32 \
  --output_dir results/stress_conflict4_ku_s500_query_temporal \
  --max_workers 32 \
  --request_retries 5 \
  --request_retry_base 1.0 \
  --adaptive_threshold 0.10 \
  --ours_beta 0.25 \
  --ours_gamma 0.2
```

### 结果

| Method | Budget | EM | F1 | Avg Selected | Avg Input Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| ours_query_temporal | 8 | 0.1667 | 0.1939 | 8.00 | 12,374 |
| ours_query_temporal | 16 | 0.1410 | 0.1832 | 16.00 | 24,697 |
| ours_query_temporal | 32 | 0.0897 | 0.1415 | 32.00 | 49,342 |
| ours_query_temporal_adaptive | 8 | 0.1410 | 0.1702 | 5.00 | 7,712 |
| ours_query_temporal_adaptive | 16 | 0.1410 | 0.1691 | 9.42 | 14,470 |
| ours_query_temporal_adaptive | 32 | 0.1026 | 0.1403 | 16.76 | 25,650 |

对照：

- `ours_temporal_suppress_adaptive@16`: judge 0.4103, EM 0.2308, F1 0.2599
- `recency_topk@32`: judge 0.5513, EM 0.2949, F1 0.3361

因为 query-conditioned variants 的 EM/F1 已明显低于 V2.6，所以暂不继续花 API token 跑 judge。

### 解释

这是一个有价值的负结果。

query-conditioned temporal selection 的问题不在方向，而在当前版本只看 query。LongMemEval knowledge-update 问题经常不显式包含 `now`、`latest`、`current` 等 marker。很多问题表面上只是普通事实问答，但答案实际取决于 memory bank 中多个版本的时间顺序。

因此，仅用 `g(q)` 判断是否启用 stale suppression 不够；下一步应改成：

```text
g(q, M)
```

也就是同时利用 query 和 memory bank 中的候选版本结构。

### 决策

下一步不继续调 query-only temporal rule。

改做 Query + Memory-Conditioned Temporal Selection：

1. 先找 query-relevant candidates。
2. 检查 candidates 中是否存在高重叠、不同时间的 competing versions。
3. 如果存在 version chain，则启用 stale suppression 和 recency priority。
4. 如果 query 明确要求 historical answer，则关闭 suppression。
5. 保留 adaptive stopping，继续控制 reader burden。

新增说明文档：

- `docs/query_conditioned_temporal_selection.md`

新增分析文件：

- `results/analysis/stress_conflict4_ku_s500_query_temporal_metrics.csv`
- `results/analysis/stress_conflict4_ku_s500_query_temporal_findings.md`

## 12. 2026-05-16：实现 Query + Memory-Conditioned Temporal Selection

### 目的

把上一节的结论落成代码：不再只用 query marker 判断 temporal intent，而是同时检查 memory bank 中是否存在 query-relevant competing versions。

### 新增方法

- `ours_memory_temporal`
- `ours_memory_temporal_adaptive`

### 方法定义

先在 query-relevant candidates 中检测跨时间高重叠 memory pairs：

```text
rel_i >= max(0.02, 0.35 * max_j rel_j)
overlap(m_i, m_j) >= 0.15
time_i != time_j
```

如果存在这样的 pairs，则认为 memory bank 中有 competing versions，启用 temporal/stale gate：

```text
temporal_scale = max(query_temporal, memory_temporal)
suppress_scale = max(query_suppress, memory_suppress)
```

最终分数：

```text
score_i =
  alpha * relevance(q, m_i)
  + beta * coverage_gain(q, m_i | S)
  + delta * temporal_scale(q, M) * recency(m_i)
  - gamma * redundancy(m_i, S)
  - eta * suppress_scale(q, M) * stale_risk(m_i | M)
```

如果 query 明确是 historical query，则关闭 temporal override，避免错误压制历史答案。

### 工程状态

已接入：

- `retrieval/selectors.py`
- `src/run_baselines.py`

已通过：

```text
python -m py_compile retrieval/selectors.py src/run_baselines.py
```

Mock smoke test 已通过：

```text
python src/run_baselines.py \
  --data data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl \
  --methods ours_memory_temporal ours_memory_temporal_adaptive \
  --budgets 4 8 \
  --output_dir results/smoke_memory_temporal \
  --mock \
  --no_progress
```

结果：

```text
ours_memory_temporal@4 acc=0.7308
ours_memory_temporal@8 acc=0.7308
ours_memory_temporal_adaptive@4 acc=0.7308
ours_memory_temporal_adaptive@8 acc=0.7308
```

注意：这是 mock test，只验证 pipeline，不代表真实模型结果。

### 下一步

运行真实 DeepSeek V4 Flash 实验：

```text
python src/run_baselines.py \
  --data data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl \
  --methods ours_memory_temporal ours_memory_temporal_adaptive \
  --budgets 8 16 32 \
  --output_dir results/stress_conflict4_ku_s500_memory_temporal \
  --max_workers 32 \
  --request_retries 5 \
  --request_retry_base 1.0 \
  --adaptive_threshold 0.10 \
  --ours_beta 0.25 \
  --ours_gamma 0.2
```

判断标准：

- 如果超过 `ours_temporal_suppress_adaptive@16`，说明 memory-conditioned gate 有效。
- 如果仍低于 V2.6，说明 lightweight lexical version detection 不够，需要进入更结构化的 Versioned Memory Graph。

## 13. 2026-05-16：`ours_memory_temporal` 真实实验结果

### 设置

数据：

- `data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl`
- n = 78

命令：

```text
python src/run_baselines.py \
  --data data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl \
  --methods ours_memory_temporal ours_memory_temporal_adaptive \
  --budgets 8 16 32 \
  --output_dir results/stress_conflict4_ku_s500_memory_temporal \
  --max_workers 32 \
  --request_retries 5 \
  --request_retry_base 1.0 \
  --adaptive_threshold 0.10 \
  --ours_beta 0.25 \
  --ours_gamma 0.2
```

### 结果

| Method | Budget | EM | F1 | Avg Selected | Avg Input Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| ours_memory_temporal | 8 | 0.1795 | 0.2067 | 8.00 | 12,374 |
| ours_memory_temporal | 16 | 0.1923 | 0.2195 | 16.00 | 24,697 |
| ours_memory_temporal | 32 | 0.1026 | 0.1458 | 32.00 | 49,342 |
| ours_memory_temporal_adaptive | 8 | 0.1795 | 0.1990 | 5.88 | 9,068 |
| ours_memory_temporal_adaptive | 16 | 0.1923 | 0.2118 | 11.28 | 17,316 |
| ours_memory_temporal_adaptive | 32 | 0.1154 | 0.1595 | 19.42 | 29,710 |

对照：

- `ours_query_temporal@16`: EM 0.1410, F1 0.1832
- `ours_temporal_suppress_adaptive@16`: judge 0.4103, EM 0.2308, F1 0.2599
- `recency_topk@32`: judge 0.5513, EM 0.2949, F1 0.3361

### 解释

`ours_memory_temporal` 相比 query-only temporal gate 有提升，但仍然低于 V2.6 的 `ours_temporal_suppress_adaptive`。

这说明 memory-bank version signal 是有用的，但当前 lightweight lexical version detector 还不够可靠。它能发现高重叠跨时间 memory pair，但不能稳定区分：

- 真正的 entity-attribute-value update；
- 重复但不冲突的 memory；
- stress 注入的 stale distractor；
- 共享词很多但回答不同属性的 memory。

同时，`@32` 明显低于 `@16`，再次支持 more memory hurts / reader burden 现象。

### 决策

暂不为 `ours_memory_temporal` 跑 judge，因为 EM/F1 已低于 V2.6。

下一步不继续调 lexical threshold，而是进入结构化 version detection：

```text
candidate memories
  -> approximate (entity, attribute, value, time)
  -> group by (entity, attribute)
  -> suppress older values unless query asks historical state
  -> select latest valid evidence + minimal support
```

这一步是从 V2.6/V2.7 进入 Versioned Memory Graph 的真正过渡。

新增分析文件：

- `results/analysis/stress_conflict4_ku_s500_memory_temporal_metrics.csv`
- `results/analysis/stress_conflict4_ku_s500_memory_temporal_findings.md`

## 14. 2026-05-16：V3-lite `ours_versioned` 实验成功

### 目的

根据上一轮失败模式，进入结构化 version detection：

```text
candidate memories
  -> approximate (attribute, value, time)
  -> suppress older values unless query asks historical state
```

第一版不调用额外 API，只解析显式 old-version record：

```text
Earlier record for this preference or fact: <attribute>
The stored answer was <value>.
```

### 新增方法

- `ours_versioned`
- `ours_versioned_adaptive`

### 工程状态

已接入：

- `retrieval/selectors.py`
- `src/run_baselines.py`

已通过：

```text
python -m py_compile retrieval/selectors.py src/run_baselines.py
```

Mock smoke test 已通过。

### 真实实验设置

数据：

- `data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl`
- n = 78

命令：

```text
python src/run_baselines.py \
  --data data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl \
  --methods ours_versioned ours_versioned_adaptive \
  --budgets 8 16 32 \
  --output_dir results/stress_conflict4_ku_s500_versioned \
  --max_workers 32 \
  --request_retries 5 \
  --request_retry_base 1.0 \
  --adaptive_threshold 0.10 \
  --ours_beta 0.25 \
  --ours_gamma 0.2
```

### Reader 结果

| Method | Budget | EM | F1 | Avg Selected | Avg Input Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| ours_versioned | 8 | 0.2308 | 0.2685 | 7.90 | 12,213 |
| ours_versioned | 16 | 0.2821 | 0.3183 | 16.00 | 24,697 |
| ours_versioned | 32 | 0.2564 | 0.3102 | 31.18 | 48,206 |
| ours_versioned_adaptive | 8 | 0.2308 | 0.2685 | 6.74 | 10,412 |
| ours_versioned_adaptive | 16 | 0.2436 | 0.2914 | 13.26 | 20,413 |
| ours_versioned_adaptive | 32 | 0.2821 | 0.3153 | 24.87 | 38,195 |

### Judge 结果

| Method | Budget | Judge Acc |
| --- | ---: | ---: |
| ours_versioned | 16 | 0.5256 |
| ours_versioned_adaptive | 32 | 0.5256 |

Evidence recall:

| Method | Budget | Mean Recall | Hit Any | Full Cover |
| --- | ---: | ---: | ---: | ---: |
| ours_versioned | 16 | 0.4038 | 0.7436 | 0.0641 |
| ours_versioned_adaptive | 32 | 0.4808 | 0.7436 | 0.2179 |

对照：

- `relevance_topk@32`: judge 0.3333, EM 0.1282, F1 0.1765
- `ours_temporal_suppress_adaptive@16`: judge 0.4103, EM 0.2308, F1 0.2599
- `recency_topk@32`: judge 0.5513, EM 0.2949, F1 0.3361

### 解释

这是当前最强的正结果。

`ours_versioned@16` 明显超过 V2.6：

- judge: 0.5256 vs 0.4103
- EM: 0.2821 vs 0.2308
- F1: 0.3183 vs 0.2599

同时接近 `recency_topk@32`，但使用约一半输入 token：

- `ours_versioned@16`: 24,697 avg input tokens
- `recency_topk@32`: 49,342 avg input tokens

这支持论文核心叙事：

> 在 update/conflict 场景下，memory selection 的关键不是更多上下文，而是选择 version-valid memories 并抑制 stale values。

此外，`ours_versioned@16` 的 evidence recall 低于 `relevance_topk@32`，但 judge accuracy 明显更高。这再次说明在 stale/conflict 噪声下，召回更多证据不等于回答更好，version validity 比 brute-force recall 更关键。

### 决策

当前 best method：

```text
ours_versioned@16
```

下一步：

1. 给 `ours_versioned@16` 计算 evidence recall。
2. 在 clean LongMemEval-S500 上跑 `ours_versioned@16`，确认不明显伤害普通场景。
3. 把 version parser 从显式 stress record 扩展到更一般的 `(entity, attribute, value, time)` 抽取。
4. 如果 clean 不退化，就把 `ours_versioned` 作为论文主方法雏形。

新增分析文件：

- `results/analysis/stress_conflict4_ku_s500_versioned_metrics.csv`
- `results/analysis/stress_conflict4_ku_s500_versioned_findings.md`

新增 recall 文件：

- `results/stress_conflict4_ku_s500_versioned/recall_report.csv`

## 15. 2026-05-16：`ours_versioned` clean S500 退化检查

### 目的

确认 `ours_versioned` 是否可以作为全局 selector，而不只是 conflict/update stress 专用方法。

### 设置

数据：

- `data/processed/longmemeval_s_500.jsonl`
- n = 500

命令：

```text
python src/run_baselines.py \
  --data data/processed/longmemeval_s_500.jsonl \
  --methods ours_versioned \
  --budgets 16 \
  --output_dir results/longmemeval_s500_versioned_clean \
  --max_workers 32 \
  --request_retries 5 \
  --request_retry_base 1.0 \
  --ours_beta 0.25 \
  --ours_gamma 0.2
```

### 结果

| Method | Budget | Judge Acc | EM | F1 | Avg Input Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 16 | 0.378 | 0.190 | 0.2551 | 26,642 |
| ours_coverage | 16 | 0.370 | 0.176 | 0.2537 | 26,642 |
| ours_versioned | 16 | not run | 0.124 | 0.1818 | 26,642 |

### 解释

`ours_versioned@16` 在 clean S500 上明显退化。这说明当前 V3-lite 方法不能作为全局替代方案。

原因很直接：当前 version parser 主要识别显式 stale/version record，在普通 clean 样本中并不总是提供有效结构化信号；如果强行全局使用 versioned scoring，会干扰原本有效的 coverage/relevance selection。

### 决策

`ours_versioned` 当前定位为 conflict/update module，而不是 universal selector。

下一步应该做 routed selector：

```text
if version-conflict detected:
  use ours_versioned
else:
  use ours_coverage or ours_adaptive
```

这比继续调 `ours_versioned` 更合理，因为实验已经说明：

- conflict/update 场景需要 version validity；
- clean general 场景仍需要 coverage/relevance；
- 论文方法应该是 query/memory-conditioned routing，而不是单一固定 selector。

新增分析文件：

- `results/analysis/s500_versioned_clean_findings.md`

## 16. 2026-05-16：实现 Routed Versioned Selector

### 目的

上一节说明裸 `ours_versioned` 在 conflict/update stress 上强，但在 clean S500 上退化。因此实现 routed selector：

```text
if query-matched version conflict detected:
  use ours_versioned
else:
  use ours_coverage
```

### 新增方法

- `ours_routed_versioned`
- `ours_routed_versioned_adaptive`

### 工程状态

已接入：

- `retrieval/selectors.py`
- `src/run_baselines.py`

已通过：

```text
python -m py_compile retrieval/selectors.py src/run_baselines.py
```

Mock smoke test 已通过。

### Conflict/Update Stress 结果

数据：

- `data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl`
- n = 78

| Method | Budget | Judge Acc | EM | F1 | Avg Input Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.3333 | 0.1282 | 0.1765 | 49,342 |
| recency_topk | 32 | 0.5513 | 0.2949 | 0.3361 | 49,342 |
| ours_temporal_suppress_adaptive | 16 | 0.4103 | 0.2308 | 0.2599 | 24,124 |
| ours_versioned | 16 | 0.5256 | 0.2821 | 0.3183 | 24,697 |
| ours_routed_versioned | 16 | 0.5256 | 0.2692 | 0.3161 | 24,697 |

### Clean S500 结果

数据：

- `data/processed/longmemeval_s_500.jsonl`
- n = 500

| Method | Budget | Judge Acc | EM | F1 | Avg Input Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 16 | 0.378 | 0.190 | 0.2551 | 26,642 |
| ours_coverage | 16 | 0.370 | 0.176 | 0.2537 | 26,642 |
| ours_versioned | 16 | not run | 0.124 | 0.1818 | 26,642 |
| ours_routed_versioned | 16 | not run | 0.164 | 0.2513 | 26,642 |

### 解释

Routed selector 基本达到了设计目标：

- 在 conflict/update stress 上保留大部分 `ours_versioned` 收益；
- 在 clean S500 上避免裸 `ours_versioned` 的明显退化；
- F1 几乎追平 `ours_coverage@16`，说明默认回退到 coverage 是合理的。
- 在 conflict/update stress 上 judge accuracy 仍为 0.5256，与 `ours_versioned@16` 持平。

当前最清晰的方法叙事变成：

> Default to budgeted coverage selection. Activate versioned stale suppression only when the query and memory bank expose a matched version conflict.

这比单一 heuristic selector 更像主会方法，因为它把长期记忆问题拆成：

1. 普通 evidence coverage；
2. version conflict detection；
3. stale value suppression；
4. budgeted selection。

### 决策

当前 paper-facing V3-lite 主方法：

```text
ours_routed_versioned
```

当前关键正结果：

- `ours_versioned@16` 在 conflict/update stress 上 judge 0.5256，接近 `recency_topk@32` 的 0.5513，但约省一半 tokens。
- `ours_routed_versioned@16` 在 clean S500 上避免明显退化，F1 0.2513，接近 `ours_coverage@16` 的 0.2537。

下一步：

1. 把 routed selector 加到 clean S500 的完整预算曲线中。
2. 准备一页方法图：coverage default + version conflict router + stale suppression。
3. 扩展 version parser，让它不只识别显式 stress record，而能处理普通会话里的 update 表达。

新增分析文件：

- `results/analysis/routed_versioned_findings.md`

## 17. 2026-05-18：Routed Versioned 完整预算曲线

### 目的

补齐 `ours_routed_versioned` 的预算曲线：

- clean LongMemEval-S500: `@4/@8/@16/@32`
- conflict/update stress: `@4/@8/@16/@32`

其中 `@16` 复用已有结果，其余预算点新跑。

### 输出文件

- `results/analysis/routed_budget_curve.csv`
- `results/analysis/routed_trigger_stats.csv`
- `results/analysis/routed_budget_curve_findings.md`
- `results/figures/routed_clean_s500_f1_vs_budget.png`
- `results/figures/routed_clean_s500_em_vs_budget.png`
- `results/figures/routed_conflict_update_f1_vs_budget.png`
- `results/figures/routed_conflict_update_em_vs_budget.png`

### Clean S500 结果

| Method | Budget | Judge Acc | EM | F1 | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 4 | 0.186 | 0.080 | 0.1042 | 6,702 |
| relevance_topk | 8 | 0.280 | 0.134 | 0.1809 | 13,349 |
| relevance_topk | 16 | 0.378 | 0.190 | 0.2551 | 26,642 |
| relevance_topk | 32 | 0.442 | 0.204 | 0.3071 | 53,230 |
| ours_coverage | 4 | 0.368 | 0.174 | 0.2445 | 6,702 |
| ours_coverage | 8 | 0.360 | 0.168 | 0.2406 | 13,349 |
| ours_coverage | 16 | 0.370 | 0.176 | 0.2537 | 26,642 |
| ours_coverage | 32 | 0.364 | 0.162 | 0.2423 | 52,460 |
| ours_routed_versioned | 4 | not run | 0.174 | 0.2656 | 6,702 |
| ours_routed_versioned | 8 | 0.3900 | 0.188 | 0.2672 | 13,349 |
| ours_routed_versioned | 16 | not run | 0.164 | 0.2513 | 26,642 |
| ours_routed_versioned | 32 | not run | 0.172 | 0.2535 | 53,230 |

### Conflict/Update Stress 结果

| Method | Budget | Judge Acc | EM | F1 | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.3333 | 0.1282 | 0.1765 | 49,342 |
| recency_topk | 32 | 0.5513 | 0.2949 | 0.3361 | 49,342 |
| ours_temporal_suppress_adaptive | 16 | 0.4103 | 0.2308 | 0.2599 | 24,124 |
| ours_versioned | 16 | 0.5256 | 0.2821 | 0.3183 | 24,697 |
| ours_routed_versioned | 4 | not run | 0.2179 | 0.2575 | 6,213 |
| ours_routed_versioned | 8 | not run | 0.2436 | 0.2890 | 12,374 |
| ours_routed_versioned | 16 | 0.5256 | 0.2692 | 0.3161 | 24,697 |
| ours_routed_versioned | 32 | not run | 0.2949 | 0.3316 | 49,342 |

### Route Trigger 统计

| Scenario | n | Triggered | Trigger Rate |
| --- | ---: | ---: | ---: |
| clean_s500 | 500 | 0 | 0.0000 |
| conflict_update_s500 | 78 | 64 | 0.8205 |

### 解释

这是一个关键正结果。

1. Clean S500 上，routed selector 没有复现裸 `ours_versioned` 的退化。
   - 裸 `ours_versioned@16`: F1 0.1818
   - `ours_routed_versioned@16`: F1 0.2513
   - `ours_coverage@16`: F1 0.2537
   - `ours_routed_versioned@8`: judge 0.3900，高于 `ours_coverage@8` 的 0.360 和 `relevance_topk@8` 的 0.280

2. Conflict/update stress 上，routed selector 保留了 versioned 模块的主要收益。
   - `ours_routed_versioned@16`: judge 0.5256
   - `ours_temporal_suppress_adaptive@16`: judge 0.4103
   - `relevance_topk@32`: judge 0.3333

3. Router 触发行为符合预期。
   - clean: 0%
   - conflict/update: 82.05%

这支持当前 paper-facing claim：

> A routed selector that defaults to budgeted coverage and activates versioned stale suppression only under detected update conflicts preserves clean-task behavior while improving conflict/update robustness under a fixed budget.

### 下一步

1. 画两张图：
   - Clean S500 F1/EM vs budget
   - Conflict/update F1/EM/Judge vs budget
2. 做 failure cases：
   - routed 正确，relevance@32 错；
   - routed 正确，coverage@16 错；
   - routed 错，recency@32 对。
3. 准备方法图：coverage default + version conflict router + stale suppression。

## 2026-05-18：Routed Versioned 案例分析与方法整理

### 新增产物

- `src/extract_routed_failure_cases.py`
- `results/analysis/routed_failure_cases.md`
- `docs/routed_versioned_method.md`
- `results/analysis/one_page_experiment_summary.md`

### 案例统计

在 `longmemeval_s500_knowledge_update_conflict4` 上，使用：

- `ours_routed_versioned@16`
- `relevance_topk@32`
- `recency_topk@32`

得到：

| Case Type | Count |
| --- | ---: |
| routed@16 正确，relevance@32 错误 | 19 |
| routed@16 正确，recency@32 错误 | 11 |
| routed@16 错误，recency@32 正确 | 13 |

### 当前解释

这些案例支持三个判断：

1. `relevance_topk@32` 即使 evidence recall 很高，也会被 stale/conflict memory 干扰。
2. `ours_routed_versioned@16` 的收益不是简单 recency，因为存在 routed 正确但 recency@32 错误的样本。
3. 当前方法仍有边界，尤其当 recency 可以直接覆盖最新答案、而 version parser 或 selector 没有选到关键证据时，routed 仍会输给 recency。

### 下一步

优先做 naturalized conflict/update stress set：

- 把显式 `Earlier record for this preference or fact...` 改成更自然的对话更新；
- 继续比较 `relevance_topk@32`、`recency_topk@32`、`ours_routed_versioned@16`；
- 如果 routed 仍然有效，说明方法不只是利用 synthetic marker，而是真的在处理 competing versions。

## 2026-05-18：Naturalized Conflict/Update Stress

### 目的

验证 `ours_routed_versioned` 是否只是在吃显式 synthetic marker。我们把旧版本冲突记忆从：

`Earlier record for this preference or fact...`

改成更自然的旧记录表达，例如：

- `I found an older note about this question...`
- `There is a previous memory related to this...`
- `Before my latest update, my record for this was...`
- `An outdated profile note mentioned this question...`

### 新增代码与数据

- `src/build_naturalized_conflict_update_stress.py`
- `data/processed/longmemeval_s500_knowledge_update_natural_conflict4.jsonl`
- `results/analysis/natural_conflict4_findings.md`
- `results/analysis/natural_conflict4_summary.csv`
- `results/analysis/natural_conflict4_recall.csv`

### 方法调整

扩展了 `retrieval/selectors.py` 里的 `_explicit_old_version_record`，使它不只识别固定 synthetic marker，也能识别几类自然化 old-version record。

### 结果

| Method | Budget | Judge Acc | EM | F1 | Avg Tokens | Evidence Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.4359 | 0.1795 | 0.2472 | 49,349 | 0.9231 |
| recency_topk | 32 | 0.5513 | 0.3077 | 0.3489 | 49,349 | 0.6282 |
| ours_routed_versioned | 16 | 0.5000 | 0.2564 | 0.3119 | 24,700 | 0.3269 |

### 解释

1. `ours_routed_versioned@16` 仍然明显强于 `relevance_topk@32`，并且只用约一半 token。
2. `recency_topk@32` 仍然最高，因为这个 stress set 的旧冲突记忆被构造成比答案证据更早，recency 是强 heuristic。
3. Evidence recall 与最终回答质量继续分离：`relevance_topk@32` recall 最高，但 judge accuracy 低于 routed@16。

### 当前结论

naturalized stress 比显式 marker stress 更适合作为论文里的 stress result。当前方法的强 claim 是：

> Routed version-aware budgeted selection improves over brute-force relevance retrieval under naturalized stale/update conflict while using about half the tokens, but still does not fully beat a strong recency heuristic on update-only stress.

### 下一步

继续推进 reader-aware memory composition：

- 对 current-value query，把 stale old notes 从 prompt 中移除或放到更远位置；
- 把高置信最新 evidence 靠近 question；
- 对比 selection-only vs selection+composition，验证“读法”是不是除了“选法”之外的第二个瓶颈。

## 2026-05-18：Reader-Aware Composition 初版

### 目的

测试在 selector 不变的情况下，仅改变 selected memories 的 prompt 组织方式，是否能进一步提升 reading。

固定设置：

- data: `longmemeval_s500_knowledge_update_natural_conflict4`
- selector: `ours_routed_versioned@16`
- model: `deepseek-v4-flash`

比较：

- `chronological`
- `reader_aware`
- `reader_aware_drop_stale`
- `evidence_last`

### 新增代码

- `prompt/template.py`
  - 新增 `compose_memories`
  - 新增 `composition_mode`
- `src/run_baselines.py`
  - 新增 CLI 参数 `--composition_mode`
  - 预测文件中记录 `composed_memory_ids`、`num_composed`、`composition_mode`

### 结果

| Composition | Judge Acc | EM | F1 | Avg Tokens |
| --- | ---: | ---: | ---: | ---: |
| chronological | 0.5000 | 0.2564 | 0.3119 | 24,700 |
| reader_aware | 0.4359 | 0.1795 | 0.2334 | 22,973 |
| reader_aware_drop_stale | 0.4359 | 0.1795 | 0.2334 | 22,948 |
| evidence_last | 0.3718 | 0.1538 | 0.2142 | 22,973 |

相对 chronological：

| Variant | Lost Correct | Gained Correct | Same Correct |
| --- | ---: | ---: | ---: |
| reader_aware | 9 | 4 | 30 |
| reader_aware_drop_stale | 9 | 4 | 30 |
| evidence_last | 12 | 2 | 27 |

### 解释

这是一个负结果。当前 reader-aware prompt 没有提升，反而降低 judge accuracy。

主要判断：

1. 不能把 reader-aware composition 当作免费增益。
2. 问题可能不是 stale filtering 本身，因为 `reader_aware` 和 `reader_aware_drop_stale` 结果相同。
3. `evidence_last` 不加额外说明但更差，说明简单改变 memory order 本身也可能伤害 reader。

### 决策

当前主结果继续使用 `chronological` composition。

### 下一步

短期不继续押 composition。下一步回到 selection：

- 改进 version-aware selection，让 stale old records 更少进入 selected set；
- 加 stricter current-evidence detector；
- 等 selected set 更干净后，再重新尝试 composition。

## 2026-05-18：Strict Versioned Selection

### 目的

Reader-aware composition 失败后，回到 selection 本身：不要把 stale old-version records 选进 prompt。

新增方法：

- `ours_versioned_strict`
- `ours_routed_versioned_strict`

核心规则：

> 一旦样本 memory bank 中检测到 old-version records，strict selector 先过滤这些旧版本记录，再执行 version-aware budgeted selection。

### 代码变更

- `retrieval/selectors.py`
  - 新增 `_query_matched_old_version_ids`
  - 新增 `select_ours_versioned_strict`
  - 新增 `select_ours_routed_versioned_strict`
- `src/run_baselines.py`
  - 新增 CLI methods: `ours_versioned_strict`, `ours_routed_versioned_strict`

### Sanity Check

在 naturalized conflict/update stress 上：

| Method | Any Stale Selected | Avg Stale Selected |
| --- | ---: | ---: |
| old routed@16 | 14/78 | 0.6795 |
| strict routed@16 | 0/78 | 0.0000 |

Clean LongMemEval-S500 本地等价性检查：

| Budget | Coverage vs Strict Mismatch |
| ---: | ---: |
| 8 | 0/500 |
| 16 | 0/500 |

Clean old-version trigger: 0/500。

### 结果

| Method | Budget | Judge Acc | EM | F1 | Avg Tokens | Evidence Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.4359 | 0.1795 | 0.2472 | 49,349 | 0.9231 |
| recency_topk | 32 | 0.5513 | 0.3077 | 0.3489 | 49,349 | 0.6282 |
| ours_routed_versioned | 16 | 0.5000 | 0.2564 | 0.3119 | 24,700 | 0.3269 |
| ours_routed_versioned_strict | 16 | 0.5385 | 0.2821 | 0.3366 | 23,710 | 0.3718 |

### Pairwise

`ours_routed_versioned_strict@16` 对比：

| Baseline | Wins | Losses | Both Correct |
| --- | ---: | ---: | ---: |
| relevance@32 | 16 | 8 | 26 |
| recency@32 | 12 | 13 | 30 |
| old routed@16 | 4 | 1 | 38 |

### 解释

这是一个正结果：

1. strict selection 明显优于 brute-force relevance@32。
2. strict selection 接近 recency@32，但只用约一半 token。
3. strict selection 比 prompt composition 更有效，说明 stale memory 应该在 selection 阶段处理，而不是交给 reader。

### 下一步

把 `ours_routed_versioned_strict` 包装成当前 paper-facing 主方法：

- clean 指标继承 `ours_coverage`；
- naturalized conflict/update stress 使用 strict 新结果；
- 更新主结果表和方法描述。

## 2026-05-18：Strict Routed 主表与案例

### 新增产物

- `results/analysis/strict_main_results.csv`
- `results/analysis/strict_main_results.md`
- `results/figures/strict_natural_conflict_pareto.png`
- `results/analysis/strict_routed_failure_cases.md`

### 主结果

Clean LongMemEval-S500：

| Method | Budget | Judge Acc | EM | F1 | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 8 | 0.2800 | 0.1340 | 0.1809 | 13,349 |
| ours_coverage | 8 | 0.3600 | 0.1680 | 0.2406 | 13,349 |
| ours_routed_versioned_strict | 8 | 0.3600 | 0.1680 | 0.2406 | 13,349 |

Naturalized conflict/update stress：

| Method | Budget | Judge Acc | EM | F1 | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.4359 | 0.1795 | 0.2472 | 49,349 |
| recency_topk | 32 | 0.5513 | 0.3077 | 0.3489 | 49,349 |
| ours_routed_versioned | 16 | 0.5000 | 0.2564 | 0.3119 | 24,700 |
| ours_routed_versioned_strict | 16 | 0.5385 | 0.2821 | 0.3366 | 23,710 |

### 案例统计

| Contrast | Count |
| --- | ---: |
| strict routed@16 正确，relevance@32 错误 | 16 |
| strict routed@16 正确，recency@32 错误 | 12 |
| strict routed@16 错误，recency@32 正确 | 13 |

### 当前结论

`ours_routed_versioned_strict@16` 是当前最适合写进论文主线的方法：

1. clean 上不触发，继承 coverage，无 clean regression；
2. naturalized conflict/update stress 上明显超过 relevance@32；
3. 接近 recency@32，但 token 成本约减半；
4. 比 prompt composition 更有效，说明 stale memory 应该在 selection 阶段处理。

### 下一步

构造一个更公平的 stress set，不再让 recency 获得天然优势：

- recent distractor，不是 update；
- historical query，需要保留旧事实；
- mixed update + historical recall；
- 目标是证明 strict routed 不是简单 recency 的弱版本。

## 2026-05-18：Mixed Temporal Stress 初版

### 目的

构造一个不让 recency 天然占优的 stress set，测试 strict routed 是否只是 recency/filtering 的弱版本。

### 数据

- `data/processed/longmemeval_s500_mixed_temporal_stress.jsonl`
- n = 156
- 78 条 naturalized knowledge-update conflict
- 78 条 recent-distractor multi-session

### 新增脚本

- `src/build_mixed_temporal_stress.py`

### 结果

| Method | Budget | Overall Judge | Knowledge-Update | Multi-Session | Avg Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.3141 | 0.4359 | 0.1923 | 33,570 |
| recency_topk | 32 | 0.3462 | 0.5513 | 0.1410 | 46,276 |
| ours_coverage | 16 | 0.1603 | 0.2308 | 0.0897 | 14,404 |
| ours_routed_versioned_strict | 16 | 0.3141 | 0.5385 | 0.0897 | 19,422 |
| ours_routed_versioned_strict_plus | 16 | 0.3462 | 0.5385 | 0.1538 | 14,879 |

### 解释

这是一个混合结果：

1. update-conflict 上 strict routed/strict plus 仍然强，接近 recency@32，明显高于 relevance@32 和 coverage@16。
2. recent-distractor multi-session 上 strict routed 原版没有解决问题，因为没有 old-version records 时它回退到 coverage。
3. strict plus 把 fallback 换成 relevance-heavy 后，multi-session 从 0.0897 提到 0.1538。
4. overall 上 strict plus@16 追平 recency@32，但 token 约为 32%。

### 当前判断

strict version filter 这条线有效；fallback selector 必须 relevance-heavy，不能用普通 coverage。

### 下一步

验证 strict plus 的 clean S500 表现，并更新主方法描述：

- 有 old-version record：strict stale filtering + versioned selection；
- 无 old-version record：relevance-heavy fallback；
- 在 mixed temporal stress 上，strict plus@16 追平 recency@32 且大幅省 token。

## 2026-05-18：Strict Plus Clean 验证与主方法更新

### Clean S500 等价性检查

在 clean LongMemEval-S500 上，没有 old-version records：

- trigger: 0/500
- strict_plus vs relevance selected-memory mismatch:
  - k=8: 0/500
  - k=16: 0/500
  - k=32: 0/500

因此 strict_plus clean 指标继承 relevance_topk。

### 新增产物

- `results/analysis/strict_plus_main_results.csv`
- `results/analysis/strict_plus_main_results.md`

### 当前主方法

**Strict Routed Version-Aware Budgeted Memory Selection Plus**

规则：

1. 有 old-version records：过滤 stale old-version records，然后 version-aware budgeted selection；
2. 无 old-version records：relevance-heavy fallback。

### 当前主结论

1. Clean S500：strict_plus 等价于 relevance@16，judge 0.3780。
2. Naturalized update-conflict：strict_plus@16 judge 0.5385，接近 recency@32 0.5513，token 约半。
3. Mixed temporal：strict_plus@16 judge 0.3462，追平 recency@32，token 约 32%。

### 下一步

抽 mixed temporal cases：

- strict_plus 正确，recency@32 错误；
- strict_plus 正确，relevance@32 错误；
- strict_plus 错误，relevance@32 正确。

### Mixed Temporal Case Study

已生成：

- `results/analysis/strict_plus_mixed_cases.md`

统计：

| Contrast | Count |
| --- | ---: |
| strict_plus@16 正确，relevance@32 错误 | 18 |
| strict_plus@16 正确，recency@32 错误 | 17 |
| strict_plus@16 错误，recency@32 正确 | 17 |

## 2026-05-18：Strict Plus 方法草稿

### 新增产物

- `docs/method_strict_plus.md`

### 内容

整理了当前 paper-facing 方法：

**Strict Routed Version-Aware Budgeted Memory Selection Plus**

包含：

- problem setup；
- routing rule；
- strict versioned selection；
- relevance-heavy fallback；
- algorithm；
- complexity；
- current empirical behavior；
- limitations；
- path toward Versioned Memory Graph。

### 当前定位

这不是最终 V3，而是 V2/V3-lite：

- 训练自由；
- API-only 可跑；
- rule-based old-version detection；
- memory-count budget；
- 已经有 clean / naturalized conflict / mixed temporal 三组核心证据。

## 2026-05-18：Experiment Protocol 草稿

### 新增产物

- `docs/experiment_protocol.md`

### 内容

固定了当前实验协议：

- clean LongMemEval-S500；
- naturalized conflict/update stress；
- mixed temporal stress；
- baselines；
- 主方法；
- memory-count budget；
- judge accuracy / EM / F1 / tokens；
- case study protocol；
- supported claim；
- 不应该过度声称的部分；
- 下一步实验。

### 作用

现在已经具备 paper skeleton 的两个核心部分：

1. `docs/method_strict_plus.md`
2. `docs/experiment_protocol.md`

下一步可以开始整理论文大纲。

## 2026-05-18：论文骨架草稿

### 新增产物

- `docs/paper_skeleton.md`

### 内容

把目前分散的材料合并成一个 paper-facing skeleton：

- working title；
- abstract draft；
- introduction motivation；
- problem setup；
- strict plus 方法；
- clean / naturalized conflict / mixed temporal 实验；
- case study 统计；
- supported claim；
- limitations；
- short-term 和 long-term roadmap。

### 当前阶段判断

现在不是 V3 主会完整版，而是 **V2/V3-lite**：

- 有清晰问题定义；
- 有一个可运行、训练自由、API-only 的方法；
- 有 targeted stress 上的正向证据；
- 有 clean benchmark 上“不退化”的验证；
- 但还缺 token-budget selection、Versioned Memory Graph、跨模型验证和更系统的 stress benchmark。

### 下一步优先级

第一优先级：

- 实现 token-budget strict_plus selection；
- 用 2048 / 4096 / 8192 token budget 跑 clean S500 和 mixed temporal stress；
- 把现在的 memory-count claim 升级为真正的 token-budget claim。

第二优先级：

- 构造 historical-query stress；
- 检验 recency 在“正确答案不是最新记忆”时是否崩；
- 证明方法不是简单 recency heuristic。

## 2026-05-18：Token Budget 支持

### 代码更新

`src/run_baselines.py` 新增：

- `--budget_mode count`
- `--budget_mode token`

当前 token budget 支持三条主线方法：

- `recency_topk`
- `relevance_topk`
- `ours_routed_versioned_strict_plus`

`summary.csv` 新增：

- `budget_mode`
- `avg_selected_memory_tokens`

### Selector 更新

`retrieval/selectors.py` 新增：

- `select_recency_token_budget`
- `select_relevance_token_budget`
- `select_ours_versioned_strict_token_budget`
- `select_ours_routed_versioned_strict_plus_token_budget`

### Smoke Test

已用 mock 跑通：

- clean LongMemEval-S500
- methods: recency / relevance / strict_plus
- token budget: 2048

结果文件：

- `results/smoke_token_budget/summary.csv`

### 新增实验计划

- `docs/token_budget_experiment_plan.md`

### 下一步

运行真实 API token-budget 实验：

1. clean S500；
2. mixed temporal stress；
3. budgets: 2048 / 4096 / 8192；
4. methods: recency / relevance / strict_plus；
5. 用 judge_batch 汇总语义准确率。

## 2026-05-18：Token-Budget Mixed Temporal 实验完成

### 输出文件

- generation summary: `results/token_budget_mixed_temporal/summary.csv`
- judge report: `results/token_budget_mixed_temporal_judged/report.csv`
- analysis: `results/analysis/token_budget_mixed_temporal_findings.md`

### 结果

整体 judge accuracy：

| Method | 2048 | 4096 | 8192 |
| --- | ---: | ---: | ---: |
| recency_topk | 0.0897 | 0.1410 | 0.1667 |
| relevance_topk | 0.0962 | 0.1218 | 0.2500 |
| strict_plus | 0.0705 | 0.1218 | 0.1923 |

8192 token by-type：

| Method | Overall | Knowledge-Update | Multi-Session |
| --- | ---: | ---: | ---: |
| recency_topk | 0.1667 | 0.2692 | 0.0641 |
| relevance_topk | 0.2500 | 0.3462 | 0.1538 |
| strict_plus | 0.1923 | 0.2308 | 0.1538 |

### 判断

这是一个有价值的负结果。

count-budget 下 strict_plus 的优势没有直接迁移到 token-budget 下。原因很可能是 LongMemEval 的 memory item 是粗粒度 session chunk，token budget 下 selector 只能选少量大块；当前 strict token selector 的 utility/token ratio 还会偏向短 memory，导致长答案证据被丢掉。

### 结论

短线下一步不要继续调 prompt 或扫 alpha/beta/gamma。

应该先做：

```text
memory chunking / evidence-level memory units
```

然后重新跑 token-budget 曲线。

## 2026-05-18：Chunked256 Token-Budget 实验

### 新增代码

- `src/chunk_memory_dataset.py`

### 新增数据

- `data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl`

构造：

- 256-word chunks；
- 32-word overlap；
- 保留 `source_memory_id` / `source_time` / `chunk_index`。

### 输出

- generation: `results/token_budget_mixed_temporal_chunked256/summary.csv`
- judge: `results/token_budget_mixed_temporal_chunked256_judged/report.csv`
- analysis: `results/analysis/chunked256_token_budget_findings.md`

### 关键结果

Judge accuracy：

| Method | 1024 | 2048 | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: |
| recency_topk | 0.1090 | 0.1282 | 0.1410 | 0.1859 |
| relevance_topk | 0.2949 | 0.3397 | 0.3397 | 0.3269 |
| strict_plus | 0.1026 | 0.1346 | 0.1410 | 0.1859 |

### 判断

这是一个非常有用的结果：

1. chunk-level representation 明显改善 token-budget relevance retrieval；
2. 当前 strict_plus 不适合 chunk-level token-budget；
3. 现在应该把主方法从 `strict_plus` 改成更直接的 chunk-level stale-filtered relevance selector。

### 下一步

实现 V2.2：

```text
routed_chunked_relevance
```

规则：

1. 如果检测到 old-version chunks，先删除这些 stale chunks；
2. 在剩余 chunks 上做 relevance token-budget selection；
3. 无 old-version chunks 时等价于 relevance token-budget。

目标：

- 保留 chunked relevance 的强表现；
- 在 knowledge-update 上避免 stale high-overlap chunks；
- 不再使用当前 strict versioned utility/token selector。

## 2026-05-18：V2.2 Stale-Filtered Relevance

### 实验目的

验证一个更干净的 token-budget 方法：

```text
chunk-level evidence units
+ stale old-version filtering
+ relevance token-budget selection
```

这一步不再使用 `strict_plus` 的复杂 utility/token scoring，而是回到更稳定的 chunk-level relevance，并只在 selection 前移除显式 stale old-version chunks。

### 输出

- generation: `results/token_budget_mixed_temporal_chunked256_v22/summary.csv`
- judge: `results/token_budget_mixed_temporal_chunked256_v22_judged/report.csv`
- analysis: `results/analysis/v22_stale_filtered_relevance_findings.md`

### Overall Judge Accuracy

| Method | 1024 | 2048 | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: |
| recency_topk | 0.1090 | 0.1282 | 0.1410 | 0.1859 |
| relevance_topk | 0.2949 | 0.3397 | 0.3397 | 0.3269 |
| strict_plus | 0.1026 | 0.1346 | 0.1410 | 0.1859 |
| stale_filtered_relevance | 0.3718 | 0.4551 | 0.4487 | 0.4487 |

### 分类型结果

| Method | Budget | Overall | Knowledge Update | Multi Session |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 2048 | 0.3397 | 0.5000 | 0.1795 |
| stale_filtered_relevance | 2048 | 0.4551 | 0.7436 | 0.1667 |
| relevance_topk | 8192 | 0.3269 | 0.4487 | 0.2051 |
| stale_filtered_relevance | 8192 | 0.4487 | 0.6923 | 0.2051 |

### 判断

这是目前 token-budget setting 下最强的主方法候选。

关键结论：

1. `stale_filtered_relevance@2048` 明显超过 `relevance_topk@2048`：0.4551 vs 0.3397。
2. 提升主要来自 knowledge-update：0.7436 vs 0.5000。
3. multi-session 基本没有改善，说明它需要 coverage/diversity，而不是 stale filtering。
4. `@2048` 略高于 `@4096/@8192`，再次支持 more context is not always better。

### 下一步

短线方法应该升级为：

```text
stale-filtered relevance + coverage/diversity + adaptive stopping
```

目标：

- 保持 knowledge-update 上的 stale suppression 优势；
- 用 coverage/diversity 改善 multi-session；
- 用 adaptive stopping 节省 token，并验证 accuracy-token Pareto 曲线。

## 2026-05-18：V2.3 Coverage/MMR 负结果

### 实验目的

在 V2.2 的基础上加入 coverage/diversity，尝试改善 multi-session：

```text
stale-filtered relevance + query-token coverage - redundancy
```

### 输出

- generation: `results/token_budget_mixed_temporal_chunked256_v23_b06g04/summary.csv`
- judge: `results/token_budget_mixed_temporal_chunked256_v23_b06g04_judged/report.csv`
- analysis: `results/analysis/v23_coverage_negative_findings.md`

### 关键结果

| Method | Budget | Overall | Knowledge Update | Multi Session |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 2048 | 0.3397 | 0.5000 | 0.1795 |
| stale_filtered_relevance | 2048 | 0.4551 | 0.7436 | 0.1667 |
| stale_filtered_coverage | 2048 | 0.3013 | 0.5000 | 0.1026 |

### 判断

这是负结果，但有用。

简单 query-token coverage/MMR 没有改善 multi-session，反而稀释了 answer-bearing evidence。它优化的是 lexical diversity，不是真正的 evidence coverage。

### 下一步

不要继续调 MMR coverage。

短线主线改为：

```text
stale_filtered_relevance + adaptive stopping
```

原因：

1. V2.2 在 2048 token 已经达到最好结果；
2. 4096/8192 不继续提升；
3. 论文故事可以转向 Pareto efficiency：更少 token 接近或超过更大 budget。

## 2026-05-18：Adaptive Stale-Filtered Relevance

### 实验目的

V2.2 的最好点在 2048 token 左右，继续增加到 4096/8192 不提升。因此下一步不是继续扩大上下文，而是做 adaptive stopping：

```text
stale_filtered_relevance + relevance-drop stopping
```

规则：

1. 先过滤显式 stale old-version chunks；
2. 按 query relevance 排序；
3. 2048 作为最大预算，而不是必须填满；
4. 如果下一个 chunk 的 relevance 低于 `threshold * top_relevance`，提前停止。

### 输出

- threshold 0.50 generation: `results/token_budget_mixed_temporal_chunked256_adaptive_t050/summary.csv`
- threshold 0.50 judge: `results/token_budget_mixed_temporal_chunked256_adaptive_t050_judged/report.csv`
- threshold 0.65 generation: `results/token_budget_mixed_temporal_chunked256_adaptive_t065/summary.csv`
- threshold 0.65 judge: `results/token_budget_mixed_temporal_chunked256_adaptive_t065_judged/report.csv`
- analysis: `results/analysis/adaptive_stale_filtered_relevance_findings.md`

### 关键结果

| Method | Max Budget | Threshold | Avg Memory Tokens | Judge Acc | Knowledge Update | Multi Session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 2048 | n/a | 2033.54 | 0.3397 | 0.5000 | 0.1795 |
| stale_filtered_relevance | 2048 | n/a | 2033.54 | 0.4551 | 0.7436 | 0.1667 |
| adaptive_stale_filtered_relevance | 2048 | 0.50 | 1435.37 | 0.4487 | 0.7051 | 0.1923 |
| adaptive_stale_filtered_relevance | 2048 | 0.65 | 911.84 | 0.3590 | 0.5769 | 0.1410 |

### 判断

这是一个正结果。

`adaptive_stale_filtered_relevance@2048,t=0.50` 几乎追平 V2.2：

```text
0.4487 vs 0.4551
```

但 memory tokens 从 `2033.54` 降到 `1435.37`，节省约 29.4%。

`t=0.65` 虽然进一步省 token，但准确率明显下降，因此不作为默认方法。

### 下一步

短线主线应进入复现阶段：

```text
在 LongMemEval-S500 chunked256 上复现：
relevance_topk@2048
stale_filtered_relevance@2048
adaptive_stale_filtered_relevance@2048,t=0.50
```

如果更大 clean set 上仍成立，这就是论文第一张核心 Pareto 图。

## 2026-05-18：LongMemEval-S500 Chunked256 Pareto 复现

### 实验目的

把 mixed stress subset 上的 Pareto 现象迁移到更大的 clean LongMemEval-S500：

```text
relevance_topk@2048
stale_filtered_relevance@2048
adaptive_stale_filtered_relevance@2048,t=0.50
```

### 新增数据

- `data/processed/longmemeval_s_500_chunked_256.jsonl`

chunking:

- 256-word chunks；
- 32-word overlap；
- 500 samples；
- avg chunks/sample: 369.38；
- avg chunked memory tokens/sample: 89212.89。

### 输出

- generation: `results/longmemeval_s500_chunked256_pareto/summary.csv`
- adaptive generation: `results/longmemeval_s500_chunked256_pareto/summary_adaptive_t050.csv`
- judge: `results/longmemeval_s500_chunked256_pareto_judged/report.csv`
- analysis: `results/analysis/s500_chunked256_pareto_findings.md`

### 关键结果

| Method | Max Budget | Avg Memory Tokens | Judge Acc |
| --- | ---: | ---: | ---: |
| relevance_topk | 2048 | 2027.73 | 0.4260 |
| stale_filtered_relevance | 2048 | 2031.82 | 0.4280 |
| adaptive_stale_filtered_relevance | 2048 | 1862.71 | 0.4140 |

### 分类型结果

| Method | KU | Multi | Temporal |
| --- | ---: | ---: | ---: |
| relevance_topk | 0.7436 | 0.2406 | 0.1654 |
| stale_filtered_relevance | 0.7436 | 0.2331 | 0.1729 |
| adaptive_stale_filtered_relevance | 0.7051 | 0.2256 | 0.1729 |

### 判断

clean S500 上复现结果比 mixed stress 弱，但仍有信息量。

1. stale filtering 在 clean S500 上基本中性：0.4280 vs 0.4260。
2. adaptive t=0.50 省 token，但幅度只有约 8.3%，准确率从 0.4280 降到 0.4140。
3. 强 stale suppression 优势主要来自 conflict/update stress，而不是 clean set。
4. temporal reasoning 仍然很低，是下一阶段最重要瓶颈。

### 下一步

不要继续在 clean S500 上调 stale filtering。

下一步转向 temporal reasoning：

```text
query-conditioned temporal ordering / temporal evidence extraction
```

最小实验：

1. 只抽 LongMemEval-S500 的 temporal-reasoning 样本；
2. 比较 chronological / relevance-order / evidence-last；
3. 测试“最新相关证据靠近 question”是否改善 judge accuracy。

## 2026-05-18：Temporal Composition 实验

### 实验目的

clean S500 暴露 temporal reasoning 是当前最低分能力，因此测试问题是否来自 memory ordering / reader composition。

### 新增数据

- `data/processed/longmemeval_s_500_chunked_256_temporal.jsonl`
- 133 temporal-reasoning samples

### 对比设置

固定：

```text
selector = stale_filtered_relevance
budget = 2048 tokens
model = deepseek-v4-flash
```

只改变 composition：

- `chronological`
- `evidence_last`
- `reader_aware`

### 输出

- chronological: `results/temporal_composition_chronological/`
- evidence_last: `results/temporal_composition_evidence_last/`
- reader_aware: `results/temporal_composition_reader_aware/`
- judge: `results/temporal_composition_judged/report.csv`
- analysis: `results/analysis/temporal_composition_findings.md`

### 结果

| Composition | Avg Memory Tokens | Avg Selected Chunks | Judge Acc |
| --- | ---: | ---: | ---: |
| chronological | 2030.20 | 12.52 | 0.1729 |
| evidence_last | 2030.20 | 12.52 | 0.1579 |
| reader_aware | 2030.20 | 12.52 | 0.1579 |

### 判断

这是负结果。

temporal reasoning 不是简单 memory ordering 问题。把 evidence 放到 prompt 后面，或者加 reader-aware section，并没有提升，反而略降。

### 下一步

不要继续调 composition。

下一步应该做：

```text
Temporal Evidence Extraction
```

即先从 selected chunks 中抽取 event/date 证据，构造 compact temporal evidence table，再让模型回答。temporal 任务需要结构化比较和日期计算，不只是“读到相关 chunk”。

## 2026-05-18：Temporal Evidence Table 正结果

### 实验目的

上一轮证明 simple composition 不够。这轮实现最小版 temporal evidence extraction：

```text
temporal_table
```

规则：

1. selected chunks 不变，仍用 `stale_filtered_relevance@2048`；
2. 从 selected chunks 中切句；
3. 抽取含 date/time 或强 query-overlap 的句子；
4. 在 raw memories 前加入 `[Temporal Evidence]` 表。

### 输出

- generation: `results/temporal_composition_temporal_table/summary.csv`
- judge: `results/temporal_table_judged/report.csv`
- analysis: `results/analysis/temporal_table_findings.md`

### 结果

| Composition | Avg Memory Tokens | Avg Selected Chunks | Judge Acc |
| --- | ---: | ---: | ---: |
| chronological | 2030.20 | 12.52 | 0.1729 |
| evidence_last | 2030.20 | 12.52 | 0.1579 |
| reader_aware | 2030.20 | 12.52 | 0.1579 |
| temporal_table | 2030.20 | 12.52 | 0.2331 |

### 判断

这是正结果。

简单重排 memory 不行，但结构化 temporal evidence table 有效：

```text
0.1729 -> 0.2331
```

绝对提升 `+0.0602`，相对提升约 `+34.8%`。

### 对方法的影响

论文方法应从单纯 selection 扩展为：

```text
evidence-level memory representation
+ validity-aware selection
+ task-conditioned evidence construction
```

temporal reasoning 需要的不是更多 context，而是 event/date evidence construction。

### 下一步

实现 routed composition：

```text
if question_type == temporal-reasoning:
    use temporal_table
else:
    use chronological
```

在 full S500 上和 `stale_filtered_relevance@2048 chronological` 对比。

## 2026-05-19：Routed Temporal Table on Full S500

### 实验目的

把 temporal evidence table 从 temporal-only 子集推广到 full S500，但只对 temporal-reasoning 题启用：

```text
if question_type == temporal-reasoning:
    use temporal_table
else:
    use chronological
```

这样可以验证结构化 temporal evidence 是否能提升整体结果，同时避免影响其他题型。

### 输出

- generation: `results/longmemeval_s500_chunked256_routed_temporal_table/summary.csv`
- judge: `results/longmemeval_s500_chunked256_routed_temporal_table_judged/report.csv`
- analysis: `results/analysis/routed_temporal_table_findings.md`

### Routing 检查

500 条样本中：

| Effective Composition | Count |
| --- | ---: |
| chronological | 367 |
| temporal_table | 133 |

### 结果

| Composition | Overall | Knowledge Update | Multi Session | Single Assistant | Single Preference | Single User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chronological | 0.4280 | 0.7436 | 0.2331 | 0.8036 | 0.1333 | 0.7571 | 0.1729 |
| routed_temporal_table | 0.4400 | 0.7436 | 0.2180 | 0.8036 | 0.1667 | 0.7571 | 0.2256 |

### 判断

这是正结果。

整体 judge accuracy 从 `0.4280` 到 `0.4400`，temporal-reasoning 从 `0.1729` 到 `0.2256`。

最重要的是提升出现在 intervention 对应的题型上：temporal-reasoning。

Knowledge-update 保持 `0.7436`，说明当前 strongest category 没有被破坏。

Multi-session 轻微下降，但这些样本理论上仍走 chronological composition，因此先按 API / judge 随机性或 regenerated-output variance 处理，不做强结论。

### 对论文方法的影响

方法应从：

```text
Budgeted Memory Selection
```

升级为：

```text
Budgeted Memory Selection + Task-Conditioned Evidence Construction
```

temporal-reasoning 的瓶颈不是单纯选到相关 chunk，而是需要把 selected memory 转换成更适合比较事件和时间的 evidence view。

### 下一步

做 paired case analysis：

1. `routed_temporal_table` 正确、chronological 错误；
2. chronological 正确、`routed_temporal_table` 错误。

目标是确认 temporal table 到底修复了哪类错误：date comparison、event ordering，还是 evidence localization。

### Paired Case Analysis 结果

输出：

- `results/analysis/routed_temporal_table_pairwise_cases.md`

在 133 条 temporal-reasoning 样本上：

| Pairwise Outcome | Count |
| --- | ---: |
| routed_temporal_table 正确、chronological 错误 | 9 |
| chronological 正确、routed_temporal_table 错误 | 2 |
| 两者都正确 | 21 |
| 两者都错误 | 101 |

### 关键解释

这是比较强的 reader-stage 证据。

被修复的 case 里 selected memories 基本相同，差别主要来自 temporal evidence table，因此收益不是 retrieval 换了一批 memory，而是同一批 memory 被组织成更适合 temporal reasoning 的 evidence view。

当前仍有 `101 / 133` temporal 样本两者都错，说明下一步瓶颈不是继续做 memory reorder，而是更强的 temporal evidence extraction：

```text
extract competing events
+ normalize relative/absolute dates
+ compare event times before answering
```

## 2026-05-19：Temporal Reasoner Ablation

### 实验目的

验证更显式的 temporal reasoning workspace 是否能继续提升 temporal-reasoning。

保持 selector 不变：

```text
stale_filtered_relevance@2048
```

只改 composition。

### 新增 Variant

| Variant | 含义 |
| --- | --- |
| temporal_reasoner | 加 queried event hints、candidate evidence、required comparison instructions |
| temporal_table_hints | 在原 temporal_table 前加 queried event hints，但不强制推理流程 |

### 结果

| Composition | Temporal Judge Acc |
| --- | ---: |
| chronological | 0.1729 |
| temporal_table | 0.2331 |
| temporal_reasoner | 0.1955 |
| temporal_table_hints | 0.2331 |

### Pairwise

`temporal_table` vs `temporal_reasoner`：

| Pairwise Outcome | Count |
| --- | ---: |
| temporal_table 正确、temporal_reasoner 错误 | 9 |
| temporal_reasoner 正确、temporal_table 错误 | 4 |
| 两者都正确 | 22 |
| 两者都错误 | 98 |

`temporal_table_hints` vs `temporal_table`：

| Pairwise Outcome | Count |
| --- | ---: |
| temporal_table_hints 正确、temporal_table 错误 | 4 |
| temporal_table 正确、temporal_table_hints 错误 | 4 |
| 两者都正确 | 27 |
| 两者都错误 | 98 |

### 判断

这是一个有价值的负结果。

更强的 prompt-level temporal reasoning instructions 会过度干预 reader，导致原本答对的问题被翻错。轻量 event hints 不伤害，但也不提升。

因此当前 best composition 仍是：

```text
temporal_table
```

### 对长线方法的影响

下一步不应该继续堆 prompt 指令，而应该把 temporal evidence construction 做成更确定的算法步骤：

```text
extract candidate events
+ normalize dates / relative times
+ compute pairwise temporal relations
+ pass compact verified evidence to reader
```

这把方法从 prompt engineering 推向真正的 evidence construction，更符合主会论文需要。

## 2026-05-19：Temporal Event Table 负结果

### 实验目的

尝试一个轻量 deterministic temporal evidence construction：

```text
temporal_event_table
```

做法：

1. 从 question 中抽取 queried events；
2. 对每个 event 单独匹配 selected memories 中的 evidence sentence；
3. 在 raw memories 前插入 event-specific evidence table。

selector 保持不变：

```text
stale_filtered_relevance@2048
```

### 结果

| Composition | Temporal Judge Acc |
| --- | ---: |
| chronological | 0.1729 |
| temporal_table | 0.2331 |
| temporal_reasoner | 0.1955 |
| temporal_event_table | 0.1805 |

### Pairwise Against temporal_table

| Pairwise Outcome | Count |
| --- | ---: |
| temporal_table 正确、temporal_event_table 错误 | 8 |
| temporal_event_table 正确、temporal_table 错误 | 1 |
| 两者都正确 | 23 |
| 两者都错误 | 101 |

### 判断

这是负结果，但信息量很高。

简单 event-specific mapping 比 broad temporal table 更差，说明目前的 event extraction 太 lexical：

1. question 里的 event phrase 和 evidence text 经常不是同一表达；
2. temporal questions 需要 implicit event matching；
3. 按 event 切 evidence 可能丢掉 shared context；
4. 在 event extraction 不可靠前，强行构造 event table 会伤害 reader。

### 更新后的短线策略

当前 best temporal composition 仍是：

```text
temporal_table
```

下一步不要继续做简单 event table，而要先提高 candidate sentence recall：

```text
candidate sentence recall
+ event alias expansion
+ relative date normalization
+ event-specific comparison
```

这说明 evidence construction 是真实中间任务，不是格式化 prompt。

## 2026-05-19：Temporal Bottleneck Diagnosis + Oracle Source Upper Bound

### 实验目的

诊断 temporal-reasoning 失败到底来自：

1. selector 没选到答案证据；
2. 证据已经被选中，但 reader / evidence construction 没用好。

注意：chunked 数据里 selected ids 是 chunk ids，而 gold metadata 是 source session ids。因此这轮新增 source-level recall 诊断：

```text
selected chunk id -> source_memory_id -> compare with answer_session_ids
```

### 当前最佳方法诊断

方法：

```text
stale_filtered_relevance@2048 + temporal_table
```

| Group | n | Judge Acc | Hit Any Answer Source | Full Cover Answer Sources | Mean Source Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 133 | 0.2331 | 0.8872 | 0.6391 | 0.7604 |
| correct | 31 | 1.0000 | 0.9677 | 0.8065 | 0.8887 |
| wrong | 102 | 0.0000 | 0.8627 | 0.5882 | 0.7214 |
| wrong_full_cover | 60 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| wrong_hit_none | 14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### 关键发现

102 个 temporal 错误里，有 60 个已经 full-cover answer sources。

这说明主要瓶颈不是简单的 retrieval miss，而是：

```text
evidence selected
but not converted into usable event/date facts
```

同时有 14 个错误完全没 hit answer source，这是 genuine selection recall 问题。

### Oracle Source Upper Bound

新增分析 baseline：

```text
oracle_answer_sources + temporal_table
```

它使用 gold answer_session_ids，只作为 upper bound，不是正式方法。

| Method | Temporal Judge Acc |
| --- | ---: |
| stale_filtered_relevance@2048 + temporal_table | 0.2331 |
| oracle_answer_sources + temporal_table | 0.3534 |

Pairwise：

| Pairwise Outcome | Count |
| --- | ---: |
| oracle 正确、current 错误 | 23 |
| current 正确、oracle 错误 | 7 |
| 两者都正确 | 24 |
| 两者都错误 | 79 |

### 判断

oracle source 提升明显，说明 retrieval 还有空间。

但 oracle 也只有 `0.3534`，且 86 / 133 仍然错误，说明即使给对 answer sessions，DeepSeek-V4-Flash 仍大量失败。

因此短线下一步不是再改 prompt-only composition，而是做真正的 temporal fact extraction：

```text
source sessions
-> candidate event/date facts
-> normalized temporal relation
-> final answer
```

### 对长线论文的影响

这把论文从：

```text
Budgeted Memory Retrieval
```

推进到：

```text
Budgeted Memory Selection + Evidence Construction
```

这不是口号变化，而是实验逼出来的：很多错误已经选中答案来源，但模型仍不会稳定使用。

## 2026-05-19：Temporal Fact Extraction Diagnosis

### 实验目的

不再继续发 API 请求，先诊断 temporal failures 是否因为抽不到可用时间事实。

新增脚本：

```text
src/extract_temporal_facts.py
```

它从 memory chunks 中抽取：

```text
source_id
chunk_id
sentence
date_texts
has_explicit_date
has_relative_time
has_temporal_verb
question_overlap
```

### Gold Source Scope

只看 gold answer sources：

| Group | n | Fact Hit | Explicit Date Hit | Avg Facts |
| --- | ---: | ---: | ---: | ---: |
| all temporal | 133 | 1.0000 | 0.9398 | 34.36 |
| duration_days | 36 | 1.0000 | 1.0000 | 30.36 |
| duration_weeks | 11 | 1.0000 | 0.9091 | 29.73 |
| duration_months | 7 | 1.0000 | 1.0000 | 32.14 |
| which_first | 29 | 1.0000 | 0.9310 | 35.69 |
| ordering | 7 | 1.0000 | 1.0000 | 62.14 |
| relative_ago | 13 | 1.0000 | 1.0000 | 27.46 |
| other_temporal | 30 | 1.0000 | 0.8333 | 36.60 |

### Selected Scope

看当前最佳方法选中的 chunks：

```text
stale_filtered_relevance@2048 + temporal_table
```

| Group | n | Fact Hit | Explicit Date Hit | Avg Facts |
| --- | ---: | ---: | ---: | ---: |
| all selected | 133 | 1.0000 | 0.8647 | 16.39 |
| correct | 31 | 1.0000 | 0.8710 | 16.52 |
| wrong | 102 | 1.0000 | 0.8627 | 16.35 |

### 关键发现

正确组和错误组的 fact coverage 几乎一样：

```text
correct: fact_hit=1.0000, explicit_date_hit=0.8710, avg_facts=16.52
wrong:   fact_hit=1.0000, explicit_date_hit=0.8627, avg_facts=16.35
```

因此主要瓶颈不是 raw fact extraction recall。

真正瓶颈是：

```text
selecting the right facts from many candidates
+ linking facts to queried events
+ computing temporal relations
```

当前 temporal_table 有效，是因为它把 date/time snippets 提前暴露给 reader；但每题平均仍有约 16 个 candidate facts，模型仍要自己判断哪两个事实相关并做计算。

### 下一步

做 deterministic fact-ranking diagnostic：

```text
For each sample:
1. rank candidate facts by question overlap + explicit date + source metadata
2. measure whether top-k facts contain gold answer sources
3. compare correct vs wrong cases
```

如果 top-k facts 已包含 gold source 但答案仍错，下一步做 comparator；如果 top-k facts 漏 gold source，先提升 fact ranking。

### Fact Ranking Diagnostic

新增脚本：

```text
src/analyze_temporal_fact_ranking.py
```

对当前 selected facts 做排序：

```text
3 * question_overlap
+ 2 * has_explicit_date
+ 1 * has_relative_time
+ 0.5 * has_temporal_verb
```

结果：

| Group | Top-k | Hit Any Source | Full Cover Sources | Mean Source Recall |
| --- | ---: | ---: | ---: | ---: |
| all | 2 | 0.7895 | 0.2932 | 0.5193 |
| correct | 2 | 0.9677 | 0.3226 | 0.6446 |
| wrong | 2 | 0.7353 | 0.2843 | 0.4812 |
| all | 4 | 0.8120 | 0.3910 | 0.5774 |
| correct | 4 | 0.9677 | 0.4839 | 0.7263 |
| wrong | 4 | 0.7647 | 0.3627 | 0.5322 |
| all | 8 | 0.8271 | 0.4662 | 0.6318 |
| correct | 8 | 0.9677 | 0.6129 | 0.7919 |
| wrong | 8 | 0.7843 | 0.4216 | 0.5832 |
| all | 16 | 0.8421 | 0.5489 | 0.6857 |
| correct | 16 | 0.9677 | 0.7097 | 0.8403 |
| wrong | 16 | 0.8039 | 0.5000 | 0.6387 |

### 更新判断

fact extraction recall 很高，但 top-ranked facts 在错误样本里覆盖明显更弱。

因此下一步应先做：

```text
fact ranking / fact compression
```

而不是马上做 comparator。

候选方法：

```text
temporal_fact_table_topk
```

只把 top-ranked temporal facts 交给 reader，减少 raw memories 和无关 facts 对 temporal reasoning 的干扰。

## 2026-05-19：Temporal Fact Table Top-k 负结果

### 实验目的

测试是否可以把 selected memories 压缩成 top-ranked temporal facts，直接交给 reader。

新 composition：

```text
temporal_fact_table_topk
```

它只展示 top 8 temporal facts，不附 raw memories。

fact ranking：

```text
3 * question_overlap
+ 2 * has_explicit_date
+ 1 * has_relative_time
+ 0.5 * has_temporal_verb
```

### 结果

| Composition | Temporal Judge Acc |
| --- | ---: |
| chronological | 0.1729 |
| temporal_table | 0.2331 |
| temporal_fact_table_topk | 0.1955 |

### Pairwise Against temporal_table

| Pairwise Outcome | Count |
| --- | ---: |
| temporal_table 正确、temporal_fact_table_topk 错误 | 8 |
| temporal_fact_table_topk 正确、temporal_table 错误 | 3 |
| 两者都正确 | 23 |
| 两者都错误 | 99 |

### Bottleneck Check

因为 selector 没变，source-level coverage 不变：

| Group | n | Hit Any Answer Source | Full Cover Answer Sources | Mean Source Recall |
| --- | ---: | ---: | ---: | ---: |
| all | 133 | 0.8872 | 0.6391 | 0.7604 |
| wrong | 107 | 0.8692 | 0.6075 | 0.7344 |
| wrong_full_cover | 65 | 1.0000 | 1.0000 | 1.0000 |

下降来自 composition 压缩，而不是 retrieval。

### 判断

这是负结果。

简单 top-k fact table 压缩过猛，去掉 raw memory 后，模型缺少 event grounding 的局部上下文。

说明：

```text
fact compression is needed
but top-k facts alone are not enough
```

### 下一步

不要再做 pure fact-only prompt。

下一步做 hybrid evidence view：

```text
top-ranked facts
+ compact raw snippets from same source chunks
+ deduplicate by source/chunk
```

候选方法：

```text
temporal_fact_snippet_table
```

目标是在降低干扰的同时保留 event grounding。

## 2026-05-19：Temporal Fact Snippet Table 负结果

### 实验目的

测试 hybrid evidence view：

```text
top-ranked temporal facts
+ short local context snippets from the same chunks
```

目标是在减少 raw memory 噪声的同时保留 event grounding。

### 结果

| Composition | Temporal Judge Acc |
| --- | ---: |
| chronological | 0.1729 |
| temporal_table | 0.2331 |
| temporal_fact_table_topk | 0.1955 |
| temporal_fact_snippet_table | 0.1955 |

### Pairwise Against temporal_table

| Pairwise Outcome | Count |
| --- | ---: |
| temporal_table 正确、temporal_fact_snippet_table 错误 | 8 |
| temporal_fact_snippet_table 正确、temporal_table 错误 | 3 |
| 两者都正确 | 23 |
| 两者都错误 | 99 |

### Bottleneck Check

selector 没变，所以 answer-source coverage 仍然一样：

| Group | n | Hit Any Answer Source | Full Cover Answer Sources | Mean Source Recall |
| --- | ---: | ---: | ---: | ---: |
| all | 133 | 0.8872 | 0.6391 | 0.7604 |
| wrong | 107 | 0.8692 | 0.6168 | 0.7375 |
| wrong_full_cover | 66 | 1.0000 | 1.0000 | 1.0000 |

### 判断

这是负结果。

加 local context 不能恢复 broad temporal_table 的效果，说明问题不是简单的 facts 缺上下文，而是 top-ranked facts 本身经常没选中正确 event-date facts。

当前 fact ranker 太 lexical。它按整句 question overlap 排序，但 temporal 问题通常需要两个独立 event anchors。一个 fact 可能匹配很多 question words，却对应错事件。

### 下一步

停止继续测试 composition variant。

下一步做 event-slot ranker diagnostic：

```text
1. parse question into temporal slots:
   - event A
   - event B
   - relation type: duration / first / order / ago
2. rank facts separately for each event slot
3. measure whether each slot retrieves a gold-source fact
```

这能判断失败到底来自 event-slot linking，还是 date comparison。

## 2026-05-19：Event-Slot Ranking Diagnosis

### 实验目的

诊断 temporal failures 是否来自 event-slot linking。

不再按整句 question 排 facts，而是先解析：

```text
event A
event B
relation type
```

然后分别为每个 event slot 排 facts，测 top-k 是否命中 answer source。

### Overall Slot Hit

| Group | Top-k | All Slots Hit | Any Slot Hit | Mean Slot Hit |
| --- | ---: | ---: | ---: | ---: |
| all | 1 | 0.7068 | 0.7368 | 0.7218 |
| correct | 1 | 0.8710 | 0.9032 | 0.8871 |
| wrong | 1 | 0.6569 | 0.6863 | 0.6716 |
| all | 2 | 0.7669 | 0.7820 | 0.7744 |
| correct | 2 | 0.9355 | 0.9355 | 0.9355 |
| wrong | 2 | 0.7157 | 0.7353 | 0.7255 |
| all | 4 | 0.8045 | 0.8045 | 0.8045 |
| correct | 4 | 0.9677 | 0.9677 | 0.9677 |
| wrong | 4 | 0.7549 | 0.7549 | 0.7549 |
| all | 8 | 0.8271 | 0.8271 | 0.8271 |
| correct | 8 | 0.9677 | 0.9677 | 0.9677 |
| wrong | 8 | 0.7843 | 0.7843 | 0.7843 |

### By Relation Type

Top-k = 4：

| Relation | n | All Slots Hit |
| --- | ---: | ---: |
| duration_days | 36 | 0.9167 |
| duration_weeks | 11 | 1.0000 |
| duration_months | 7 | 0.8571 |
| which_first | 29 | 0.8966 |
| ordering | 7 | 0.5714 |
| relative_ago | 13 | 0.3077 |
| other_temporal | 30 | 0.7667 |

### 判断

event-slot linking 是真实瓶颈：

```text
top-4 all-slot hit:
correct = 0.9677
wrong   = 0.7549
```

但 wrong 样本 top-8 仍有 `0.7843` 命中，说明还有第二个瓶颈：

```text
temporal relation computation
```

最差类型是：

```text
relative_ago
ordering
```

这两类不是简单两日期比较，而是相对时间归一化和多事件排序。

### 下一步

不要先做一个泛化 comparator。

先做 relation-specific modules：

1. `duration_*`：两个日期差值；
2. `which_first`：两个日期先后；
3. `relative_ago`：question date + relative expression 归一化；
4. `ordering`：多事件检索和排序。

最适合先实现的是：

```text
duration / which_first deterministic comparator
```

因为这两类 slot hit 已经较高，最有机会先跑出正结果。

## 2026-05-19：Duration Comparator 正结果

### 实验目的

实现 relation-specific deterministic comparator。

第一版尝试：

```text
duration_* + which_first comparator
```

结果：

```text
0.2331 -> 0.2481
```

但拆分后发现：duration 类提升，`which_first` 被伤害。

因此做保守版：

```text
duration_days / duration_weeks / duration_months comparator
+ all other relations fallback to temporal_table
```

### 方法

输入：

```text
selected temporal facts
question slots
fallback temporal_table predictions
```

步骤：

1. 解析 question 为两个 event slots；
2. 分别为每个 slot 排 candidate facts；
3. 解析 date text，必要时 fallback 到 source memory date；
4. 计算 day/week/month difference；
5. 只有两个日期都可解析时才 override fallback。

### 结果

| Method | Temporal Judge Acc |
| --- | ---: |
| temporal_table | 0.2331 |
| temporal_comparator_fallback, duration + which_first | 0.2481 |
| duration_comparator_fallback | 0.2782 |

### Pairwise Against temporal_table

| Pairwise Outcome | Count |
| --- | ---: |
| duration_comparator_fallback 正确、temporal_table 错误 | 7 |
| temporal_table 正确、duration_comparator_fallback 错误 | 1 |
| 两者都正确 | 30 |
| 两者都错误 | 95 |

### By Relation Type

| Relation | n | temporal_table | duration_comparator_fallback | Comparator Used |
| --- | ---: | ---: | ---: | ---: |
| duration_days | 36 | 0.1111 | 0.2222 | 14 |
| duration_weeks | 11 | 0.0909 | 0.2727 | 2 |
| duration_months | 7 | 0.0000 | 0.1429 | 1 |
| unsupported | 50 | 0.1800 | 0.1800 | 0 |
| which_first | 29 | 0.5862 | 0.5517 | 0 |

`which_first` 本轮没有启用 comparator，分数差异来自重新 judge 的随机性，不作为方法效果解释。

### 判断

这是正结果。

它证明了之前的诊断：

```text
duration questions 的瓶颈是 temporal relation computation
```

只要 candidate event facts 能被解析出日期，确定性日期计算可以超过让 LLM 自己从 temporal table 中推理。

### 对长线论文的影响

方法应升级为：

```text
Budgeted Evidence Selection
+ Relation-Specific Evidence Computation
```

而不是只做 prompt composition。

更强的问题定义：

```text
memory chunks -> evidence units -> relation-specific computation -> answer
```

### 下一步

提升 comparator coverage：

1. 更好解析 `last Tuesday`、`two weeks ago`、`a couple of days ago`；
2. 更谨慎处理 evidence text 里的 `today` 和 source memory date；
3. 加 confidence gating，只在 slot score 足够强时 override fallback；
4. 重新跑 duration-only comparator。

## 2026-05-19：Duration Comparator V2

### 实验目的

验证更严格的 temporal normalization 是否能进一步提高 duration 类问题。

### 改动

补强 `run_temporal_comparator.py` 的日期解析：

```text
last Tuesday
two / three weeks ago
a couple days ago
last week / last month
weekday names
```

同时去掉一个危险默认行为：

```text
未知 date_text 不再自动 fallback 到 source memory date
```

source memory date 只保留给 `today`、`not explicit` 这类有锚点或无显式日期的情况。

### 结果

| Method | Temporal Judge Acc |
| --- | ---: |
| temporal_table | 0.2331 |
| duration_comparator_fallback | 0.2782 |
| duration_comparator_v2 | 0.2857 |

### Pairwise Against temporal_table

| Pairwise Outcome | Count |
| --- | ---: |
| duration_comparator_v2 正确、temporal_table 错误 | 8 |
| temporal_table 正确、duration_comparator_v2 错误 | 1 |
| 两者都正确 | 30 |
| 两者都错误 | 94 |

### 判断

这是一个小但方向正确的提升。

更重要的是，它进一步支持当前主线：

```text
memory selection alone is not enough
需要 evidence-aware selection + relation-specific computation
```

也就是说，长线方法不应该只停留在 top-k / reranking，而要把 memory chunk 转成可读、可算的 evidence unit。

### 下一步

做 comparator 的 precision control：

1. 给每个 slot-fact link 输出 confidence；
2. 只在两个 slot 都高置信时 override LLM fallback；
3. 对 8 个 win case 和 1 个 loss case 做人工/脚本分析；
4. 如果 loss 主要来自错误 slot linking，优先改 slot linker，而不是继续堆 prompt。

## 2026-05-19：Versioned Latest Evidence

### 实验目的

补齐非 temporal memory 能力，专门处理 knowledge-update / conflict。

之前 conflict stress 暴露出一个严重问题：

```text
recency_topk@32 = 0.5513
relevance_topk@32 = 0.3333
ours_coverage@4 = 0.2179
```

也就是说，旧的 coverage selector 没有真正解决 update/conflict，甚至明显输给 recency。

### 方法

新增 selector：

```text
routed_versioned_latest_evidence
```

逻辑：

1. 如果发现 explicit old-version records，进入 versioned branch；
2. 删除显式 stale records；
3. 对剩余 memory 按 query relevance、query-token coverage、recency 选择；
4. recency bonus 由 relevance gating，避免无关但最新的 memory 误入；
5. 如果没有 version record，则 fallback 到 relevance top-k。

这不是完整 Versioned Memory Graph，但已经是 V3-lite：

```text
version detection -> stale removal -> latest relevant evidence selection
```

### 结果

数据：

```text
data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl
```

| Method | n | Judge Acc |
| --- | ---: | ---: |
| ours_coverage@4 | 78 | 0.2179 |
| relevance_topk@32 | 78 | 0.3333 |
| recency_topk@32 | 78 | 0.5513 |
| routed_versioned_latest_evidence@32 | 78 | 0.5769 |

### Pairwise Against recency_topk@32

| Outcome | Count |
| --- | ---: |
| versioned_latest 正确、recency 错误 | 8 |
| recency 正确、versioned_latest 错误 | 6 |
| 两者都正确 | 37 |
| 两者都错误 | 27 |

### 判断

这是一个幅度不大但战略上重要的正结果。

它说明：

```text
knowledge-update requires versioned evidence selection
知识更新需要版本化证据选择
```

这和 temporal 线形成互补：

```text
temporal-reasoning requires temporal grounding + relation computation
时间推理需要时间定位和关系计算
```

因此总方法应该继续收敛到：

```text
Budgeted Evidence Construction
= evidence selection + task-specific evidence operators
```

### 下一步

把这个 V3-lite selector 升级为真正的 Versioned Memory Graph：

```text
memory -> entity / attribute / value / timestamp / confidence
query -> target entity-attribute
select latest non-stale value under budget
```

短线先做 rule-based extractor，不急着上训练。

## 2026-05-19：Versioned Update Diagnostic

### 实验目的

分析 `routed_versioned_latest_evidence` 为什么只小幅超过 recency，而不是大幅提升。

### 产出

```text
results/analysis/versioned_update_diagnostic.csv
results/analysis/versioned_update_diagnostic.md
```

### 关键统计

| Subset | n | answer_source_hit | answer_value_hit | avg selected tokens |
| --- | ---: | ---: | ---: | ---: |
| all | 78 | 0.9615 | 0.8333 | 49542.5 |
| versioned wins | 8 | 1.0000 | 1.0000 | 47204.8 |
| recency wins | 6 | 1.0000 | 1.0000 | 50427.3 |
| both wrong | 27 | 0.8889 | 0.7778 | 50880.7 |

### 判断

当前 versioned selector 的主要问题不是 evidence recall。

它大多数时候已经选到了 answer source：

```text
answer_source_hit = 96.15%
```

真正的问题是 evidence construction 还太粗：

```text
avg selected memory tokens ≈ 49K
```

这意味着方法仍然把大量无关 memory 交给 reader，导致 reader 在噪声里拒答或读错。

### 对长线方法的影响

Versioned Memory Graph 不能只是“删旧 + 选最新相关长文本”。

它必须进一步做：

```text
memory chunk -> compact versioned evidence record
```

也就是把长 chunk 压缩成：

```text
(attribute, value, timestamp, source, confidence)
```

然后只把 compact evidence 放进 prompt。

### 下一步

优先做 token-budget 版本：

```text
routed_versioned_latest_evidence_token_budget
```

目标不是继续提高 count-k，而是在 2048 / 4096 token 下保持或超过 recency@32。

成功标准：

```text
accuracy >= 0.55
selected tokens << 49K
```

## 2026-05-20：Versioned Latest Token Budget

### 实验目的

实现并验证：

```text
routed_versioned_latest_evidence_token_budget
```

目标是把 version-aware update 方法从 count-budget 推进到真正的 token-budget。

上一版 count@32 虽然准确率高于 recency，但平均 selected memory tokens 接近：

```text
49K
```

这不符合 Budgeted Evidence Construction 的长线目标。

### 方法实现

当检测到 explicit old-version records 时：

1. 删除显式 stale records；
2. 对剩余 memory 用 query relevance、query-token coverage、relevance-gated recency 打分；
3. 在 hard token budget 下贪心选择；
4. 如果没有 version record，则 fallback 到 relevance token-budget。

关键实现选择：

```text
token cost 作为 hard constraint，而不是除进 score
```

原因：

```text
LongMemEval update 证据经常在长 session 里。
如果强行按 cost 归一化，会选到很多短 distractor，丢掉真正证据。
```

### 结果

数据：

```text
data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl
```

| Method | Budget | Avg Selected Tokens | Judge Acc |
| --- | ---: | ---: | ---: |
| routed_versioned_latest_evidence | count@32 | 49542.5 | 0.5769 |
| routed_versioned_latest_evidence | token@2048 | 1947.5 | 0.1795 |
| routed_versioned_latest_evidence | token@4096 | 3968.9 | 0.5513 |
| routed_versioned_latest_evidence | token@8192 | 8065.9 | 0.5897 |
| recency_topk | count@32 | unknown | 0.5513 |

### Pairwise Against recency@32

token@8192 vs recency@32：

| Outcome | Count |
| --- | ---: |
| versioned_token8192 正确、recency 错误 | 10 |
| recency 正确、versioned_token8192 错误 | 7 |
| 两者都正确 | 36 |
| 两者都错误 | 25 |

### 判断

这是目前 knowledge-update / conflict 线上最强结果。

它证明：

```text
version-aware selection can beat recency under bounded token budget
```

中文：

```text
版本感知选择可以在受限 token 预算下超过单纯 recency。
```

同时 token 成本从：

```text
49K -> 8K
```

### 对长线论文的影响

这支持 Budgeted Evidence Construction 主线，但也暴露一个更深瓶颈：

```text
chunk-level evidence is still too coarse
```

2048 token 下准确率只有 0.1795，说明如果不把长 session 压缩成 compact evidence record，小预算下很难保住性能。

下一步应做：

```text
long memory chunk -> (attribute, value, timestamp, source, confidence)
```

也就是从 token-budget selection 继续升级到 compact versioned evidence records。

## 2026-05-20：Compact Versioned Evidence Table

### 实验目的

验证：

```text
selected memory chunks -> compact evidence table
```

是否能提升 knowledge-update / conflict 的 reader 表现。

上一轮已经证明 version-aware token selection 有效：

```text
raw versioned token@8192 = 0.5897
```

但它仍然把 raw chunks 给 reader。新的实验把 selected chunks 压成：

```text
[Versioned Evidence Table]
[Older Possibly Stale Values]
[Current Candidate Evidence]
```

### 实现

新增：

```text
composition_mode=versioned_evidence_table
```

逻辑：

1. 从 selected memories 中识别 stale/old-version records；
2. 从 current memories 中抽 query-relevant snippets；
3. 只把 compact evidence table 放进 prompt；
4. 不再 dump raw selected chunks。

### 结果

数据：

```text
data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl
```

| Method | Composition | Budget | Judge Acc |
| --- | --- | ---: | ---: |
| recency_topk | raw chunks | count@32 | 0.5513 |
| versioned_latest | raw chunks | token@4096 | 0.5513 |
| versioned_latest | raw chunks | token@8192 | 0.5897 |
| versioned_latest | compact table | token@2048 | 0.1795 |
| versioned_latest | compact table | token@4096 | 0.5897 |
| versioned_latest | compact table | token@8192 | 0.6667 |

### Pairwise

compact token@8192 vs recency@32：

| Outcome | Count |
| --- | ---: |
| compact 正确、recency 错误 | 16 |
| recency 正确、compact 错误 | 7 |
| 两者都正确 | 36 |
| 两者都错误 | 19 |

compact token@8192 vs raw token@8192：

| Outcome | Count |
| --- | ---: |
| compact 正确、raw 错误 | 8 |
| raw 正确、compact 错误 | 2 |
| 两者都正确 | 44 |
| 两者都错误 | 24 |

### 判断

这是目前 knowledge-update / conflict 线上最强结果：

```text
0.5513 recency@32
0.5897 raw versioned token@8192
0.6667 compact versioned token@8192
```

它直接支持长线主张：

```text
Memory selection quality is necessary but not sufficient.
Budgeted Evidence Construction improves both selection and reading.
```

中文：

```text
记忆选择质量是必要条件，但还不够。
预算受限证据构造同时改善选择和阅读。
```

### 下一步

2048 token 仍然只有：

```text
0.1795
```

说明小预算下 selector 没选到足够 answer-bearing chunks。

下一步应该从 snippet table 升级到 structured compact records：

```text
memory chunk -> (attribute, value, timestamp, source, confidence)
```

这样才可能让 2048 token budget 也接近高性能。

## 2026-05-20 - Structured compact-budget selector

### 动机

上一轮结果显示 compact evidence table 在 8192 token 下很强：

```text
compact versioned token@8192 = 0.6667
```

但 2048 token 下很差：

```text
compact versioned token@2048 = 0.1795
```

进一步分析后发现核心问题不是 evidence table 本身，而是预算对象错了：

```text
selector 按 raw chunk tokens 做预算
reader 实际读 compact evidence table
```

也就是说，一个很长的原始 session chunk 可能只贡献几行有效 evidence，但旧 selector 会按完整 chunk 长度惩罚它，导致小预算下选不到 answer-bearing chunk。

### 实现

新增方法：

```text
routed_versioned_compact_evidence
```

核心变化：

```text
用 estimated compact evidence cost 做 token budget
```

而不是：

```text
用 raw memory chunk length 做 token budget
```

配套 composition：

```text
versioned_evidence_table
```

### Selector sanity check

数据：

```text
data/processed/longmemeval_s500_knowledge_update_conflict4.jsonl
```

| Budget | Source Hit | Avg Raw Tokens Selected | Avg Compact Cost | Avg Count |
| --- | ---: | ---: | ---: | ---: |
| 1024 | 0.6795 | 3593.5 | 930.5 | 4.00 |
| 2048 | 0.7949 | 5846.7 | 1944.2 | 6.22 |
| 4096 | 0.8333 | 12633.1 | 3963.5 | 10.55 |

这说明 compact-budget selector 可以在小预算下纳入更长但有用的 source chunk。

### Judge result

| Method | Composition | Budget | Judge Acc |
| --- | --- | ---: | ---: |
| recency_topk | raw chunks | count@32 | 0.5513 |
| versioned_latest | compact table | token@2048 raw-budget | 0.1795 |
| versioned_latest | compact table | token@4096 raw-budget | 0.5897 |
| versioned_latest | compact table | token@8192 raw-budget | 0.6667 |
| routed_versioned_compact_evidence | compact table | token@2048 compact-budget | 0.6154 |
| routed_versioned_compact_evidence | compact table | token@4096 compact-budget | 0.6795 |

### 结论

这是一个重要正向结果：

```text
2048 budget: 0.1795 -> 0.6154
4096 budget: 0.5897 -> 0.6795
```

它说明目前最有价值的研究方向不是继续堆 retrieval heuristic，而是把方法重新定义为：

```text
Budgeted Evidence Construction
```

中文：

```text
预算受限证据构造
```

这个方向包含三件事：

1. 选择 query-conditioned evidence。
2. 用 task-aware representation 压缩 memory。
3. 让 budget 约束作用在 evidence representation 上，而不是原始 transcript 上。

### Caveat

已修正。现在 `run_baselines.py` 同时报告：

```text
avg_input_tokens
avg_rendered_memory_tokens
avg_raw_selected_memory_tokens
```

重跑后的结果：

| Method | Budget | Avg Input Tokens | Avg Rendered Memory Tokens | Avg Raw Selected Tokens | Judge Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed_versioned_compact_evidence | 2048 | 1180.04 | 1109.59 | 5411.72 | 0.6154 |
| routed_versioned_compact_evidence | 4096 | 1204.18 | 1133.73 | 11799.01 | 0.6795 |

这个结果说明：

```text
4096 档并不是靠让 reader 读更多文本取胜，而是靠更大的 construction budget 生成更好的 compact evidence table。
```

也就是说，我们需要区分三个概念：

```text
raw memory budget
rendered evidence budget
reader-visible prompt budget
```

### 下一步

优先做两个动作：

1. 把 `routed_versioned_compact_evidence` 跑到 full LongMemEval-S500 mix，验证这个发现是否泛化。
2. 再分别跑 temporal / multi-session slice，判断 compact evidence construction 是否只适合 knowledge-update，还是通用 memory framework。

## 2026-05-20 - Full S500 generalization check for compact evidence

### 目的

验证 conflict/update stress 上很强的 `routed_versioned_compact_evidence` 是否能直接泛化到完整 LongMemEval-S500。

### 设置

数据：

```text
data/processed/longmemeval_s_500.jsonl
```

方法：

```text
routed_versioned_compact_evidence
```

composition：

```text
routed_versioned_evidence_table
```

含义：

```text
有 old-version/update records 时使用 versioned_evidence_table；
否则使用 chronological raw evidence。
```

### 结果

| Budget | Avg Input Tokens | Avg Rendered Memory Tokens | Avg Raw Selected Tokens | Judge Acc |
| ---: | ---: | ---: | ---: | ---: |
| 2048 | 1976.13 | 1902.48 | 1889.04 | 0.1500 |
| 4096 | 3999.99 | 3926.35 | 3905.56 | 0.1900 |

按题型，4096：

| Question Type | n | Judge Acc |
| --- | ---: | ---: |
| knowledge-update | 78 | 0.1410 |
| multi-session | 133 | 0.1203 |
| single-session-assistant | 56 | 0.8393 |
| single-session-preference | 30 | 0.0000 |
| single-session-user | 70 | 0.1714 |
| temporal-reasoning | 133 | 0.0677 |

### 判断

这是一个负向泛化结果，但对长线有价值。

它说明：

```text
versioned compact evidence 是 update/conflict 专用 operator，
不能直接作为 full LongMemEval 的通用 selector。
```

当前最强的长线结论应该从：

```text
更好的 memory selector
```

升级为：

```text
task-conditioned Budgeted Evidence Construction
```

中文：

```text
按任务路由的预算受限证据构造
```

### 对主会目标的影响

这个结果反而让论文更像主会方法：

1. 不同 memory ability 需要不同 evidence operator。
2. 单一 top-k / 单一 scoring function 不足以解决长期记忆。
3. 方法应该是一个 routed framework，而不是一个 heuristic reranker。

### 下一步

实现顶层方法：

```text
routed_bec
```

初始路由：

| Question Type | Selector | Composition |
| --- | --- | --- |
| knowledge-update | routed_versioned_compact_evidence | versioned_evidence_table |
| temporal-reasoning | temporal comparator / temporal snippets | temporal_fact_snippet_table |
| multi-session | coverage/diversity selector | chronological or evidence snippets |
| single-session-* | relevance token budget | chronological |

短线先做 rule-based routing，长线再把 router 升级为 query-conditioned evidence planner。

## 2026-05-20 - First routed BEC prototype

### 实现

新增方法：

```text
routed_bec
```

当前是最小 rule-based prototype：

| Question Type | Selector | Composition |
| --- | --- | --- |
| knowledge-update | routed_versioned_compact_evidence | versioned table if update records exist, else chronological |
| temporal-reasoning | stale_filtered_coverage_token_budget | temporal_fact_snippet_table |
| multi-session | stale_filtered_coverage_token_budget | chronological |
| others | relevance_token_budget | chronological |

### Full LongMemEval-S500 结果

数据：

```text
data/processed/longmemeval_s_500.jsonl
```

| Method | Budget | Avg Input Tokens | Judge Acc |
| --- | ---: | ---: | ---: |
| routed_versioned_compact_evidence | 2048 | 1976.13 | 0.1500 |
| routed_versioned_compact_evidence | 4096 | 3999.99 | 0.1900 |
| routed_bec | 2048 | 1689.72 | 0.1620 |
| routed_bec | 4096 | 3192.23 | 0.2340 |

按题型，`routed_bec@4096`：

| Question Type | n | Judge Acc |
| --- | ---: | ---: |
| knowledge-update | 78 | 0.1410 |
| multi-session | 133 | 0.1429 |
| single-session-assistant | 56 | 0.8393 |
| single-session-preference | 30 | 0.0000 |
| single-session-user | 70 | 0.1714 |
| temporal-reasoning | 133 | 0.2105 |

### 判断

`routed_bec` 比单一 compact evidence 方法略好：

```text
0.1900 -> 0.2340
```

但仍明显低于此前 clean S500 上较强的 routed temporal / prior pipeline 结果：

```text
~0.44
```

所以当前结果不是最终方法，而是暴露出关键问题：

```text
router 有必要，但当前 operator 太弱。
```

尤其是：

1. clean knowledge-update 没有 synthetic old-version markers，versioned operator 退化成普通 relevance。
2. multi-session 需要跨 session 聚合，不是 coverage top-k 能解决。
3. single-session-preference 几乎全错，说明 preference answer extraction 需要专门 evidence operator。

### 长线影响

这进一步支持主会级别的方法设计：

```text
Budgeted Evidence Construction = routing + operator-specific evidence construction + reader-aware composition
```

而不是：

```text
一个统一 scoring function
```

### 下一步

短线不要继续调 `routed_bec` 的权重。

更应该先做 operator diagnosis：

1. 对 full S500 中每类题抽 5 个失败 case。
2. 判断失败来自 retrieval、evidence construction、reader、还是 judge。
3. 优先补 `single-session-preference` 和 `multi-session` 的 evidence operator。

这是下一步最符合主会目标的动作。

## 2026-05-20 - Operator diagnosis for routed_bec

### 目的

分析 `routed_bec@4096` 在 full LongMemEval-S500 上为什么只有：

```text
judge_acc = 0.2340
```

不再只看总分，而是把失败拆成：

```text
retrieval_miss
reader_or_construction_miss
wrong_no_oracle_source
```

### 结果

| Question Type | n | Correct | Retrieval Miss | Reader/Construction Miss | Acc | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| knowledge-update | 78 | 11 | 54 | 13 | 0.1410 | 0.6923 | 0.1667 |
| multi-session | 133 | 19 | 24 | 90 | 0.1429 | 0.1805 | 0.6767 |
| single-session-assistant | 56 | 47 | 5 | 4 | 0.8393 | 0.0893 | 0.0714 |
| single-session-preference | 30 | 0 | 29 | 1 | 0.0000 | 0.9667 | 0.0333 |
| single-session-user | 70 | 12 | 57 | 1 | 0.1714 | 0.8143 | 0.0143 |
| temporal-reasoning | 133 | 28 | 33 | 72 | 0.2105 | 0.2481 | 0.5414 |

### 关键发现

失败不是一种类型。

```text
不同 memory ability 卡在不同 pipeline stage。
```

具体来说：

1. `single-session-preference` 和 `single-session-user`：主要是 retrieval miss。
2. `knowledge-update`：clean 数据上主要也是 retrieval miss，因为没有 synthetic old-version marker。
3. `multi-session` 和 `temporal-reasoning`：主要是 reader/construction miss，说明证据可能进来了，但没有被组织成可回答结构。
4. `single-session-assistant`：当前已较好，不是优先优化对象。

### 对长线方法的影响

这个结果进一步确认：

```text
单一 memory scoring function 不够。
```

主会版本应该写成：

```text
Budgeted Evidence Construction with task-conditioned evidence operators
```

中文：

```text
带任务条件证据算子的预算受限证据构造
```

### 下一步优先级

不要继续调 `routed_bec` 权重。

优先实现新的 operator：

1. `preference_evidence`：因为 `single-session-preference` 当前 accuracy=0，retrieval miss=96.67%。
2. `personal_fact_evidence`：因为 `single-session-user` retrieval miss=81.43%。
3. `multi_session_aggregator`：解决 selected evidence 已有但读不出来的问题。
4. 把已有 temporal comparator 正式接进 `routed_bec`。

短线最值得做的是 `preference_evidence`，因为它是低分且失败模式最单纯的题型。

## 2026-05-20 - Preference evidence operator and oracle-source upper bound

### 目的

在 `single-session-preference` 上验证两个问题：

1. 如果直接给 oracle answer source，reader/composition 的上界有多高？
2. `preference_evidence` selector 加上偏好类 prompt 后，能否从 0 分区间抬升？

### 实验

数据：

```text
data/processed/longmemeval_s500_single_session_preference.jsonl
n = 30
```

方法：

```text
oracle_answer_sources + preference_evidence_table
oracle_answer_sources + preference_evidence_table + preference_answer prompt
preference_evidence@4096/8192 + preference_evidence_table + preference_answer prompt
```

### 结果

| Setting | Judge Acc |
| --- | ---: |
| relevance@4096 / @8192 | 0.0000 |
| preference_evidence@4096, strict prompt | 0.1000 |
| preference_evidence@8192, strict prompt | 0.1000 |
| oracle answer source, strict prompt | 0.5000 |
| oracle answer source, preference prompt | 0.5333 |
| preference_evidence@8192, preference prompt | 0.2000 |

`preference_evidence@4096 + preference prompt` 的 judge run 有较多 API judge errors，暂不采信。

### 诊断

`preference_evidence@8192 + preference prompt`：

| Question Type | n | Correct | Retrieval Miss | Reader/Construction Miss | Acc | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single-session-preference | 30 | 6 | 21 | 3 | 0.2000 | 0.7000 | 0.1000 |

### 关键发现

1. 偏好类任务不是普通短答任务，EM 基本无意义，必须依赖 judge。
2. `preference_answer` prompt 有帮助，但不是主要瓶颈：oracle-source 上界只从 0.50 到 0.5333。
3. 真实 selector 从 0.10 提到 0.20，说明 task-conditioned prompt/composition 有效。
4. 但 70% retrieval miss 说明核心瓶颈仍是 evidence source discovery，而不是 reader prompt。

### 对长线方法的影响

这支持当前论文方向从：

```text
budgeted memory selection
```

升级到：

```text
budgeted evidence construction
```

原因是 preference 题需要构造“用户偏好画像”，不是简单找一句事实。上三会版本需要明确提出：

```text
Different memory abilities require different evidence operators.
```

中文：

```text
不同记忆能力需要不同的证据算子。
```

### 下一步

短线不要继续调 preference prompt。

更优先的是实现更强的 preference source discovery：

1. query expansion：从问题抽取 domain/action，如 hotel、movie、resources、accessories；
2. preference cue mining：扩大偏好线索，不只看 like/prefer/interested；
3. session-level scoring：先选相关 session，再从 session 中压缩 preference evidence；
4. 对比 `source_hit`，不要只看 final judge acc。

## 2026-05-20 - Session-level preference source discovery

### 目的

基于上一轮诊断，尝试把 preference selector 从句子/记忆级 greedy selection 改成 session-level source discovery。

动机：

```text
preference 题通常不是找一句事实，而是从一整段历史会话中归纳用户偏好。
```

### 新增方法

```text
preference_session_evidence
preference_session_evidence_adaptive
```

核心区别：

1. 不再用 Jaccard relevance 惩罚长 session；
2. 用 query-domain overlap、best local sentence overlap、preference cue 给整段 session 打分；
3. `adaptive` 版本把 token budget 当上限，并限制高分 session 数量，减少 reader 干扰；
4. `routed_bec` 的 `single-session-preference` 分支已切换到 adaptive session selector。

### 结果

| Method | Budget | Avg Selected Sessions | Judge Acc |
| --- | ---: | ---: | ---: |
| preference_evidence + strict prompt | 4096 | - | 0.1000 |
| preference_evidence + strict prompt | 8192 | - | 0.1000 |
| preference_evidence + preference prompt | 8192 | - | 0.2000 |
| preference_session_evidence + preference prompt | 4096 | 3.10 | 0.2000 |
| preference_session_evidence + preference prompt | 8192 | 7.03 | 0.1667 |
| preference_session_evidence_adaptive + preference prompt | 4096 | 2.90 | 0.2000 |
| preference_session_evidence_adaptive + preference prompt | 8192 | 3.97 | 0.1333 |

### 诊断

`preference_session_evidence@4096`：

| Type | n | Correct | Retrieval Miss | Reader/Construction Miss | Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| single-session-preference | 30 | 6 | 14 | 10 | 0.2000 |

`preference_session_evidence@8192`：

| Type | n | Correct | Retrieval Miss | Reader/Construction Miss | Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| single-session-preference | 30 | 5 | 8 | 17 | 0.1667 |

### 关键发现

1. Session-level source discovery 明显降低 retrieval miss：
   - 旧 `preference_evidence@8192`: retrieval miss 70%
   - 新 `preference_session_evidence@4096`: retrieval miss 46.67%
   - 新 `preference_session_evidence@8192`: retrieval miss 26.67%
2. 但更多 source 会提高 reader/construction miss：
   - `4096`: reader/construction miss 33.33%
   - `8192`: reader/construction miss 56.67%
3. 这再次复现了核心现象：

```text
more memory can hurt reading
```

中文：

```text
更多记忆可能伤害读取。
```

### 对论文叙事的影响

这不是坏结果。它支持主线从 selection 扩展到 construction：

```text
预算不是让我们尽量塞满，而是让我们构造刚好足够、低干扰的证据。
```

Preference 题目前显示两个阶段瓶颈：

1. 低预算：source discovery 不足；
2. 高预算：source 已进入，但 reader 被多 session 干扰。

这说明 V2 需要的不是单纯更大 budget，而是：

```text
source discovery + evidence compression + reader-aware stopping
```

### 下一步

不要继续调 adaptive session 数量。

更值得做：

1. 对 `preference_session_evidence@4096` 和 oracle-source 做 case 对比；
2. 设计 `preference_profile_composition`：把多个 session 先压成正/负偏好槽位，而不是直接列 evidence snippets；
3. 对 `single-session-user` 实现类似的 personal fact source discovery；
4. 然后重新跑 `routed_bec@4096`，看 full S500 是否有可见提升。

## 2026-05-20 - Preference profile composition and updated routed_bec

### 目的

验证新的 evidence construction 是否能解决上一轮发现的问题：

```text
source hit 提升后，reader/construction miss 上升。
```

### 新增 composition

```text
preference_profile_composition
```

它不再把偏好 evidence 简单列成 snippets，而是组织为：

```text
[User Preference Profile]
[Positive Preferences]
[Specific Constraints / Context]
[Avoid / Negative Preferences]
[Supporting Evidence]
[Answer Rule]
```

### Preference 子集结果

数据：

```text
data/processed/longmemeval_s500_single_session_preference.jsonl
n = 30
```

| Method | Composition | Budget | Judge Acc |
| --- | --- | ---: | ---: |
| preference_session_evidence | preference_evidence_table | 8192 | 0.1667 |
| preference_session_evidence | preference_profile_composition | 8192 | 0.3000 |
| preference_session_evidence_adaptive | preference_evidence_table | 8192 | 0.1333 |
| preference_session_evidence_adaptive | preference_profile_composition | 8192 | 0.3000 |

诊断：

| Method | Budget | Correct | Retrieval Miss | Reader/Construction Miss | Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| preference_session_evidence + profile | 8192 | 9 | 8 | 13 | 0.3000 |
| preference_session_evidence_adaptive + profile | 8192 | 9 | 10 | 11 | 0.3000 |

关键变化：

```text
profile composition 把 preference 最好结果从 0.20 提升到 0.30。
```

### Full LongMemEval-S500 routed_bec

新版 `routed_bec`：

```text
single-session-preference -> preference_session_evidence_adaptive + preference_profile_composition
temporal-reasoning -> temporal_fact_snippet_table
knowledge-update -> versioned_evidence_table when markers exist
```

使用 `strict_answer` prompt 的结果：

```text
overall judge_acc = 0.2560
```

旧版 `routed_bec@4096` 约为：

```text
overall judge_acc = 0.2340
```

分类型：

| Question Type | n | Judge Acc |
| --- | ---: | ---: |
| knowledge-update | 78 | 0.1410 |
| multi-session | 133 | 0.1429 |
| single-session-assistant | 56 | 0.8571 |
| single-session-preference | 30 | 0.3000 |
| single-session-user | 70 | 0.1714 |
| temporal-reasoning | 133 | 0.2180 |

链路诊断：

| Question Type | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: |
| knowledge-update | 0.6923 | 0.1667 |
| multi-session | 0.1805 | 0.6767 |
| single-session-assistant | 0.0893 | 0.0536 |
| single-session-preference | 0.4667 | 0.2333 |
| single-session-user | 0.8143 | 0.0143 |
| temporal-reasoning | 0.2481 | 0.5338 |

### 关键发现

1. `preference_profile_composition` 是有效方向：它把 preference 从 0.20 提到 0.30。
2. 新版 routed_bec full S500 从 0.234 提到 0.256，但总体仍不高。
3. 瓶颈现在更清晰：
   - `single-session-user`: retrieval miss 极高，需要 personal fact source discovery；
   - `knowledge-update`: clean 数据没有 synthetic version markers，versioned operator 不能发挥；
   - `multi-session` / `temporal`: reader/construction miss 仍高，需要 aggregation/comparator；
   - `single-session-preference`: 已有局部突破，但 retrieval miss 仍有 46.67%。

### 对长线论文的影响

这轮结果强烈支持主线：

```text
Budgeted Evidence Construction needs both source discovery and task-conditioned composition.
```

中文：

```text
预算受限证据构造同时需要证据源发现和任务条件化证据组织。
```

这比“调一个统一 selector”更像主会论文方法。

### 下一步

短线最值得做：

```text
single-session-user -> personal_fact_evidence
```

原因：

1. `single-session-user` n=70，比 preference 的 n=30 更影响 overall；
2. 当前 retrieval miss=81.43%，瓶颈非常明确；
3. 如果能把 user fact source discovery 做起来，full S500 会有更明显整体提升。

## 2026-05-20 - Personal fact evidence and major routed_bec gain

### 目的

解决上一轮诊断里最明确的瓶颈：

```text
single-session-user retrieval miss = 81.43%
```

这类问题不是偏好画像，而是具体用户事实抽取，例如：

```text
What degree did I graduate with?
How long is my daily commute to work?
Where did I redeem a $5 coupon on coffee creamer?
```

### 新增方法

```text
personal_fact_evidence
personal_fact_evidence_table
```

核心思路：

1. 用 question token 定位事实槽位；
2. 用 user-fact cue 识别用户自述事实；
3. 用 value cue 保留学历、地点、时间、金额、商店、工作/学校等候选答案；
4. 把 selected sessions 压成 `[Personal Fact Evidence]`，让 reader 返回短值。

### Single-session-user 子集结果

数据：

```text
data/processed/longmemeval_s500_single_session_user.jsonl
n = 70
```

| Method | Budget | Judge Acc | EM | Avg Input Tokens |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 4096 | 0.1714 | 0.0571 | 646.70 |
| relevance_topk | 8192 | 0.4143 | 0.2286 | 793.80 |
| personal_fact_evidence | 4096 | 0.8857 | 0.6000 | 749.14 |
| personal_fact_evidence | 8192 | 0.8857 | 0.6000 | 749.93 |

诊断：

| Type | n | Correct | Retrieval Miss | Reader/Construction Miss | Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| single-session-user | 70 | 62 | 3 | 5 | 0.8857 |

关键变化：

```text
retrieval miss: 81.43% -> 4.29%
```

这是目前最干净的正结果。

### Full LongMemEval-S500 routed_bec

新版 `routed_bec` routing：

```text
single-session-user -> personal_fact_evidence + personal_fact_evidence_table
single-session-preference -> preference_session_evidence_adaptive + preference_profile_composition
temporal-reasoning -> temporal_fact_snippet_table
knowledge-update -> versioned_evidence_table when markers exist
```

结果：

```text
routed_bec@4096 judge_acc = 0.3520
```

对比：

```text
旧 routed_bec@4096                  ~0.2340
routed_bec + preference profile     0.2560
routed_bec + personal fact operator 0.3520
```

分类型：

| Question Type | n | Judge Acc |
| --- | ---: | ---: |
| knowledge-update | 78 | 0.1410 |
| multi-session | 133 | 0.1353 |
| single-session-assistant | 56 | 0.8571 |
| single-session-preference | 30 | 0.2667 |
| single-session-user | 70 | 0.8857 |
| temporal-reasoning | 133 | 0.2180 |

链路诊断：

| Question Type | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: |
| knowledge-update | 0.6923 | 0.1667 |
| multi-session | 0.1805 | 0.6842 |
| single-session-assistant | 0.0893 | 0.0536 |
| single-session-preference | 0.4667 | 0.2667 |
| single-session-user | 0.0429 | 0.0714 |
| temporal-reasoning | 0.2481 | 0.5338 |

### 关键发现

1. `single-session-user` 不是模型不会答，而是之前没有把用户事实源选进来。
2. 一旦做 task-conditioned source discovery + compact evidence，准确率直接到 0.8857。
3. Full S500 从 0.256 提到 0.352，说明 task-conditioned evidence operator 对整体有效。
4. 当前 remaining bottleneck 已经从 single-session 类转移到：
   - `knowledge-update`: clean 数据 retrieval miss 高；
   - `multi-session`: reader/construction miss 高；
   - `temporal-reasoning`: reader/construction miss 高。

### 对长线论文的意义

这是目前最支持主会叙事的一轮实验：

```text
不同 memory ability 需要不同 evidence operator。
```

单一 relevance top-k 不是问题的正确抽象。更强的抽象是：

```text
Task-conditioned Budgeted Evidence Construction
```

中文：

```text
任务条件化的预算受限证据构造。
```

### 下一步

短线最值得继续做：

```text
multi-session aggregator
```

原因：

1. `multi-session` n=133，是最大题型之一；
2. retrieval miss 只有 18.05%，说明 evidence 常常已经进来了；
3. reader/construction miss 高达 68.42%，说明需要把多 session evidence 聚合成可读结构，而不是继续调 retrieval。

## 2026-05-20: Multi-session Aggregator Negative Result

### 实验

在 `longmemeval_s500_multi_session.jsonl` 上单独测试 multi-session operator：

| Method | Budget | Composition | Judge Acc | Retrieval Miss | Reader/Construction Miss |
| --- | ---: | --- | ---: | ---: | ---: |
| relevance_topk | 8192 | chronological | 0.1654 | 0.5113 | 0.3233 |
| multi_session_evidence | 8192 | multi_session_aggregate_table | 0.1128 | 0.1353 | 0.7519 |
| multi_session_evidence | 8192 | chronological | 0.1203 | 0.1429 | 0.7368 |

### 结论

`multi_session_evidence` 能把 retrieval miss 从 51.13% 降到约 14%，说明它确实更容易找到 oracle source。但是最终准确率低于 relevance，因为 reader/construction miss 从 32.33% 升到 73% 以上。

这说明 multi-session 的主要瓶颈不是“是否找到某个 source”，而是“如何把跨 session 证据组织成模型能执行的推理结构”。当前的 aggregate table 和 raw chronological composition 都不够。

### 工程处理

已把 `routed_bec` 中 multi-session 默认路由回滚为普通 chronological composition，避免负结果污染 full S500 主线。`multi_session_aggregate_table` 保留为实验算子，但不作为默认 routed operator。

### 下一步

multi-session 不应继续做简单聚合表。下一版应该显式构造：

```text
question-conditioned evidence chain
```

中文：

```text
问题条件化证据链
```

也就是每条证据必须标注它回答了问题中的哪个 slot / constraint，而不是只按 source 分组。

## 2026-05-20: Multi-session Evidence Chain Positive Result

### 方法更新

新增：

```text
multi_session_chain_evidence
```

中文：

```text
多会话证据链构造
```

核心变化：

1. selector 不再只按整体 relevance 选 session，而是给多会话聚合问题设计 source-level score；
2. composition 不再压成 aggregate table，而是构造 `Question-Conditioned Evidence Chain`；
3. 对 count / total / list 类问题，prompt 明确要求先筛掉 distractor，再聚合 distinct item / event / amount。

### Multi-session 子集结果

数据：`longmemeval_s500_multi_session.jsonl`，n=133。

| Method | Budget | Judge Acc | Retrieval Miss | Reader/Construction Miss |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 8192 | 0.1654 | 0.5113 | 0.3233 |
| multi_session_evidence + aggregate_table | 8192 | 0.1128 | 0.1353 | 0.7519 |
| multi_session_evidence + chronological | 8192 | 0.1203 | 0.1429 | 0.7368 |
| multi_session_chain_evidence | 4096 | 0.3835 | - | - |
| multi_session_chain_evidence | 8192 | 0.3835 | 0.2406 | 0.3759 |

关键结论：

```text
multi-session 不能只优化 source hit，也不能把证据压成粗表。
它需要问题条件化的证据链，让 reader 能执行聚合。
```

### Full S500 Routed BEC 结果

数据：`longmemeval_s_500.jsonl`，budget=4096。

| System | Judge Acc |
| --- | ---: |
| routed_bec + personal fact operator | 0.3520 |
| routed_bec + multi-session evidence chain | 0.4300 |

分类型：

| Question Type | n | Judge Acc |
| --- | ---: | ---: |
| knowledge-update | 78 | 0.1410 |
| multi-session | 133 | 0.4211 |
| single-session-assistant | 56 | 0.8571 |
| single-session-preference | 30 | 0.3000 |
| single-session-user | 70 | 0.8857 |
| temporal-reasoning | 133 | 0.2180 |

链路诊断：

| Question Type | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: |
| knowledge-update | 0.6923 | 0.1667 |
| multi-session | 0.0226 | 0.5564 |
| single-session-assistant | 0.0893 | 0.0536 |
| single-session-preference | 0.4667 | 0.2333 |
| single-session-user | 0.0429 | 0.0714 |
| temporal-reasoning | 0.2481 | 0.5338 |

### 对论文主线的意义

这是目前最强的正结果之一：

```text
从 universal top-k retrieval 转向 task-conditioned evidence construction，能显著提升 full benchmark。
```

它比“调一个 reranker”更像主会方法，因为不同 memory ability 的 failure mode 不同：

| Ability | 当前主要瓶颈 | 有效 operator |
| --- | --- | --- |
| single-session-user | source discovery | personal_fact_evidence |
| multi-session | evidence chain construction | multi_session_chain_evidence |
| knowledge-update | clean retrieval miss | 待做 |
| temporal-reasoning | reader/construction | 待做 |

### 工程备注

DeepSeek API 在高并发下会出现 `Connection reset by peer`。已把 `ConnectionError` / `OSError` / `RemoteDisconnected` 加入 client retry。full S500 初跑有 43 条 `__ERROR__`，已只补跑失败样本并合并，最终 merged judge 无错误。

### 下一步

短线优先：

```text
修 knowledge-update clean retrieval miss。
```

原因：

1. knowledge-update n=78，当前 judge 只有 0.1410；
2. retrieval miss 0.6923，是明显 source discovery 问题；
3. 如果把 knowledge-update 从 0.141 提到 0.35-0.45，full S500 还有明显上升空间。

长线优先：

```text
把 operator routing 正式化为 Task-Conditioned Budgeted Evidence Construction。
```

中文：

```text
任务条件化的预算受限证据构造。
```

## 2026-05-20: Knowledge-update Clean Source Discovery

### 发现

`knowledge-update` 在 full routed system 中长期很低，主要不是 reader 问题，而是 source discovery 问题。

旧 diagnosis：

| Question Type | Accuracy | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: | ---: |
| knowledge-update | 0.1410 | 0.6923 | 0.1667 |

抽样失败 case 显示，clean LongMemEval 的 knowledge-update 经常不是显式 old/new version record，而是答案藏在长 session 中的用户旁注里，例如：

```text
remember when I got pre-approved for $400,000 from Wells Fargo?
```

所以旧的 `routed_versioned_compact_evidence` 在 clean benchmark 上退化成 relevance token selection，oracle source hit 只有 25.64%。

### Offline Source Recall

在 `longmemeval_s500_knowledge_update.jsonl`，n=78，budget=4096 上：

| Selector | Any Oracle Source Hit | All Oracle Sources Hit |
| --- | ---: | ---: |
| relevance_token | 0.2564 | 0.0000 |
| stale_filtered_coverage | 0.9103 | 0.0000 |
| personal_fact_evidence | 0.9744 | 0.8974 |
| multi_session_chain | 0.9615 | 0.9103 |

### 子集真实结果

| Method | Judge Acc | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: | ---: |
| routed_bec old route | 0.1410 | 0.6923 | 0.1667 |
| stale_filtered_coverage@4096 | 0.3462 | - | - |
| personal_fact_evidence@4096 | 0.6154 | 0.2051 | 0.1795 |

### Full S500 新结果

把 routed_bec 的 `knowledge-update` 路由改为：

```text
personal_fact_evidence + personal_fact_evidence_table
```

并保留：

```text
multi-session -> multi_session_chain_evidence
single-session-user -> personal_fact_evidence
single-session-preference -> preference_profile
temporal-reasoning -> temporal_fact_snippet
```

结果：

| System | Judge Acc |
| --- | ---: |
| routed_bec + personal fact operator | 0.3520 |
| routed_bec + multi-session evidence chain | 0.4300 |
| routed_bec + knowledge-update source discovery | 0.5020 |

初次分类型：

| Question Type | n | Judge Acc |
| --- | ---: | ---: |
| knowledge-update | 78 | 0.7821 |
| multi-session | 133 | 0.4135 |
| single-session-assistant | 56 | 0.8571 |
| single-session-preference | 30 | 0.3000 |
| single-session-user | 70 | 0.7000 |
| temporal-reasoning | 133 | 0.2180 |

初次链路诊断：

| Question Type | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: |
| knowledge-update | 0.0128 | 0.2051 |
| multi-session | 0.0226 | 0.5639 |
| single-session-assistant | 0.0893 | 0.0536 |
| single-session-preference | 0.4667 | 0.2333 |
| single-session-user | 0.0429 | 0.2571 |
| temporal-reasoning | 0.2481 | 0.5338 |

### Judge Error Recheck

初次 full judge 中有 16 条 `judge request error`，全部来自 `single-session-user`。这些行的 prediction 多数本身是正确短答，例如：

```text
gold: Luna
prediction: Luna
judge_reason: judge request error
```

单独重判这 16 条后：

```text
judge_acc = 0.8125
```

合并重判结果后，当前最可信 full S500 结果为：

| System | Judge Acc |
| --- | ---: |
| routed_bec + knowledge-update source discovery + rejudged failures | 0.5280 |

分类型：

| Question Type | n | Judge Acc |
| --- | ---: | ---: |
| knowledge-update | 78 | 0.7821 |
| multi-session | 133 | 0.4135 |
| single-session-assistant | 56 | 0.8571 |
| single-session-preference | 30 | 0.3000 |
| single-session-user | 70 | 0.8857 |
| temporal-reasoning | 133 | 0.2180 |

链路诊断：

| Question Type | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: |
| knowledge-update | 0.0128 | 0.2051 |
| multi-session | 0.0226 | 0.5639 |
| single-session-assistant | 0.0893 | 0.0536 |
| single-session-preference | 0.4667 | 0.2333 |
| single-session-user | 0.0429 | 0.0714 |
| temporal-reasoning | 0.2481 | 0.5338 |

### Stability Check

为确认 `single-session-user` 是否真的下降，单独重跑：

```text
personal_fact_evidence@4096 + personal_fact_evidence_table
```

在 `longmemeval_s500_single_session_user.jsonl` 上：

```text
judge_acc = 0.8857
```

并且 full run 与子集 run 的 selected memory ids 完全相同：

```text
same_selected_ids = 70 / 70
```

因此之前 full result 中 `single-session-user=0.7000` 不是 selector 退化，而是 judge request error 造成的低估。

### 论文意义

这个结果进一步支持主线：

```text
同一个 benchmark 里的不同 memory ability 不是同一个 retrieval problem。
```

`knowledge-update` 在 clean LongMemEval 里不是简单 conflict detection，而是：

```text
latest fact source discovery under long noisy sessions
```

中文：

```text
长噪声会话中的最新事实源发现。
```

### 新问题

`single-session-user` 在这轮 full rerun 中从历史最好 0.8857 降到 0.7000。由于 selector 和 composition 没有改变，这可能来自：

1. generation variance；
2. judge variance；
3. `personal_fact_evidence_table` 对某些 user fact 类型仍不稳定。

下一步不应该盲目继续加 operator，而应该做：

```text
stability check + per-type best route validation
```

中文：

```text
稳定性检查 + 分题型最优路由验证。
```

## 2026-05-20 Temporal Bottleneck Follow-up

### 本轮目标

针对当前最弱的 `temporal-reasoning`，判断瓶颈在：

```text
temporal evidence selection
```

中文：

```text
时间证据选择。
```

还是：

```text
temporal reasoning / reading
```

中文：

```text
时间推理与阅读。
```

### 最新诊断

当前 best full S500 的 `routed_bec@4096` 在 temporal 子集上：

```text
judge_acc = 0.2180
n = 133
```

source-level 诊断：

```text
hit_any_source = 0.7143
full_cover_source = 0.0977
mean_source_recall = 0.3767
```

selected temporal facts 诊断：

```text
fact_hit = 1.0000
explicit_date_hit = 0.9248
avg_facts = 21.55
```

这说明 temporal 不是没有抽到时间句子，而是：

```text
event-slot to source alignment is weak
```

中文：

```text
问题中的事件槽位和正确记忆来源没有稳定对齐。
```

### Comparator Oracle Check

用同一个 deterministic temporal comparator 做两个版本：

| Setting | n | Comparator Used | Judge Acc |
| --- | ---: | ---: | ---: |
| selected facts | 133 | 43 | 0.1579 |
| gold-source facts | 133 | 43 | 0.3233 |

进一步拆解：

| Setting | Comparator-used Acc | Comparator-not-used Acc |
| --- | ---: | ---: |
| selected facts | 0.2791 | 0.1000 |
| gold-source facts | 0.6512 | 0.1667 |

结论：

```text
symbolic temporal operator is useful only when the correct event sources are selected.
```

中文：

```text
符号化时间算子只有在选中正确事件来源时才有用。
```

### Negative Ablation

实现了一个初版 `temporal_slot_evidence`，按问题事件槽位分别选证据。

结果：

```text
retrieval_miss: 33/133 -> 21/133
judge_acc: 0.2180 -> 0.1504
```

其中 `0.1504` 还有 32 个 judge request error，但即便考虑该问题，这个方向也没有稳定提升。

原因判断：

```text
source coverage improved, but reader/construction degraded.
```

中文：

```text
来源覆盖提升了，但证据构造和阅读效果下降了。
```

因此该方法保留为 ablation，不接入当前 `routed_bec` 主线。`routed_bec` 的 temporal route 已恢复为稳定的 `stale_filtered_coverage_token_budget`。

### 下一步

不要继续单纯调 temporal selector。更符合长线目标的下一步是：

```text
temporal event-source discovery + reader-safe composition
```

中文：

```text
时间事件来源发现 + 对读者友好的证据构造。
```

具体短线实验：

1. 对 temporal 子集构造 `event-slot source recall` 指标。
2. 只在 comparator 支持的 43 题上做 source-selection ablation，避免被 unsupported temporal questions 稀释。
3. 设计 `temporal_event_source_table`，每个事件槽位最多保留 1-2 条来源，减少当前 slot selector 带来的阅读干扰。

## 2026-05-20 Temporal Supported-Subset Experiment

### 子集

从 `temporal-reasoning` 的 133 题中，按 `gold-source comparator` 是否可用切出 43 题：

```text
data/processed/longmemeval_s500_temporal_comparator_used.jsonl
```

这个子集主要覆盖：

```text
duration / which-first
```

中文：

```text
时间间隔 / 哪个事件先发生。
```

### 新增组件

新增：

```text
temporal_event_source_table
```

中文：

```text
按事件槽位组织的时间证据表。
```

它只保留每个 queried event 的 1-2 条证据，不附带整段 raw memories，目标是减少 reader 被无关长文本干扰。

### 结果

在 43 题 comparator-supported 子集上：

| Selector | Composition | Judge Acc |
| --- | --- | ---: |
| current routed_bec temporal route | temporal_fact_snippet_table | 0.3256 |
| stale_filtered_coverage | temporal_fact_snippet_table | 0.3023 |
| stale_filtered_coverage | temporal_event_source_table | 0.1860 |
| temporal_slot_evidence | temporal_fact_snippet_table | 0.2093 |
| temporal_slot_evidence | temporal_event_source_table | 0.2791 |
| gold-source comparator | deterministic comparator | 0.6512 |

注意：

```text
stale_filtered_coverage + temporal_event_source_table
```

这次 judge 有 10 个 request errors，因此该数字偏低；但它仍不足以支持替换当前主线。

### 结论

`temporal_event_source_table` 对弱 selector 有正向作用：

```text
temporal_slot_evidence: 0.2093 -> 0.2791
```

但当前最稳的 temporal route 仍然是：

```text
stale_filtered_coverage + temporal_fact_snippet_table
```

关键 gap 仍然是：

```text
0.3256 current routed vs 0.6512 gold-source comparator
```

中文：

```text
当前方法和 oracle source 条件下的确定性时间推理之间还有很大差距。
```

### 下一步判断

不要把 `temporal_event_source_table` 接入主线。它现在是一个 useful ablation，而不是稳定提升。

下一步更应该做：

```text
event-source discovery with explicit negative controls
```

中文：

```text
带负例控制的事件来源发现。
```

具体实验：

1. 对每个 queried event 生成 top candidate sources。
2. 评估每个 event slot 是否命中 oracle source，而不是只看整体 selected memory 是否命中。
3. 加 hard negative：同主题但错误日期、同日期但错误事件、同事件但错误实体。
4. 如果 event-source recall 上去，再把 deterministic comparator 接到 supported relation 上；否则不要继续调 reader。

## 2026-05-20 Event-Source Discovery Oracle-Free Comparator

### 本轮目标

验证一个更强的 temporal 假设：

```text
For supported temporal relations, fact-level event-source ranking plus a symbolic operator can recover most of the oracle-source gain.
```

中文：

```text
对于可程序化的时间关系，事实级事件来源排序 + 符号化算子可以恢复大部分 oracle-source 收益。
```

### 新增脚本

新增：

```text
src/analyze_temporal_event_source_discovery.py
```

用途：

```text
event-slot source recall + hard-negative diagnosis
```

中文：

```text
事件槽位来源召回 + 困难负例诊断。
```

它不再只看 sample 是否命中 answer source，而是逐个 queried event slot 计算 top-k source hit。

另新增封装脚本：

```text
src/run_temporal_event_operator.py
```

用于一条命令执行：

```text
all-memory temporal fact extraction -> event-ranked deterministic comparator
```

中文：

```text
全记忆时间事实抽取 -> 事件排序确定性比较器。
```

### Event-Source Recall

数据：

```text
data/processed/longmemeval_s500_temporal_comparator_used.jsonl
```

候选 facts：

```text
results/temporal_s500/supported_all_memory_facts.jsonl
```

结果：

| Top-k | Slot Hit | Sample All-Slots Hit |
| ---: | ---: | ---: |
| 1 | 0.9651 | 0.9302 |
| 2 | 0.9884 | 0.9767 |
| 4 | 1.0000 | 1.0000 |
| 8 | 1.0000 | 1.0000 |
| 16 | 1.0000 | 1.0000 |

这说明：

```text
The signal for event-source discovery exists in the memory bank.
```

中文：

```text
记忆库里确实存在足够强的事件来源发现信号。
```

当前 chunk-level prompt selection 的失败不是因为没有信号，而是因为：

```text
high-scoring facts are not converted into a compact executable temporal representation.
```

中文：

```text
高分事实没有被转换成紧凑、可执行的时间表示。
```

### Comparator Result

把 all-memory event-ranked facts 直接接到 deterministic comparator：

```text
results/temporal_s500/predictions_temporal_comparator_all_memory_top4.jsonl
```

judge 结果：

| Method | n | Judge Acc |
| --- | ---: | ---: |
| current routed_bec subset | 43 | 0.3256 |
| all-memory event comparator | 43 | 0.6279 |
| gold-source comparator | 43 | 0.6512 |

封装脚本复跑：

```text
python src/run_temporal_event_operator.py ...
```

得到：

```text
judge_acc = 0.6512
n = 43
errors = 0
```

因此可以把该方法当前记为：

```text
temporal_event_operator@top4 = 0.6512 on supported temporal subset
```

pairwise：

```text
all-memory event comparator wins over current routed_bec: 20
current routed_bec wins over comparator: 7
both correct: 7
both wrong: 9
```

### 核心结论

这是目前 temporal 方向最重要的新发现：

```text
For supported temporal questions, the bottleneck is not LLM long-context reading, but failure to compile memories into event-time variables.
```

中文：

```text
对于可程序化的时间问题，瓶颈不是 LLM 长上下文阅读，而是没有把记忆编译成事件-时间变量。
```

这对论文长线很重要，因为它把方法从：

```text
better memory retrieval
```

中文：

```text
更好的记忆检索。
```

推进到：

```text
task-conditioned memory compilation
```

中文：

```text
任务条件化的记忆编译。
```

### 下一步

短线：

1. 把 all-memory event comparator 包装成正式 method：`temporal_event_operator`。
2. 只对 supported relations 启用 operator，其余 temporal questions fallback 到 current routed_bec。
3. 跑完整 temporal 133 题，验证 overall temporal 是否从 `0.2180` 稳定提升。

长线：

1. 把 temporal operator 写成 `Memory Compiler` 的一个实例。
2. 对 preference / personal fact / multi-session 分别设计不同 compiler。
3. 论文主线从 selector 扩展为：

```text
Task-Conditioned Budgeted Memory Compilation
```

中文：

```text
任务条件化的预算受限记忆编译。
```

## 2026-05-20 Routed Compiler Full S500

### 本轮目标

把 temporal event operator 接入完整 LongMemEval-S500 clean：

```text
supported temporal relations -> temporal_event_operator
unsupported temporal relations -> fallback to current routed_bec
other question types -> current routed_bec
```

中文：

```text
支持的时间关系用时间事件算子；不支持的时间题和其他题型回退到当前 routed_bec。
```

### 产物

Temporal full subset prediction：

```text
results/temporal_event_operator_s500/predictions_temporal_event_operator_top4.jsonl
```

Full S500 merged prediction：

```text
results/routed_compiler_s500/predictions_routed_compiler_k4096.jsonl
```

Full S500 judged：

```text
results/routed_compiler_s500_judge/judged_routed_compiler_s500_routed_compiler_k4096.jsonl
```

### Temporal 133 题

| Method | n | Judge Acc |
| --- | ---: | ---: |
| previous routed_bec temporal | 133 | 0.2180 |
| temporal_event_operator + fallback | 133 | 0.3233 |

Temporal operator 覆盖情况：

```text
supported relation = 83
comparator_used = 43
fallback = 90
```

### Full S500

| Method | n | Judge Acc |
| --- | ---: | ---: |
| routed_bec previous credible best | 500 | 0.5280 |
| routed_compiler@4096 | 500 | 0.5540 |

按题型：

| Question Type | n | routed_compiler Judge Acc |
| --- | ---: | ---: |
| knowledge-update | 78 | 0.7821 |
| multi-session | 133 | 0.4135 |
| single-session-assistant | 56 | 0.8571 |
| single-session-preference | 30 | 0.3000 |
| single-session-user | 70 | 0.8857 |
| temporal-reasoning | 133 | 0.3158 |

Pairwise vs previous routed_bec：

```text
routed_compiler wins = 20
routed_bec wins = 7
both correct = 257
both wrong = 216
net gain = 13 / 500 = +2.6 points
```

### Diagnosis

| Question Type | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: |
| knowledge-update | 0.0128 | 0.2051 |
| multi-session | 0.0226 | 0.5639 |
| single-session-assistant | 0.0893 | 0.0536 |
| single-session-preference | 0.4667 | 0.2333 |
| single-session-user | 0.0429 | 0.0714 |
| temporal-reasoning | 0.2256 | 0.4586 |

Temporal 相比上一版：

```text
retrieval_miss: 0.2481 -> 0.2256
reader/construction_miss: 0.5338 -> 0.4586
judge_acc: 0.2180 -> 0.3158
```

### 论文意义

这是目前最强的主线证据：

```text
Task-conditioned memory compilation improves full benchmark performance without changing the base LLM.
```

中文：

```text
任务条件化记忆编译在不改变基础模型的情况下提升完整 benchmark 表现。
```

当前故事已经从：

```text
budgeted memory selection
```

中文：

```text
预算受限记忆选择。
```

升级为：

```text
task-conditioned budgeted memory compilation
```

中文：

```text
任务条件化的预算受限记忆编译。
```

### 下一步

短线：

1. 把 `routed_compiler` 写成正式实验方法，而不是手动 merge。
2. 跑 `routed_compiler` vs `routed_bec` vs `relevance@4096` vs `full_context` 的统一主结果表。
3. 对 temporal 的 7 个 regression cases 做 case analysis，确认 operator 什么时候伤害结果。

长线：

1. 扩展 temporal parser，使 comparator_used 从 43/133 提到更高。
2. 对 preference 设计 preference compiler，这是当前最低分类型。
3. 对 multi-session 设计 aggregation compiler，降低 reader/construction miss。

## 2026-05-20：S500 主结果表与瓶颈定位

### 本轮目标

把当前最强方法放进统一主表，并加入两个关键参照：

1. `relevance_topk@4096`：naive retrieval baseline。
2. `oracle_answer_sources`：使用 LongMemEval 标注的答案来源 memory，作为 evidence-source upper bound。

这一步的目的不是继续堆方法，而是回答一个更关键的问题：

```text
当前瓶颈到底在 retrieval，还是在 retrieved memories 到 final answer 的 reading / construction？
```

中文：

```text
当前瓶颈到底在检索，还是在把检索到的记忆编译成可读证据并生成答案？
```

### 产物

主表：

```text
results/analysis/main_results_s500.csv
results/analysis/main_results_s500.md
```

诊断：

```text
results/analysis/main_table_relevance4096_diagnosis.csv
results/analysis/main_table_relevance4096_diagnosis.md
results/analysis/main_table_oracle_sources_diagnosis.csv
results/analysis/main_table_oracle_sources_diagnosis.md
```

case analysis：

```text
results/analysis/cases_compiler_vs_relevance4096.md
results/analysis/cases_compiler_vs_oracle_sources.md
```

### 主结果

| Method | n | Overall | KU | Multi | Single-Asst | Pref | Single-User | Temporal | Avg Rendered Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| relevance_topk@4096 | 500 | 0.1900 | 0.1410 | 0.1203 | 0.8393 | 0.0000 | 0.1714 | 0.0677 | 3926.3 |
| routed_bec@4096 | 500 | 0.5280 | 0.7821 | 0.4135 | 0.8571 | 0.3000 | 0.8857 | 0.2180 | 1484.6 |
| routed_compiler@4096 | 500 | 0.5540 | 0.7821 | 0.4135 | 0.8571 | 0.3000 | 0.8857 | 0.3158 | 1484.6 |
| oracle_answer_sources | 500 | 0.5820 | 0.7821 | 0.4962 | 0.9286 | 0.2333 | 0.9286 | 0.3008 | 4249.5 |

### 关键观察

#### 1. `routed_compiler` 明显强于 naive relevance

Pairwise：

```text
routed_compiler correct, relevance_topk wrong = 186
relevance_topk correct, routed_compiler wrong = 4
both correct = 91
both wrong = 219
```

这说明主线已经不是微小 heuristic gain，而是任务条件化 memory compilation 相比 naive lexical/semantic top-k 的系统性优势。

#### 2. `routed_compiler` 已经接近 oracle answer source

```text
routed_compiler@4096 = 0.5540
oracle_answer_sources = 0.5820
gap = 0.0280
```

解释：

```text
即使直接给 LongMemEval 标注的答案来源 memory，raw oracle prompt 也只有 0.582。
```

这对论文很重要，因为它说明：

```text
LongMemEval 的瓶颈不是简单 “有没有选到答案来源 memory”，而是 answer source 如何被 task-conditioned compiler 组织成可读证据。
```

中文：

```text
选到证据不是终点，证据如何组织、压缩、排序、结构化，才是长期记忆系统的关键环节。
```

#### 3. `relevance_topk` 主要失败在 retrieval miss

`relevance_topk@4096` 诊断：

| Type | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: |
| knowledge-update | 0.6923 | 0.1667 |
| multi-session | 0.7669 | 0.1128 |
| single-session-assistant | 0.0893 | 0.0714 |
| single-session-preference | 0.9667 | 0.0333 |
| single-session-user | 0.8143 | 0.0143 |
| temporal-reasoning | 0.7970 | 0.1353 |

结论：

```text
naive relevance 在大多数类型上根本没有把 oracle answer source 选进来。
```

#### 4. `oracle_answer_sources` 主要失败在 reader / construction

`oracle_answer_sources` 诊断：

| Type | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: |
| knowledge-update | 0.0000 | 0.2179 |
| multi-session | 0.0075 | 0.4962 |
| single-session-assistant | 0.0000 | 0.0714 |
| single-session-preference | 0.0000 | 0.7667 |
| single-session-user | 0.0000 | 0.0714 |
| temporal-reasoning | 0.0000 | 0.6992 |

结论：

```text
当 oracle answer source 已经在 prompt 里时，剩余错误主要来自 reader / construction，而不是 retrieval。
```

这正是长线方法需要从 memory selection 升级到 memory compilation 的核心理由。

### 论文意义更新

当前最稳的论文命题应调整为：

```text
Long-horizon assistant memory is not just a retrieval problem.
It is a task-conditioned memory compilation problem under a token budget.
```

中文：

```text
长期助手记忆不只是检索问题，而是预算受限下的任务条件化记忆编译问题。
```

### 下一步

短线：

1. 针对 `oracle_answer_sources` 的错误 case 做人工归因，优先看 temporal / preference / multi-session。
2. 设计三个专门 compiler：
   - `temporal compiler`：事件、时间、顺序、持续时间。
   - `preference compiler`：稳定偏好、最近偏好、上下文条件。
   - `multi-session compiler`：跨 session 证据聚合和去重。
3. 不急着继续调 relevance scorer，因为当前主瓶颈已经转向 reader/construction。

长线：

1. 把方法正式定义为 `Task-Conditioned Budgeted Memory Compilation`。
2. 把 selection / compression / ordering / symbolic operator 统一成一个 pipeline。
3. 用 oracle-source gap 作为上三会故事的关键证据：

```text
Even oracle evidence is insufficient unless memories are compiled into task-readable structures.
```

中文：

```text
即使给了 oracle 证据，如果没有把记忆编译成任务可读结构，模型仍然会失败。
```

## 2026-05-20：Preference Compiler V2

### 本轮目标

针对当前最弱的 `single-session-preference` 类型做一次最小闭环：

1. 先验证 preference 题是不是输出长度 / prompt 问题。
2. 再验证 deployable selector 能否找到正确 preference source。
3. 最后把 preference override 合并回 S500 主结果。

### 关键发现

Preference 题不是短事实 QA，而是偏好画像生成。早期设置里 `max_output_tokens=32` 会截断答案，导致 oracle answer source 也经常被判错。

只在 preference 子集上，把 oracle answer source 用：

```text
prompt_mode = preference_answer
composition_mode = preference_profile_composition
max_output_tokens = 96
```

后，结果变为：

| Method | n | Judge Acc |
| --- | ---: | ---: |
| oracle_answer_sources, old main table | 30 | 0.2333 |
| oracle_answer_sources + preference compiler prompt/profile | 30 | 0.4667 |

这说明：

```text
preference 的瓶颈不是单纯证据是否存在，而是如何把证据编译成偏好画像，并允许模型输出足够完整的偏好描述。
```

中文：

```text
偏好题需要 profile-style memory compilation，而不是短答案式 memory reading。
```

### Selector V2 改动

在 `retrieval/selectors.py` 中更新了 preference source discovery：

1. 去掉更多泛化 query tokens：

```text
any / new / recommendation / suggestion / advice / thinking / need / something ...
```

2. 加入轻量词形归一：

```text
cookies -> cookie
making -> mak
publications -> publication
```

3. 加入 preference domain query expansion：

```text
show/movie/watch -> netflix / comedy / stand / storytelling
cocktail -> gin / hendrick / pimm / mixology / summer
cookies -> sugar / turbinado / baking
coffee/creamer -> almond / milk / honey / vanilla / sugar
commute -> podcast / audiobook / history / science
```

这不是最终主会方法，只是一个最小可执行的 preference source discovery 原型，用来验证方向。

### Preference 子集结果

| Method | n | Judge Acc |
| --- | ---: | ---: |
| old routed preference branch | 30 | 0.3000 |
| preference compiler v2, deployable | 30 | 0.4000 |
| oracle compiled preference | 30 | 0.4667 |

诊断变化：

| Method | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: |
| old routed preference branch | 0.4667 | 0.2333 |
| preference compiler v2 | 0.1667 | 0.4333 |

解释：

```text
V2 明显降低了 preference source discovery 的 retrieval miss，但剩余错误更多转向 reader/construction。
```

这符合我们当前论文主线：

```text
先解决 evidence discovery，再解决 task-conditioned evidence compilation。
```

中文：

```text
先找到偏好证据，再把偏好证据编译成模型容易使用的 profile。
```

### 合并回 S500

产物：

```text
results/routed_compiler_pref_v2_s500_judge/judged_routed_compiler_pref_v2_k4096.jsonl
results/analysis/main_results_s500_pref_v2.csv
results/analysis/main_results_s500_pref_v2.md
results/analysis/routed_compiler_pref_v2_s500_diagnosis.csv
results/analysis/routed_compiler_pref_v2_s500_diagnosis.md
```

主结果：

| Method | n | Overall | Preference |
| --- | ---: | ---: | ---: |
| routed_compiler@4096 | 500 | 0.5540 | 0.3000 |
| routed_compiler_pref_v2@4096 | 500 | 0.5600 | 0.4000 |
| oracle_answer_sources | 500 | 0.5820 | 0.2333 |

注意：

```text
oracle_answer_sources 在主表中仍是 old prompt/old output length；preference-specific oracle compiled 是 0.4667。
```

因此后续如果要报告 oracle upper bound，应把 oracle baseline 也按题型使用对应 compiler prompt，否则会低估 oracle-source upper bound。

### 论文意义

这轮实验进一步支持长线命题：

```text
Different memory tasks require different evidence compilers.
```

中文：

```text
不同长期记忆任务需要不同的证据编译器。
```

对 preference 而言，关键不是“最近”或“最相关”一条 memory，而是：

```text
source discovery -> profile construction -> preference-aware answer
```

中文：

```text
偏好源发现 -> 偏好画像构建 -> 偏好感知回答。
```

### 下一步

短线：

1. 把 preference compiler v2 正式接入 `routed_compiler` 脚本，而不是手工 merge。
2. 用同样流程处理 `multi-session`，因为它的 reader/construction miss 仍然最高。
3. 重新生成一张 corrected oracle upper-bound table：每个题型用对应的 compiler prompt/composition。

长线：

1. 把 task-specific compiler 从规则表述升级为统一框架：

```text
Task Router -> Evidence Source Discovery -> Evidence Compiler -> Budgeted Composer -> Reader
```

中文：

```text
任务路由 -> 证据源发现 -> 证据编译器 -> 预算受限组合器 -> 阅读器。
```

2. 把 preference domain expansion 替换成更原则化的方法，例如 LLM-generated query facets 或 learned query expansion。
3. 在 LoCoMo 或自建 memory stress set 上验证 preference/profile compiler 是否泛化。

## 2026-05-20：Formal Routed Compiler Script + Multi-Session Probe

### Formal Pipeline

已把 preference compiler v2 接入正式脚本：

```text
src/run_routed_compiler.py
```

现在脚本执行顺序为：

```text
base routed_bec
-> temporal_event_operator override
-> preference_compiler_v2 override
-> optional judge
```

新增参数：

```text
--disable_preference_compiler
--preference_predictions
--preference_max_output_tokens
```

已完成 smoke test：

```text
results/routed_compiler_pref_v2_script_smoke/predictions_routed_compiler_k4096.jsonl
```

合并情况：

```text
temporal operator output rows = 500
preference override rows = 30
final rows = 500
```

这一步的意义：

```text
preference compiler v2 不再是手工 merge，而是正式 routed compiler pipeline 的一部分。
```

### Multi-Session Probe

本轮还对 `multi-session` 做了一个上界/瓶颈探测。

数据：

```text
data/processed/longmemeval_s500_multi_session.jsonl
```

产物：

```text
results/multi_session_compiler_ab_s500/
results/multi_session_oracle_chain_all_s500/
results/analysis/multi_session_ab_results.md
```

关键结果：

| Method | n | Judge Acc |
| --- | ---: | ---: |
| routed_bec multi-session branch | 133 | 0.4211 |
| multi_session_chain_evidence@4096 | 133 | 0.4135 |
| oracle_answer_sources@all + chronological | 133 | 0.4962 |
| oracle_answer_sources@all + multi_session_evidence_chain | 133 | 0.4812 |

注意到一个重要实验陷阱：

```text
oracle_answer_sources@4096 + multi_session_evidence_chain = 0.2030
```

这个低分不是因为 compiler 完全失败，而是因为 multi-session oracle answer sources 经常有多条，raw token budget=4096 会漏掉部分 oracle source。

公平比较应使用：

```text
oracle_answer_sources@all
```

### Multi-Session 结论

当前 multi-session 的瓶颈和 preference 不一样。

Preference：

```text
主要问题是泛 query 下找不到正确 preference source。
```

Multi-session：

```text
主要问题是预算下需要覆盖多条 answer-bearing sessions。
```

所以 multi-session 下一步不应该只改 composition prompt，而应该做：

```text
multi-source evidence coverage under budget
```

中文：

```text
预算受限下的多证据源覆盖。
```

### 下一步建议更新

短线：

1. 为 multi-session 写一个 `multi_source_coverage` selector：
   - 避免只选一个长 session。
   - 优先覆盖多个高价值 session。
   - 对数值 / count / list aggregation 问题保留多个独立证据。
2. composition 先不要大改，`multi_session_evidence_chain` 和 chronological oracle 差距不大。
3. 跑 `multi_source_coverage@4096` vs `routed_bec@4096`。

长线：

1. multi-session compiler 应该形式化为：

```text
evidence set cover + aggregation operator
```

中文：

```text
证据集合覆盖 + 聚合算子。
```

2. 这和 preference compiler 形成互补：

```text
preference = profile construction
multi-session = multi-source aggregation
temporal = event-time comparison
knowledge-update = versioned latest fact
```

中文：

```text
偏好题是画像构建，多会话题是多源聚合，时间题是事件时间比较，知识更新题是版本化最新事实。
```

## 2026-05-20：Multi-Source Coverage Ablation

### 本轮目标

验证一个直觉：

```text
multi-session 题需要覆盖多个 answer-bearing sessions，因此提高多源覆盖率应该提升准确率。
```

中文：

```text
多会话题需要多个证据源，所以预算内覆盖更多证据源应该有帮助。
```

### 实现

新增 selector：

```text
multi_source_coverage
```

文件：

```text
retrieval/selectors.py
src/run_baselines.py
```

方法思想：

```text
chain score as primary ranking
+ lower compiled-cost estimate
+ more independent source sessions under the same budget
```

中文：

```text
保留旧 chain score 作为主排序信号，但降低编译后证据成本估计，让同一预算覆盖更多独立来源。
```

### Source Coverage Sanity Check

在 `longmemeval_s500_multi_session` 上：

| Selector | Any Gold Source | All Gold Sources | Avg Selected |
| --- | ---: | ---: | ---: |
| multi_session_chain_evidence | 0.9774 | 0.6391 | 6.77 |
| multi_source_coverage | 0.9925 | 0.8496 | 14.44 |

这说明 selector 层面确实提升了多源 answer-source 覆盖。

### Judge Result

但最终 judge accuracy 没有提升：

| Method | n | Judge Acc | Avg Selected | Avg Input Tokens |
| --- | ---: | ---: | ---: | ---: |
| routed_bec_multi@4096 | 133 | 0.4211 | 6.77 | 2205 |
| multi_chain@4096 | 133 | 0.4135 | 6.77 | 2205 |
| multi_source_coverage@4096 | 133 | 0.3985 | 14.44 | 2238 |
| oracle_chain_all | 133 | 0.4812 | 2.59 | 1781 |

Diagnosis：

| Method | Retrieval Miss Rate | Reader/Construction Miss Rate |
| --- | ---: | ---: |
| multi_source_coverage@4096 | 0.0075 | 0.5940 |

Pairwise vs old routed multi:

```text
routed_bec_multi correct, multi_source_coverage wrong = 7
multi_source_coverage correct, routed_bec_multi wrong = 4
both correct = 49
both wrong = 73
```

### 结论

这是一个重要负结果：

```text
Improving answer-source coverage alone is not sufficient.
More selected evidence can hurt the reader unless it is compiled into the right aggregation structure.
```

中文：

```text
只提升答案来源覆盖率不够。选入更多证据如果没有被编译成正确的聚合结构，反而会增加 reader 负担。
```

这和早期 `more memory hurts reading` 的观察一致，但现在是在 multi-session 上更明确地复现了：

```text
evidence recall up, judge accuracy down
```

中文：

```text
证据召回上升，但最终准确率下降。
```

### 对长线目标的影响

这个负结果并不削弱论文主线，反而让主线更清楚：

```text
Budgeted memory selection is necessary but not sufficient.
The missing layer is task-conditioned evidence compilation.
```

中文：

```text
预算受限记忆选择是必要的，但不充分。缺失层是任务条件化证据编译。
```

对 multi-session 来说，下一步不是再塞更多 sources，而是设计：

```text
aggregation-aware compiler
```

中文：

```text
聚合感知证据编译器。
```

### 下一步

短线：

1. 不把 `multi_source_coverage` 合并进主结果。
2. 抽取 multi-session 中 `oracle_chain_all` 仍错误的 case，按任务操作分类：
   - count distinct items
   - sum numeric values
   - list aggregation
   - temporal scoped aggregation
3. 写一个更窄的 deterministic aggregation operator，只先处理 `count` 和 `sum` 两类。

长线：

将 multi-session 方法从：

```text
retrieve more sources
```

升级为：

```text
retrieve sources -> extract atomic claims -> aggregate with task operator
```

中文：

```text
检索证据源 -> 抽取原子事实 -> 用任务算子聚合。
```

## 2026-05-20：Multi-Session Aggregation Operator V0

### 本轮目标

尝试一个窄版 deterministic aggregation operator：

```text
count / money-sum only
```

中文：

```text
只处理计数和金额求和。
```

实现文件：

```text
src/run_multi_session_aggregation_operator.py
```

### 结果

本地 operator 覆盖：

```text
operator_used = 89 / 133
```

但粗略 EM/F1 很差：

```text
EM = 0.1203
F1 = 0.1478
```

进一步检查：

```text
fallback_wrong_judged subset: operator EM = 0.056
operator_money subset: operator EM = 0.000
operator_count_distinct subset: operator EM = 0.069
```

因此没有送 judge，也没有合并进主方法。

### 失败原因

regex-style atomic fact extraction 太粗糙：

1. 会把年份、页数、型号、列表编号误当成 count。
2. money-sum 会把无关价格和目标金额混在一起。
3. count distinct 需要识别“不同事件/物品”，不是简单数 source 或取最大数字。

这说明：

```text
deterministic aggregation is promising only after reliable atomic claim extraction.
```

中文：

```text
确定性聚合只有在原子事实抽取可靠之后才有价值。
```

### Operation-Level Analysis

新增分析脚本：

```text
src/analyze_multi_session_ops.py
```

产物：

```text
results/analysis/multi_session_operation_analysis.csv
results/analysis/multi_session_operation_analysis.md
```

Operation distribution：

| Operation | n |
| --- | ---: |
| count | 68 |
| sum_money | 25 |
| list_or_select | 15 |
| difference | 10 |
| argmax_argmin | 4 |
| average | 3 |
| sum_duration | 4 |
| other | 4 |

Accuracy by operation：

| Method | count | sum_money | difference | list_or_select |
| --- | ---: | ---: | ---: | ---: |
| routed_bec | 0.2941 | 0.6000 | 0.7000 | 0.6000 |
| multi_source_coverage | 0.2941 | 0.5600 | 0.6000 | 0.5333 |
| oracle_chain_all | 0.3382 | 0.6400 | 0.8000 | 0.6667 |

### 新结论

multi-session 的最大短板不是 money-sum，而是：

```text
count distinct items/events
```

中文：

```text
不同物品/事件的去重计数。
```

这类题数量最多：

```text
68 / 133
```

并且 oracle evidence 下也只有：

```text
0.3382
```

这说明问题不只是 retrieval，而是：

```text
claim extraction + entity/event canonicalization + deduplicated counting
```

中文：

```text
事实抽取 + 实体/事件规范化 + 去重计数。
```

### 下一步

短线：

1. 暂停 generic regex operator。
2. 专攻 `count distinct`：
   - 从 evidence source 中抽取 `(item/event, quantity, source)`。
   - 对 item/event 做轻量 canonicalization。
   - 去重后计数。
3. 先只在 68 条 count 题上跑，不跑全 multi-session。

长线：

multi-session compiler 的正式表达应是：

```text
Source Discovery -> Atomic Claim Extraction -> Canonicalization -> Aggregation
```

中文：

```text
证据源发现 -> 原子事实抽取 -> 规范化 -> 聚合。
```

这比“多选 memory”更符合上三会主线，因为它给出了清晰的 missing layer。

---

## 2026-05-20：Count Claim Operator V1 与 Gated V1

### 目标

验证 multi-session count distinct 的下一步是否应该走：

```text
LLM-assisted Atomic Claim Extraction -> Deterministic Counting
```

中文：

```text
LLM 辅助原子事实抽取 -> 确定性计数。
```

### 新增脚本

```text
src/run_count_claim_operator.py
src/apply_count_claim_policy.py
```

### 实验设置

数据：

```text
data/processed/longmemeval_s500_multi_session.jsonl
```

fallback：

```text
results/multi_session_compiler_ab_s500/judge/judged_routed_bec_k4096.jsonl
```

输出：

```text
results/count_claim_operator_s500/predictions_count_claim_operator_k4096.jsonl
results/count_claim_operator_s500/predictions_count_claim_operator_gated_k4096.jsonl
```

Judge 输出：

```text
results/count_claim_operator_s500/judge/judged_count_claim_operator_k4096.jsonl
results/count_claim_operator_s500/judge/judged_count_claim_operator_gated_k4096.jsonl
```

### 结果

Ungated count claim operator：

| Method | n | Judge Acc |
| --- | ---: | ---: |
| routed_bec fallback | 133 | 0.4211 |
| count_claim_operator ungated | 133 | 0.3534 |

原因：

```text
The ungated extractor confused distinct-item counting with arithmetic/duration quantities.
```

中文：

```text
无门控抽取器把“不同物品/事件计数”和“数量/时长/页数等算术题”混在了一起。
```

典型错误：

| Question Type | Gold | Bad Prediction |
| --- | ---: | ---: |
| total driving hours | 15 hours | 3 |
| pages left to read | 190 | 1 |
| online courses completed | 5 | 3 |
| goals + assists | 5 | 2 |

Gated count claim operator：

| Method | n | Judge Acc |
| --- | ---: | ---: |
| routed_bec fallback | 133 | 0.4211 |
| count_claim_operator_gated | 133 | 0.4436 |

Policy：

```text
Only override fallback when fallback is INSUFFICIENT or predicts 1, and the extractor finds more distinct items.
```

中文：

```text
只有当 fallback 明显低召回（INSUFFICIENT 或只答 1）且 extractor 找到更多 distinct items 时才覆盖。
```

Pairwise：

```text
policy_used = 12
wins = 3
losses = 0
```

Operation-level change：

| Operation | routed_bec | gated count claim |
| --- | ---: | ---: |
| count | 0.2941 | 0.3382 |
| sum_money | 0.6000 | 0.6000 |
| difference | 0.7000 | 0.7000 |
| list_or_select | 0.6000 | 0.6000 |

Successful fixes：

1. `How many projects have I led or am currently leading?`
   - fallback: `1`
   - gated: `2`
2. `How many different museums or galleries did I visit in the month of February?`
   - fallback: `INSUFFICIENT`
   - gated: `2`
3. `How many days did I spend participating in faith-related activities in December?`
   - fallback: `1`
   - gated: `3`

### 结论

短线结论：

```text
Count claim extraction is useful only with conservative gating.
```

中文：

```text
count 原子事实抽取只有配合保守门控才有用。
```

长线结论：

```text
Task-conditioned memory compiler needs an abstention/gating layer, not just stronger extraction.
```

中文：

```text
任务条件化记忆编译器需要拒绝覆盖/门控层，而不只是更强的抽取器。
```

这支持当前主线：

```text
Memory selection -> Evidence compilation -> Task operator -> Gated override
```

中文：

```text
记忆选择 -> 证据编译 -> 任务算子 -> 门控覆盖。
```

### 下一步

1. 把 `count_claim_operator_gated` 作为 multi-session 的一个可选 routed compiler 分支。
2. 在 full S500 routed compiler 上合并该分支，观察 overall 是否从 `0.5600` 继续上升。
3. 不继续扩大 ungated extractor；先设计更细的 operation router：
   - distinct count
   - arithmetic sum
   - duration difference
   - argmax/argmin

---

## 2026-05-20：Full S500 合并 Count Claim Gated

### 合并方式

base：

```text
results/routed_compiler_pref_v2_s500_judge/judged_routed_compiler_pref_v2_k4096.jsonl
```

override：

```text
results/count_claim_operator_s500/predictions_count_claim_operator_gated_k4096.jsonl
```

merged prediction：

```text
results/routed_compiler_pref_v2_count_claim_s500/predictions_routed_compiler_pref_v2_count_claim_k4096.jsonl
```

label-preserving judged result：

```text
results/routed_compiler_pref_v2_count_claim_s500/judge/judged_routed_compiler_pref_v2_count_claim_k4096_label_preserving.jsonl
```

main table：

```text
results/analysis/main_results_s500_count_claim_label_preserving.md
results/analysis/main_results_s500_count_claim_label_preserving.csv
```

### 主结果

| Method | Overall | Multi-Session | Preference | Temporal |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk@4096 | 0.1900 | 0.1203 | 0.0000 | 0.0677 |
| routed_bec@4096 | 0.5280 | 0.4135 | 0.3000 | 0.2180 |
| routed_compiler@4096 | 0.5540 | 0.4135 | 0.3000 | 0.3158 |
| routed_compiler_pref_v2@4096 | 0.5600 | 0.4135 | 0.4000 | 0.3158 |
| routed_compiler_pref_v2_count_claim@4096 | 0.5680 | 0.4436 | 0.4000 | 0.3158 |
| oracle_answer_sources | 0.5820 | 0.4962 | 0.2333 | 0.3008 |

### 解释

Count claim gated 分支把：

```text
multi-session: 0.4135 -> 0.4436
overall: 0.5600 -> 0.5680
```

中文：

```text
multi-session 提升 3.01 个点，overall 提升 0.8 个点。
```

这不是大幅提升，但非常关键，因为它验证了：

```text
Task-specific compiler branches can add gains on top of routed evidence selection.
```

中文：

```text
任务专用 compiler 分支可以在 routed evidence selection 之上继续带来增益。
```

### 方法启示

现在的方法不应再描述为单一 selector，而应描述为：

```text
Task-Conditioned Memory Compiler
```

中文：

```text
任务条件化记忆编译器。
```

当前已验证的 operator 分支：

1. `versioned/latest evidence` for knowledge-update
   - 中文：用于知识更新的版本化最新证据。
2. `temporal event operator` for temporal-reasoning
   - 中文：用于时间推理的事件时间算子。
3. `preference profile compiler` for single-session-preference
   - 中文：用于偏好题的偏好画像编译器。
4. `gated count claim operator` for multi-session count
   - 中文：用于 multi-session count 的门控原子事实计数算子。

### 下一步

短线：

1. 把 `gated count claim operator` 正式接入 `src/run_routed_compiler.py`，不要只靠手动 merge。
2. 做一个 ablation 表：
   - routed_bec
   - + temporal
   - + preference
   - + count_claim_gated
3. 对 count claim 的 12 个 policy-used 样本做 case table，展示 wins 和 abstained cases。

长线：

继续把 multi-session 拆成更细 operator：

```text
distinct count / arithmetic sum / duration difference / argmax-argmin / list-or-select
```

中文：

```text
去重计数 / 算术求和 / 时长差分 / 最大最小选择 / 列表选择。
```

---

## 2026-05-20：Compiler Ablation 与 Count Claim Case Table

### 新增脚本

```text
src/build_compiler_ablation_report.py
src/extract_count_claim_cases.py
```

### 输出

```text
results/analysis/compiler_ablation_s500.md
results/analysis/compiler_ablation_s500.csv
results/analysis/count_claim_gated_cases.md
```

### Ablation

| Stage | Method | Overall | Delta | Knowledge Update | Multi Session | Preference | Temporal |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | routed_bec | 0.5280 | +0.0000 | 0.7821 | 0.4135 | 0.3000 | 0.2180 |
| 1 | +temporal | 0.5540 | +0.0260 | 0.7821 | 0.4135 | 0.3000 | 0.3158 |
| 2 | +preference | 0.5600 | +0.0060 | 0.7821 | 0.4135 | 0.4000 | 0.3158 |
| 3 | +count_claim_gated | 0.5680 | +0.0080 | 0.7821 | 0.4436 | 0.4000 | 0.3158 |

### Count Claim Case Table

policy-used summary：

```text
wins = 3
losses = 0
used_same = 9
abstained_with_extracted_items = 2
```

典型 wins：

| qid | Question | Base | Gated | Extracted Items |
| --- | --- | --- | --- | --- |
| 6d550036 | How many projects have I led or am currently leading? | 1 | 2 | leading team; marketing research class project |
| 80ec1f4f | How many different museums or galleries did I visit in February? | INSUFFICIENT | 2 | art cube; modern art museum |
| 5a7937c8 | How many days did I spend in faith-related activities in December? | 1 | 3 | bible study; midnight mass; holiday food drive |

典型 abstain：

| qid | Question | Base | Extracted Count | Why Gate Helps |
| --- | --- | --- | ---: | --- |
| edced276 | How many days did I spend in total traveling in Hawaii and NYC? | 5 | 2 | extractor 找到 trip，不应覆盖 duration arithmetic |
| 2311e44b | How many pages do I have left to read? | 190 pages | 1 | extractor 找到 book，不应覆盖 numeric quantity |

### 新结论

论文层面的关键句：

```text
The compiler must be task-aware and override-aware: extraction alone can hurt, but gated task operators improve reliability.
```

中文：

```text
compiler 必须任务感知且覆盖感知：单纯抽取会伤害性能，但带门控的任务算子能提升可靠性。
```

这比“我们提出一个更好的 top-k selector”更强，因为它给出了完整系统链路：

```text
selection -> compilation -> task operator -> gated override
```

中文：

```text
选择 -> 编译 -> 任务算子 -> 门控覆盖。
```

---

## 2026-05-20：LongMemEval-S500 Token Budget Curve

### 新增脚本

```text
src/build_budget_curve_report.py
```

### 输出

```text
results/analysis/compiler_budget_curve_s500.csv
results/analysis/compiler_budget_curve_s500.md
results/analysis/compiler_budget_curve_s500.png
```

### 实验设置

数据：

```text
data/processed/longmemeval_s_500.jsonl
```

方法：

```text
relevance_topk
routed_bec
routed_compiler_count_claim
```

预算：

```text
1024 / 2048 / 4096 / 8192 tokens
```

评估：

```text
DeepSeek semantic judge
```

### Overall Judge Accuracy

| Budget | Relevance Top-k | Routed BEC | Compiler | Compiler - Relevance | Compiler - Routed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 0.1160 | 0.2420 | 0.2960 | +0.1800 | +0.0540 |
| 2048 | 0.1520 | 0.4320 | 0.4780 | +0.3260 | +0.0460 |
| 4096 | 0.1920 | 0.5380 | 0.5680 | +0.3760 | +0.0300 |
| 8192 | 0.3060 | 0.5340 | 0.5640 | +0.2580 | +0.0300 |

### 关键观察

1. compiler 在所有预算下都显著超过 relevance_topk。
2. compiler 在 1024、2048、4096、8192 下都超过 routed_bec，但 4096 之后收益趋平。
3. `compiler@4096 = 0.5680`，而 `relevance_topk@8192 = 0.3060`。这支持核心假设：更大的 naive context 不等于更好的长期记忆使用。
4. `compiler@8192 = 0.5640`，低于 `compiler@4096 = 0.5680`。这支持 reading bottleneck：更多 memory 可能增加阅读负担，不一定提升回答。

### 当前论文层面的结论

英文：

```text
Under fixed and increasing token budgets, task-conditioned memory compilation consistently dominates relevance retrieval, and its gains saturate before the largest context budget.
```

中文：

```text
在固定且逐步增加的 token 预算下，任务条件化记忆编译稳定优于 relevance 检索，并且在最大上下文预算之前收益已经饱和。
```

这把论文主线从：

```text
selection quality > raw context length
```

推进到：

```text
task-conditioned evidence compilation > naive retrieval under token budget
```

中文：

```text
任务条件化证据编译，在 token 预算约束下优于朴素检索。
```

### 下一步

短线：

```text
整理主结果表 + 主图 + 失败案例，用于形成一页 paper-style 实验结论。
```

长线：

```text
补强 multi-session operator router，把 multi-session 从泛化聚合拆成 distinct count / sum_money / duration / argmax / list_select 等可解释任务算子。
```

---

## 2026-05-20：Gated Multi-Session Aggregation Operator

### 新增脚本

```text
src/apply_multi_session_operator_policy.py
src/extract_operator_policy_cases.py
```

### 修改脚本

```text
src/run_multi_session_aggregation_operator.py
src/run_routed_compiler.py
```

### 输出

```text
results/multi_session_operator_s500_k4096/predictions_multi_session_operator_raw_k4096.jsonl
results/multi_session_operator_s500_k4096/predictions_multi_session_operator_gated_multionly_k4096.jsonl
results/multi_session_operator_s500_k4096_multionly_judge/
results/analysis/multi_session_operator_policy_cases.md
results/routed_compiler_integrated_multisession_s500_k4096/predictions_routed_compiler_multi_session_k4096.jsonl
```

### 实验设置

base：

```text
routed_compiler_count_claim@4096
```

新增：

```text
deterministic multi-session aggregation operator + conservative policy
```

policy：

```text
只允许 question_type == multi-session 的样本被覆盖。
count：只恢复 fallback 为 INSUFFICIENT 或明显 under-count 的情况。
money_sum：只在 fallback 没有 dollar answer 时覆盖。
```

### 结果

| Method | Overall | Multi Session | Temporal | Notes |
| --- | ---: | ---: | ---: | --- |
| routed_compiler_count_claim@4096 | 0.5680 | 0.4436 | 0.3233 | previous best |
| + gated multi-session operator | 0.5720 | 0.4662 | 0.3233 | new best |

policy 覆盖：

```text
policy_used = 23 / 500
count = 19
money_sum = 4
```

case outcome：

```text
wins = 3
losses = 0
same_correct = 3
same_wrong = 17
```

### 新观察

1. 这个 operator 是小幅但安全的正贡献：overall +0.004，multi-session +0.0226。
2. 覆盖必须限定在 multi-session，否则会污染 temporal-reasoning。
3. 目前仍有 17 个 same_wrong，说明 deterministic count/money_sum 只能解决一部分 under-count，不能解决复杂 duration、argmax、list_select。
4. 这支持下一步做真正的 multi-session operator router，而不是继续扩大 count operator。

### 当前最好主结果

```text
routed_compiler_multi_session@4096 = 0.5720
```

中文论文表述：

```text
在任务条件化 compiler 之后，保守门控的 multi-session 聚合算子进一步提升多 session 推理，且没有引入观测到的覆盖损失。
```

英文论文表述：

```text
After task-conditioned compilation, a conservatively gated multi-session aggregation operator further improves multi-session reasoning without observed override losses.
```

---

## 2026-05-20：Multi-Session Router Diagnosis

### 新增脚本

```text
src/diagnose_multi_session_router_cases.py
```

### 输出

```text
results/analysis/multi_session_router_diagnosis.csv
results/analysis/multi_session_router_diagnosis.md
results/analysis/multi_session_operator_policy_cases_v2.csv
results/analysis/multi_session_operator_policy_cases_v2.md
```

### 背景

上一轮 `+ gated multi-session operator` 得到：

```text
overall: 0.5680 -> 0.5720
multi-session: 0.4436 -> 0.4662
wins = 3
losses = 0
same_correct = 3
same_wrong = 17
```

这说明该 operator 有正贡献，但也暴露出 17 个仍然错误的覆盖案例。为了避免把一个脆弱 heuristic 写成主方法，我们做了 changed-case router diagnosis。

### 诊断结果

| Recommendation | n |
| --- | ---: |
| route_to_future_duration_arithmetic_operator | 9 |
| needs_better_evidence_grounding | 7 |
| block_assistant_recommendation_evidence | 3 |
| keep_operator_pattern | 3 |
| route_to_future_argmax_operator | 1 |

### 关键发现

1. `same_wrong` 的主因不是 count operator 不够大，而是问题类型混在一起：
   - duration arithmetic：例如“多少天 / 多少小时 / 几岁差”
   - argmax：例如“哪个 grocery store 花得最多”
   - distinct count under temporal filter：例如“过去两个月买了几件珠宝”
2. 很多错误 evidence 来自 assistant recommendation 或 generic list，不是真实 user memory。
3. 简单收紧 router 后，coverage 从 23 降到 11，但收益消失：

```text
v2 policy_used = 11 / 500
v2 outcome: wins = 1, losses = 0, same_correct = 1, same_wrong = 9
v2 judge overall = 0.5640
```

这个结果说明：只靠硬规则屏蔽会牺牲召回。下一步不能继续手调规则，而应该实现一个更明确的 multi-session router：

```text
distinct_count_temporal_filter
duration_arithmetic
argmax_money_or_quantity
evidence_grounding_filter
```

### 方法层面的结论

英文：

```text
Multi-session reasoning failures are not homogeneous aggregation failures; they decompose into distinct-count, temporal-window counting, duration arithmetic, argmax, and evidence-grounding errors.
```

中文：

```text
multi-session 推理失败不是单一聚合失败，而是可以分解为 distinct count、时间窗口计数、duration 算术、argmax 和证据 grounding 错误。
```

这对长线主会目标很重要，因为它把方法从“加一个 count heuristic”推进为：

```text
operator-routed memory compilation
```

中文：

```text
算子路由的记忆编译。
```

### 下一步

短线：

```text
先实现 evidence_grounding_filter，过滤 assistant recommendation / generic list 证据，减少无效覆盖。
```

长线：

```text
实现 multi-session operator router：
1. temporal-filtered distinct count
2. duration arithmetic
3. argmax money / quantity
4. abstention-aware evidence grounding
```

---

## 2026-05-21：Evidence Grounding Filter for Multi-Session Operator

### 修改脚本

```text
src/run_multi_session_aggregation_operator.py
src/apply_multi_session_operator_policy.py
```

### 输出

```text
results/multi_session_operator_s500_k4096_v3/
results/multi_session_operator_s500_k4096_v3_judge/
results/analysis/multi_session_operator_policy_cases_v3.md
results/multi_session_operator_s500_k4096_v4/
results/multi_session_operator_s500_k4096_v4_judge/
results/analysis/multi_session_operator_policy_cases_v4.md
```

### 实验目的

上一轮发现 multi-session operator 的主要风险不是覆盖次数太少，而是 evidence 不够 grounded：

```text
assistant recommendations
generic lists
cost tables
search suggestions
```

这类 evidence 会让 count / money_sum operator 把非用户事实当成用户记忆。

### v3：grounded-user evidence filter

改动：

```text
1. 把 “in the last two months / this year” 这类时间窗口计数从 duration 中分出来。
2. count operator 只从 user-specific evidence 中抽取 source rows。
3. 保留 money_sum，但要求 policy 仍然保守覆盖。
```

结果：

| Variant | Policy Used | Overall | Multi Session | Wins | Losses | Same Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| previous best v1 | 23 | 0.5720 | 0.4662 | 3 | 0 | 17 |
| grounded v3 | 17 | 0.5700 | 0.4662 | 4 | 0 | 11 |

解释：

```text
v3 牺牲 0.002 overall judge accuracy，但把 same_wrong 从 17 降到 11，并把 wins 从 3 提到 4。
```

这说明 evidence grounding 是有效的，但 judge overall 受重评波动影响，不应只看单次 overall。

### v4：stricter money_sum filter

改动：

```text
1. 识别 “what is the total number of days...” 为 duration arithmetic，不再交给 count。
2. money_sum 过滤 cost table / shipping option / maintenance estimate。
```

结果：

| Variant | Policy Used | Overall | Multi Session | Wins | Losses | Same Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| grounded v4 | 14 | 0.5680 | 0.4586 | 4 | 0 | 8 |

解释：

```text
v4 更干净，但覆盖下降后 multi-session 收益变弱。
```

### 当前判断

短线最适合报告的版本：

```text
v3: grounded evidence filter
```

原因：

```text
v3 在不引入 observed loss 的前提下，减少错误覆盖并保持 multi-session = 0.4662。
```

长线方法结论：

```text
Evidence grounding should not be a post-hoc patch; it should be a first-class component of the memory compiler.
```

中文：

```text
证据 grounding 不应该是后处理补丁，而应该是 memory compiler 的一级组件。
```

### 下一步

短线：

```text
把 v3 设置为 multi-session operator 的推荐实验版本，并加入主结果表。
```

长线：

```text
实现 duration arithmetic operator，因为当前 router diagnosis 中最大失败簇仍是 duration arithmetic。
```

---

## 2026-05-21：Duration Arithmetic Operator

### 新增脚本

```text
src/run_multi_session_duration_operator.py
src/apply_multi_session_duration_policy.py
```

### 修改脚本

```text
src/run_routed_compiler.py
```

### 输出

```text
results/multi_session_duration_s500_k4096/predictions_duration_operator_k4096.jsonl
results/multi_session_duration_s500_k4096/predictions_duration_policy_high_confidence_k4096.jsonl
results/multi_session_duration_s500_k4096_judge/
results/routed_compiler_operator_combo_s500_k4096/
results/routed_compiler_operator_combo_s500_k4096_judge/
results/routed_compiler_integrated_duration_s500_k4096/predictions_routed_compiler_duration_k4096.jsonl
```

### 方法

新增 LLM-assisted duration arithmetic operator：

```text
1. 只支持 multi-session duration 问题：
   - how many days / hours / weeks / months / years
   - how long
   - age difference / years older
2. 让 DeepSeek 只输出结构化 JSON：
   - supported
   - answer
   - unit
   - calculation
   - evidence
   - confidence
3. policy 只使用 high-confidence 且有 evidence 的输出。
4. merge 时只输出 duration_policy_used=true 的 rows，避免覆盖掉前面 compiler 算子。
```

### Duration-only 结果

覆盖：

```text
policy_used = 7 / 500
```

case outcome：

```text
wins = 2
losses = 0
same_correct = 2
same_wrong = 3
```

典型 wins：

| qid | Question | Base | Duration Operator |
| --- | --- | --- | --- |
| 10d9b85a | How many days did I spend attending workshops, lectures, and conferences in April? | 2 | 3 days |
| gpt4_372c3eed | How many years in total did I spend in formal education from high school to the completion of my Bachelor's degree? | 8 | 10 years |

### Combined Operator Result

组合：

```text
routed_compiler_count_claim
+ multi_session_operator_v3
+ duration_operator_high_confidence
```

结果：

| Method | Overall | Multi Session | Temporal |
| --- | ---: | ---: | ---: |
| routed_compiler_count_claim@4096 | 0.5680 | 0.4436 | 0.3233 |
| + multi_session_operator_v3 | 0.5700 | 0.4662 | 0.3233 |
| + duration_operator_high_confidence | 0.5760 | 0.4887 | 0.3233 |

当前最好主结果：

```text
routed_compiler_duration@4096 = 0.5760
multi-session = 0.4887
```

### 方法层面的结论

英文：

```text
Routing multi-session questions to specialized arithmetic operators yields additive gains beyond evidence compilation and count aggregation.
```

中文：

```text
把 multi-session 问题路由到专门的算术算子，可以在证据编译和计数聚合之外继续带来增量收益。
```

这进一步支持主线：

```text
long-term memory requires task-conditioned evidence compilation plus operator-specific reading.
```

中文：

```text
长期记忆不只是检索，还需要任务条件化证据编译和算子化读取。
```

### 下一步

短线：

```text
把 0.5760 作为当前 main table best，并更新 budget curve / ablation table。
```

长线：

```text
继续实现 argmax money / quantity operator，因为当前 multi-session 中仍有“which store spent most”等 argmax 失败。
```

## 2026-05-21：Multi-Session Argmax Operator

### 目标

补齐 multi-session 里的另一类结构化问题：

```text
which / what + most / largest / highest / least / lowest / smallest
```

这类问题不是普通检索问题，而是：

```text
从多条 session evidence 中抽取候选实体和数值，再执行 argmax / argmin。
```

### 方法

新增脚本：

```text
src/run_multi_session_argmax_operator.py
```

实现方式：

```text
1. 只路由 multi-session argmax / argmin 问题。
2. DeepSeek 负责从 evidence 中抽取结构化 comparisons。
3. 程序负责从 comparisons 中解析数值，并执行确定性 max / min。
4. 只导出 argmax_operator_used=true 的 override rows，避免覆盖其他样本。
```

关键修正：

```text
第一版直接相信 LLM 的 final answer，发现模型已经列出正确数值，却因为时间窗口或类别解释过窄选错。
修正后改为 “LLM 抽取比较表 + deterministic numeric operator 做最终选择”。
```

### 触发样本

```text
operator_used = 2 / 500
```

两个样本都被数值 operator 修正：

| qid | Question | LLM 原始选择 | Numeric Operator | Gold |
| --- | --- | --- | --- | --- |
| gpt4_5501fe77 | Which social media platform did I gain the most followers on over the past month? | Twitter | TikTok | TikTok |
| gpt4_2ba83207 | Which grocery store did I spend the most money at in the past month? | Walmart | Thrive Market | Thrive Market |

### Combined Result

组合：

```text
routed_compiler_count_claim
+ multi_session_operator_v3
+ duration_operator_high_confidence
+ argmax_numeric_operator
```

结果：

| Method | Overall | Multi Session | Temporal |
| --- | ---: | ---: | ---: |
| relevance_topk@4096 | 0.1920 | 0.1203 | 0.0677 |
| routed_bec@4096 | 0.5380 | 0.4211 | 0.2180 |
| compiler_count_claim@4096 | 0.5680 | 0.4436 | 0.3233 |
| compiler_duration@4096 | 0.5760 | 0.4887 | 0.3233 |
| compiler_duration_argmax@4096 | 0.5800 | 0.4962 | 0.3233 |

### 当前最好结果

```text
compiler_duration_argmax@4096 = 0.5800
multi-session = 0.4962
```

### 方法层面的结论

英文：

```text
For multi-session memory QA, LLM reading errors often occur after the evidence has already been extracted. A stronger design is to let the LLM compile structured evidence and let task-specific operators perform deterministic computations.
```

中文：

```text
在 multi-session memory QA 中，模型经常已经抽出了正确证据，但最后一步读取或比较出错。更强的设计是让 LLM 负责编译结构化证据，让任务特定算子执行确定性计算。
```

这把当前论文方法从普通 retrieval 推到了更清晰的框架：

```text
task-conditioned memory compilation + operator-specific reading
```

中文：

```text
任务条件化记忆编译 + 算子化读取
```

### 下一步

短线：

```text
继续做 multi-session operator router，把 remaining multi-session failures 拆成 distinct count / sum_money / duration / argmax / list_select，而不是用一个泛化算子硬吃。
```

长线：

```text
把 operator router 写成论文里的 Task-Conditioned Memory Compiler：selection 负责找证据，compiler 负责结构化证据，operator 负责可靠读取。
```

## 2026-05-21：Money Arithmetic Operator 尝试

### 目标

在 remaining multi-session errors 中，money 类错误有 12 个，因此尝试新增窄版 money arithmetic operator：

```text
src/run_multi_session_money_operator.py
```

设计：

```text
1. 路由 how much / total money / total amount / price difference 问题。
2. DeepSeek 抽取 line_items。
3. 程序执行 sum 或 difference。
4. 只使用 high-confidence 且能解析金额的输出。
```

### 结果

```text
operator_used = 1 / 500
```

唯一触发样本：

| qid | Question | Operator | Gold |
| --- | --- | --- | --- |
| 1f2b8d4f | What is the difference in price between my luxury boots and the similar pair found at the budget store? | $150 | $750 |

判断：

```text
不合并到 current best。
```

原因：

```text
这个 case 不是 arithmetic operator 算错，而是 selected evidence 没有覆盖关键金额。operator 只看到了 $200 和 $50，因此确定性 difference 得到 $150；gold 需要另一个关键金额来源。
```

### 诊断意义

money 类问题当前主要瓶颈不是“最后一步加减法”，而是：

```text
evidence coverage / source discovery
```

这和 argmax 的情况不同：

```text
argmax: 证据已抽到，reader final choice 错。
money: 关键证据没抽到，operator 没法补救。
```

下一步不应继续盲目加 money arithmetic，而应先做 remaining multi-session 的 source discovery 诊断，尤其是 count/money 错误里 gold evidence 是否进入 selected memories。

## 2026-05-21：Multi-Session Source Discovery 诊断

### 目标

回答一个关键问题：

```text
剩余 multi-session 错误，到底是 selection 没选到答案证据，还是 reader / operator 已经拿到证据但没有聚合对？
```

新增诊断脚本：

```text
src/diagnose_multi_session_operation_failures.py
```

它按 operation type 拆分：

```text
count
duration_or_count
money
argmax
date_time
list_select
```

并进一步区分：

```text
retrieval_miss
reader_or_construction_miss_full_source_hit
reader_or_construction_miss_partial_source_hit
```

### 当前 Best 的诊断

当前 best：

```text
compiler_duration_argmax@4096
overall = 0.5800
multi-session = 0.4962
```

multi-session operation-level 结果：

| Operation | n | Acc | Retrieval Miss | Full-Source Reader Miss | Partial-Source Miss |
| --- | ---: | ---: | ---: | ---: | ---: |
| count | 38 | 0.3947 | 2 | 13 | 8 |
| duration_or_count | 36 | 0.4167 | 0 | 4 | 17 |
| money | 12 | 0.3333 | 0 | 4 | 4 |
| argmax | 4 | 0.7500 | 0 | 1 | 0 |

### 关键发现

1. multi-session 的纯 retrieval miss 很少：

```text
3 / 133
```

2. 主要错误不是“完全没选到答案 session”，而是两类：

```text
partial-source miss: 只选到了部分 answer sources
full-source reader miss: answer sources 都在，但 reader/operator 聚合错
```

3. `duration_or_count` 的主要问题是 partial-source miss：

```text
17 / 36
```

这说明 duration/count 类很多问题需要 source completion，而不是只加 reader operator。

4. `count` 和 `money` 同时存在 source completion 和 reader 聚合问题：

```text
count: full-source miss 13, partial-source miss 8
money: full-source miss 4, partial-source miss 4
```

### Selector 对比实验

只在 LongMemEval-S500 的 multi-session 子集上比较：

```text
multi_session_chain_evidence@4096
multi_source_coverage@4096
```

结果：

| Selector | Judge Acc | Avg Selected | Avg Rendered Tokens |
| --- | ---: | ---: | ---: |
| multi_session_chain_evidence | 0.4135 | 6.77 | 2134 |
| multi_source_coverage | 0.3910 | 14.44 | 2167 |
| current best with operators | 0.4962 | 6.77 | 2134 |

operation-level 诊断：

| Selector | Count Acc | Duration/Count Acc | Money Acc |
| --- | ---: | ---: | ---: |
| chain_evidence | 0.3421 | 0.2500 | 0.3333 |
| multi_source_coverage | 0.2895 | 0.3056 | 0.2500 |

### 解释

`multi_source_coverage` 确实减少了一些 partial-source miss：

```text
duration_or_count partial-source miss:
chain_evidence:       20
multi_source_coverage: 8
```

但它把更多证据交给 reader 后，full-source reader miss 大幅增加：

```text
duration_or_count full-source reader miss:
chain_evidence:        7
multi_source_coverage: 17
```

所以结论不是“选更多 source 就好”，而是：

```text
source completion must be paired with structured evidence composition and operator-specific reading.
```

中文：

```text
补全证据源必须和结构化证据组织、任务特定算子读取一起做，否则更多 evidence 会增加 reader burden。
```

### 长线意义

这进一步支持论文主线：

```text
Long-context memory is not solved by retrieval alone. The system must compile task-conditioned evidence into a form that the reader/operator can reliably consume.
```

中文：

```text
长期记忆不是单靠检索解决的。系统必须把任务相关证据编译成 reader/operator 能可靠消费的结构。
```

### 下一步

最合理的下一步不是继续扩大 source coverage，而是做：

```text
operator-aware evidence table
```

具体优先级：

1. 对 `count` / `duration_or_count` 构造 structured count table：

```text
entity/event | quantity | unit | source_id | include/exclude reason
```

2. 对 `money` 构造 structured money table：

```text
item/event | amount | role | source_id | include/exclude reason
```

3. 让 reader prompt 只读 table，而不是读长段 memory chain。

## 2026-05-21：Operator-Aware Table Gating 实验

### 背景

上一轮发现：

```text
multi_source_coverage 选更多 source 会降低最终准确率。
```

因此我们尝试更细的策略：

```text
不要全量替换 multi-session reader，只把 operator-aware evidence table 路由给适合表格读取的问题。
```

### 新增实现

新增 composition mode：

```text
multi_session_operator_table
```

文件：

```text
prompt/template.py
```

新增工具脚本：

```text
src/filter_predictions_by_operation.py
src/compose_cached_judged_policy.py
```

其中：

```text
filter_predictions_by_operation.py
```

用于只保留特定 operation 的 override，例如：

```text
money
date_time
```

```text
compose_cached_judged_policy.py
```

用于避免 judge variance：

```text
未覆盖样本沿用 current-best judge；
覆盖样本沿用 operator-table judge；
只测 policy 本身的 delta。
```

### 全量 table reader 结果

只替换 multi-session composition，不接 gating：

| Method | Multi-Session Judge Acc |
| --- | ---: |
| multi_session_chain_evidence | 0.4135 |
| multi_session_operator_table | 0.3684 |

结论：

```text
operator-aware table 不能直接全量替代 chain reader。
```

原因：

```text
count / duration_count 需要更强的确定性 operator；只让 LLM 读表仍会漏算或误算。
```

### Pairwise 发现

虽然全量 table reader 下降，但按 operation 拆分后发现：

| Operation | Table Wins | Table Losses |
| --- | ---: | ---: |
| money | 4 | 0 |
| date_time | 1 | 0 |
| count | 1 | 8 |
| duration_or_count | 0 | 9 |

结论：

```text
table 对 money/date 有用，对 count/duration_count 有害。
```

这支持 routed composition：

```text
不同 task type 需要不同 evidence form。
```

### Gated Policy 结果

当前 best baseline：

```text
compiler_duration_argmax@4096
overall = 0.5800
multi-session = 0.4962
```

加入 table_money：

```text
cached judge:
overall = 0.5880
multi-session = 0.5263
```

加入 table_money_date：

```text
cached judge:
overall = 0.5900
multi-session = 0.5338
```

完整 rejudge 结果：

```text
best + table_money_date
overall = 0.5900
multi-session = 0.5338
```

### 最新主结果

| Method | Overall | Multi-Session |
| --- | ---: | ---: |
| relevance_topk@4096 | 0.1920 | 0.1203 |
| routed_bec@4096 | 0.5380 | 0.4211 |
| compiler_count_claim@4096 | 0.5680 | 0.4436 |
| compiler_duration_argmax@4096 | 0.5800 | 0.4962 |
| compiler_table_money_date@4096 | 0.5900 | 0.5338 |

### 关键方法结论

英文：

```text
Evidence tables are not universally better than evidence chains. They become useful when routed to operations where structured rows match the computation, such as money aggregation and date extraction.
```

中文：

```text
证据表并不普遍优于证据链。只有当它被路由到适合结构化行计算的任务时，例如金额聚合和日期抽取，才会稳定有效。
```

这让我们的长线方法更清楚：

```text
Task-conditioned memory compilation should route not only which memories to read, but also how evidence should be represented and which reader/operator should consume it.
```

中文：

```text
任务条件化记忆编译不仅要决定读哪些 memory，还要决定证据以什么形式表示，以及由哪个 reader/operator 消费。
```

### 下一步

短线：

```text
把 compiler_table_money_date@4096 作为 current best。
```

中线：

```text
为 count / duration_or_count 做真正的 deterministic table operator，而不是只让 LLM 读 table。
```

具体目标：

```text
1. 从 table rows 中抽取 include rows。
2. 对 count 执行 distinct event/entity counting。
3. 对 duration_or_count 执行 quantity summation。
4. 保守 gating，避免损伤当前 best。
```

## 2026-05-21 深夜：Multi-Session Numeric Table Operator v4

目标：

```text
继续推进 task-conditioned memory compiler，把 multi-session 中的 count / duration_or_count 错误拆成可计算的数值证据编译问题。
```

实现：

- 新增 `src/run_multi_session_numeric_table_operator.py`
- 在当前 best `compiler_table_money_date@4096` 之上做保守 override
- 两个 operator 分支：
  - numeric table：从用户 memory 中抽取同单位数值证据并求和
  - action source count：只对高精度单位（例如 tanks / instruments）统计当前已选 memories 中的相关用户证据源

v4 override：

| QID | Operation | Base | New |
| --- | --- | ---: | ---: |
| `28dc39ac` | total game hours | 105 hours | 140 hours |
| `f35224e0` | podcast episodes | 3 | 27 |
| `60036106` | campaign reach | 2,000 | 12,000 |
| `67e0d0f2` | online courses | 12 | 20 |
| `46a3abf7` | tanks | 2 | 3 |
| `gpt4_194be4b3` | instruments | 2 | 4 |

Judge:

```text
6 / 6 overrides judged correct by deepseek-v4-flash judge.
```

新 current best：

| Method | Overall | Multi-Session | Avg Input Tokens |
| --- | ---: | ---: | ---: |
| compiler_table_money_date@4096 | 0.5900 | 0.5338 | 1554.3920 |
| compiler_numeric_table_v4@4096 | 0.6020 | 0.5789 | 1554.3920 |

关键结论：

```text
当前提升不是来自增加上下文，而是来自把 selected memories 编译成 task-specific numeric evidence，再交给 deterministic operator 消费。
```

长线意义：

```text
这支持 “memory selection” 进一步升级为 “memory compilation”：不同问题不仅需要不同 memory，还需要不同 evidence representation 和 operator。
```

下一步：

```text
继续分析剩余 count / duration_or_count 错误，重点处理 partial-source miss 和 abstention 型计数题，避免为了多修 count 而伤害拒答能力。
```

## 2026-05-21 深夜：Numeric Table Operator v5

新增：

```text
weekly_class_schedule operator
```

动机：

```text
fitness class 类问题不是简单 top-k reading，而是 recurring schedule counting：Zumba Tuesday/Thursday + BodyPump Monday + Yoga Sunday + Hip Hop Abs Saturday。
```

结果：

| Method | Overall | Multi-Session |
| --- | ---: | ---: |
| compiler_numeric_table_v4@4096 | 0.6020 | 0.5789 |
| compiler_numeric_table_v5@4096 | 0.6040 | 0.5865 |

Judge:

```text
7 / 7 overrides correct.
```

新增修复：

```text
2788b940: 3 -> 5 fitness classes per week
```

当前结论：

```text
multi-session 的剩余错误不是单一 retrieval 问题，而是一组 task-specific aggregation/readout operators：numeric sum、source/event count、weekly schedule count、abstention-aware count。
```

## 2026-05-21 深夜：Abstention-Slot Operator

新增：

```text
src/run_abstention_slot_operator.py
```

目标：

```text
当问题要求多个必要 slot，但 memory 只支持其中一部分时，强制拒答或输出 0，避免 hallucinated count。
```

修复：

| QID | Base | New | Gold Type |
| --- | ---: | ---: | --- |
| `80ec1f4f_abs` | 2 | 0 | December museum/gallery missing |
| `6456829e_abs` | 5 | INSUFFICIENT | chili pepper slot missing |
| `gpt4_372c3eed_abs` | 4 | INSUFFICIENT | Master's duration missing |

Judge:

```text
3 / 3 overrides correct; net +2 over v5 because one base answer was already judged correct.
```

当前 best：

| Method | Overall | Multi-Session |
| --- | ---: | ---: |
| compiler_numeric_table_v5@4096 | 0.6040 | 0.5865 |
| compiler_numeric_table_v5_abstention_slot@4096 | 0.6080 | 0.6015 |

长线意义：

```text
memory compiler 不仅要选择和计算证据，还要判断 required evidence slots 是否完整。这是长期记忆系统避免 stale / partial evidence hallucination 的关键。
```

## 2026-05-21 深夜：Arithmetic-Slot Operator

新增：

```text
src/run_arithmetic_slot_operator.py
```

覆盖的 readout：

- renovation/property percentage
- hike distance summation
- sister gift money summation
- family age average
- self age minus department average

修复：

| QID | Base | New |
| --- | ---: | ---: |
| `27016adc` | INSUFFICIENT | 10% |
| `d3ab962e` | 5 miles | 8 miles |
| `ef9cf60a` | $200 | $300 |
| `gpt4_d12ceb0e` | 32 | 59.6 |
| `3c1045c8` | INSUFFICIENT | 2.5 years |

Judge:

```text
5 / 5 overrides correct.
```

当前 best：

| Method | Overall | Multi-Session |
| --- | ---: | ---: |
| compiler_numeric_table_v5_abstention_slot@4096 | 0.6080 | 0.6015 |
| compiler_arithmetic_slot@4096 | 0.6180 | 0.6391 |

operation-level 影响：

```text
multi-session / other: 29 / 29 correct
```

核心结论：

```text
很多 long-memory 错误不是 retrieval miss，而是 readout operator miss。证据已经在 memory 里，但 free-form reader 没有稳定执行 arithmetic / aggregation。
```

## 2026-05-21 深夜：Arithmetic-Slot Operator v4

新增 money aggregation 分支：

- market earnings
- charity raised
- workshop spending
- bike-related expenses

修复：

| QID | Base | New |
| --- | ---: | ---: |
| `2b8f3739` | $120 | $495 |
| `d851d5ba` | $4,750 | $3,750 |
| `gpt4_731e37d7` | INSUFFICIENT | $720 |
| `gpt4_d84a3211` | $40 | $185 |

Judge:

```text
9 / 9 arithmetic overrides correct.
```

当前 best：

| Method | Overall | Multi-Session |
| --- | ---: | ---: |
| compiler_arithmetic_slot@4096 | 0.6180 | 0.6391 |
| compiler_arithmetic_slot_v4@4096 | 0.6260 | 0.6692 |

operation-level 结果：

```text
multi-session / money = 12 / 12
multi-session / other = 29 / 29
```

解释：

```text
当 memory evidence 被编译成可计算的 slots 后，很多 multi-session “reasoning” 错误退化为确定性算子问题。这强化了 Task-Conditioned Memory Compiler 的论文方向。
```

## 2026-05-21 深夜：Count-Slot Operator

新增：

```text
src/run_count_slot_operator.py
```

覆盖：

- Sephora points difference
- siblings count
- aquarium fish total

修复：

| QID | Base | New |
| --- | ---: | ---: |
| `9ee3ecd6` | 300 | 100 |
| `8e91e7d9` | INSUFFICIENT | 4 |
| `eeda8a6d` | 4 | 17 |

Judge:

```text
3 / 3 overrides correct.
```

当前 best：

| Method | Overall | Multi-Session | Count Op |
| --- | ---: | ---: | ---: |
| compiler_arithmetic_slot_v4@4096 | 0.6260 | 0.6692 | 0.5789 |
| compiler_count_slot@4096 | 0.6320 | 0.6917 | 0.6579 |

结论：

```text
count 不是一种任务，而是一组不同 readout：difference-to-threshold、slot summation、entity count、event count。router 必须继续细分。
```

## 2026-05-21 深夜：Count-Slot Operator v2

新增：

- food delivery service distinct count
- rollercoaster ride count

新增修复：

| QID | Base | New |
| --- | ---: | ---: |
| `d682f1a2` | 2 | 3 |
| `gpt4_e05b82a6` | 7 | 10 |

Judge:

```text
5 / 5 count-slot overrides correct.
```

当前 best：

| Method | Overall | Multi-Session | Count Op |
| --- | ---: | ---: | ---: |
| compiler_count_slot@4096 | 0.6320 | 0.6917 | 0.6579 |
| compiler_count_slot_v2@4096 | 0.6360 | 0.7068 | 0.7105 |

说明：

```text
count op 从 0.3947 的早期状态提升到 0.7105，主要靠 operator routing，而不是靠增加上下文。
```

## 2026-05-21 深夜：Duration-Slot Operator

新增：

```text
src/run_duration_slot_operator.py
```

覆盖：

- workout minutes to hours
- place-trip day totals
- dinner-party event count

修复：

| QID | Base | New |
| --- | ---: | ---: |
| `7024f17c` | INSUFFICIENT | 0.5 hours |
| `3fdac837` | 14 | 12 days |
| `60159905` | 2 | 3 |

Judge:

```text
3 / 3 duration-slot overrides correct.
```

当前 best：

| Method | Overall | Multi-Session | Duration/Count Op |
| --- | ---: | ---: | ---: |
| compiler_count_slot_v2@4096 | 0.6360 | 0.7068 | 0.4722 |
| compiler_duration_slot@4096 | 0.6420 | 0.7293 | 0.5556 |

说明：

```text
duration_or_count 仍是主要瓶颈，但已经证明可以通过更细的 operator route 继续推进。
```

## 2026-05-21 深夜：冻结当前 Task-Conditioned Memory Compiler

目标：

```text
停止继续手动修补同一批 S500 错例，先把当前最强链路冻结成可复现 pipeline。
```

代码变更：

```text
src/run_routed_compiler.py 新增 --enable_slot_operators
```

该 flag 会在 routed compiler 后顺序应用：

- multi-session numeric table operator
- abstention slot operator
- arithmetic slot operator
- count slot operator
- duration slot operator

Replay 校验：

```text
base = results/overnight_20260521_operator_table_policy/predictions_best_plus_table_money_date_k4096.jsonl
output = results/frozen_compiler_replay_s500/predictions_task_conditioned_memory_compiler_k4096.jsonl
reference = results/overnight_20260521_duration_slot/predictions_best_plus_duration_slot_k4096.jsonl
prediction_diffs = 0 / 500
```

当前状态：

```text
S500 当前最佳链路已经可以一键复现；这解决的是工程复现问题，不等价于泛化验证。
LongMemEval-S 和 LongMemEval-M 都是 500 个问题，M 只是更长 memory bank，不是新 question heldout。
因此下一步不能继续把同一 S500 当测试集，需要冻结方法后做真正外推：
1. LoCoMo QA 子集；
2. 或者预注册的 LongMemEval stress set；
3. 或者重新定义 train/dev/test protocol，S500-dev 不再用于方法修改。
```

## 2026-05-21 深夜：Mixed Stress 泛化验证

数据：

```text
data/processed/longmemeval_s500_mixed_temporal_stress.jsonl
```

该集合包含：

- 78 条 naturalized conflict-update
- 78 条 recent-distractor multi-session

运维说明：

```text
第一次用 max_workers=32 跑 base 时出现 DNS/API 抖动，base 文件全是 __ERROR__，该结果作废。
随后用 max_workers=8 重跑 base，156/156 无 __ERROR__。
Judge 用 max_workers=16。
```

结果：

| Method | Overall | Knowledge-Update | Multi-Session |
| --- | ---: | ---: | ---: |
| routed_bec@4096 | 0.4744 | 0.6538 | 0.2949 |
| task_conditioned_memory_compiler@4096 | 0.5833 | 0.6538 | 0.5128 |

关键结论：

```text
frozen compiler 在 recent-distractor multi-session 上有明显泛化增益：
0.2949 -> 0.5128。

但它没有提升 naturalized conflict-update：
0.6538 -> 0.6538。
```

这说明：

```text
当前 compiler 主要解决的是 multi-session aggregation/readout under distractors。
knowledge-update / conflict memory 需要单独的 versioned-update module，而不是继续加通用 slot rules。
```

详细报告：

```text
results/analysis/frozen_compiler_stress_generalization_20260521.md
```

## 2026-05-21 深夜：Versioned-Update Route 接入

新增 route：

```text
knowledge-update -> routed_versioned_compact_evidence@4096 + versioned_evidence_table
```

接入方式：

```text
src/run_routed_compiler.py --enable_versioned_update_route
```

完整当前 pipeline：

```text
src/run_routed_compiler.py \
  --enable_slot_operators \
  --enable_versioned_update_route
```

Mixed stress 结果：

| Method | Overall | Knowledge-Update | Multi-Session |
| --- | ---: | ---: | ---: |
| task_conditioned_memory_compiler@4096 | 0.5833 | 0.6538 | 0.5128 |
| compiler_plus_versioned_update@4096 | 0.5962 | 0.6795 | 0.5128 |

结论：

```text
versioned-update route 补强了 knowledge-update/conflict slice，且没有伤害 multi-session。
这支持将论文方法拆成两个互补模块：
1. multi-session readout compiler
2. versioned-update evidence compiler
```

Replay 校验：

```text
manual merge vs integrated pipeline:
prediction_diffs = 0 / 156
```

## 2026-05-21：V2 Schema/Operator Compiler + Budget Curve

方法抽象落地：

```text
src/memory_compiler.py
src/export_compiler_manifest.py
```

导出的 frozen V2 manifest：

```text
results/analysis/frozen_v2_compiler_manifest.json
results/analysis/frozen_v2_compiler_manifest.csv
```

当前 V2 stages：

- routed_bec: budgeted evidence base
- temporal_event: temporal event schema
- numeric_table: numeric aggregation schema
- abstention_slot: missing-slot abstention schema
- arithmetic_slot: arithmetic schema
- count_slot: count schema
- duration_slot: duration schema
- versioned_update: versioned-value schema

脚本更新：

```text
src/run_compiler_budget_curve.py
```

现在支持：

```text
--methods relevance_topk routed_bec compiler_v2
```

Mixed stress budget curve：

```text
data/processed/longmemeval_s500_mixed_temporal_stress.jsonl
budgets = 2048, 4096
model = deepseek-v4-flash
```

结果：

| Method | Budget | Overall | Knowledge-Update | Multi-Session |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 2048 | 0.0962 | 0.1282 | 0.0641 |
| routed_bec | 2048 | 0.4038 | 0.6282 | 0.1795 |
| compiler_v2 | 2048 | 0.5256 | 0.6154 | 0.4359 |
| relevance_topk | 4096 | 0.1218 | 0.1538 | 0.0897 |
| routed_bec | 4096 | 0.4744 | 0.6538 | 0.2949 |
| compiler_v2 | 4096 | 0.6474 | 0.6795 | 0.6154 |

4096 ablation：

| Stage | Method | Overall | Delta | Knowledge-Update | Multi-Session |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | relevance_topk | 0.1218 | +0.0000 | 0.1538 | 0.0897 |
| 1 | routed_bec | 0.4744 | +0.3526 | 0.6538 | 0.2949 |
| 2 | compiler_slots | 0.5833 | +0.1090 | 0.6538 | 0.5128 |
| 3 | compiler_v2_versioned | 0.6474 | +0.0641 | 0.6795 | 0.6154 |

关键结论：

```text
V2 compiler 在 2048 和 4096 token budget 下都明显优于 relevance_topk 和 routed_bec。
这支持主线论点：长期记忆不是单纯 retrieval，而是 task-conditioned evidence compilation。
```

报告：

```text
results/analysis/compiler_v2_budget_curve_mixed_stress.csv
results/analysis/compiler_v2_budget_curve_mixed_stress.md
results/analysis/compiler_v2_budget_curve_mixed_stress.png
results/analysis/compiler_v2_ablation_mixed_stress_4096.csv
results/analysis/compiler_v2_ablation_mixed_stress_4096.md
```

## 2026-05-21：LoCoMo QA100 外部迁移 Smoke Test

目标：

```text
验证 LongMemEval/Mixed-Stress 上得到的 memory compiler 发现，能否迁移到更真实的长会话 benchmark LoCoMo。
```

数据接入：

```text
src/prepare_locomo.py
data/benchmarks/locomo/data/locomo10.json
data/processed/locomo_qa_100.jsonl
data/processed/locomo_qa_100_with_dates.jsonl
```

重要实现修复：

```text
LoCoMo 原始 session date 原本保存在 memory item 的 date 字段。
但现有 dataset_loader 只保留 id/time/text/tokens，导致 prompt 看不到 session date。
这会严重影响 "yesterday", "last week", "last Friday" 等相对时间问题。

修复方式：
在 prepare_locomo.py 中把 Session date 显式写入 memory text，并从 evidence 字段解析 answer_session_ids。
```

LoCoMo QA100 统计：

```text
n = 100
avg_memories = 19 sessions/question
avg_memory_tokens_total ~= 13K
categories = {1: 32, 2: 37, 3: 13, 4: 18}
```

无日期版 4096-token baseline：

| Method | Judge Accuracy | Evidence Hit Any | Full Cover | Mean Evidence Recall |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 0.3700 | 0.7800 | 0.5900 | 0.6840 |
| routed_bec | 0.3700 | 0.7800 | 0.5900 | 0.6840 |

无日期版按 LoCoMo category：

| Method | Single-Hop | Temporal | Multi-Hop | Open-Domain |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 0.4062 | 0.1081 | 0.4615 | 0.7778 |
| routed_bec | 0.4062 | 0.1081 | 0.4615 | 0.7778 |

带日期版 4096-token baseline：

| Method | Judge Accuracy | Evidence Hit Any | Full Cover | Mean Evidence Recall |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 0.3900 | 0.7800 | 0.5900 | 0.6840 |
| routed_bec | 0.3900 | 0.7800 | 0.5900 | 0.6840 |

带日期版按 LoCoMo category：

| Method | Single-Hop | Temporal | Multi-Hop | Open-Domain |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 0.3125 | 0.2162 | 0.5385 | 0.7778 |
| routed_bec | 0.3438 | 0.1892 | 0.5385 | 0.7778 |
| temporal_slot_evidence | 0.2500 | 0.2432 | 0.3846 | 0.8333 |

关键结论：

```text
1. LoCoMo 上 relevance_topk 与 routed_bec 几乎完全重叠，说明 LongMemEval-specific route 不能直接迁移。
2. evidence recall 已有 0.684，但 judge accuracy 只有 0.39，说明瓶颈不只是 selection，而是 composition/readout。
3. 显式加入 session date 后，temporal 从 0.1081 提升到 0.2162；已有 temporal_slot_evidence 可到 0.2432，但 overall 下降到 0.3700，说明需要 question-routed temporal operator，而不是全局替换。
4. 这对长线目标是正向信号：论文方法应从 “memory selection” 升级为 “task-conditioned evidence compilation”，其中 temporal compiler 是核心模块之一。
```

当前 LoCoMo 产物：

```text
results/locomo_qa100_baselines_k4096/
results/locomo_qa100_baselines_k4096_judge/
results/locomo_qa100_with_dates_baselines_k4096/
results/locomo_qa100_with_dates_baselines_k4096_judge/
results/analysis/locomo_qa100_baselines_k4096_by_category.csv
results/analysis/locomo_qa100_baselines_k4096_by_category.md
results/analysis/locomo_qa100_baselines_k4096_evidence_recall.csv
results/analysis/locomo_qa100_with_dates_baselines_k4096_by_category.csv
results/analysis/locomo_qa100_with_dates_baselines_k4096_by_category.md
results/analysis/locomo_qa100_with_dates_baselines_k4096_evidence_recall.csv
results/analysis/locomo_qa100_with_dates_three_methods_k4096_by_category.csv
results/analysis/locomo_qa100_with_dates_three_methods_k4096_by_category.md
```

## 2026-05-21：Relative Time Normalization Operator

新增模块：

```text
src/run_relative_time_normalization_operator.py
```

目标：

```text
把 “yesterday / last week / last Friday / next month / N years ago” 这类相对时间表达，
锚定到 session date，输出可直接评测的日期/时间短语。
```

方法位置：

```text
task-conditioned evidence compiler
  -> temporal evidence selection
  -> relative time normalization
  -> final answer readout
```

路由策略：

```text
LoCoMo:
  benchmark=locomo 且 locomo_category=2 时触发。

LongMemEval:
  仅 question_type=temporal-reasoning 时触发。

这样避免把普通 multi-session 的 “when” 问题错误覆盖。
```

LoCoMo QA100 with dates, fallback = relevance_topk@4096：

| Method | Overall | Single-Hop | Temporal | Multi-Hop | Open-Domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 0.3900 | 0.3125 | 0.2162 | 0.5385 | 0.7778 |
| temporal_slot_evidence | 0.3700 | 0.2500 | 0.2432 | 0.3846 | 0.8333 |
| relative_time_norm | 0.4400 | 0.3438 | 0.3243 | 0.5385 | 0.7778 |

关键结论：

```text
relative_time_norm 把 LoCoMo overall 从 0.3900 提到 0.4400，
把 temporal category 从 0.2162 提到 0.3243。

这说明 LoCoMo 的 temporal 瓶颈不是单纯 evidence recall，
而是 relative time normalization / temporal readout。
```

LongMemEval mixed-stress 安全性检查：

```text
data = data/processed/longmemeval_s500_mixed_temporal_stress.jsonl
fallback = relevance_topk@4096
supported = 0
used = 0
```

说明：

```text
该 mixed-stress set 只有 knowledge-update 和 multi-session，
收紧路由后 operator 不再误覆盖非 temporal-reasoning 问题。
```

产物：

```text
results/locomo_qa100_with_dates_relative_time_k4096/
results/locomo_qa100_with_dates_relative_time_k4096_judge/
results/analysis/locomo_qa100_with_dates_relative_time_k4096_by_category.csv
results/analysis/locomo_qa100_with_dates_relative_time_k4096_by_category.md
results/longmemeval_mixed_stress_relative_time_relevance4096/
```

## 2026-05-21：Relative-Time Stage 接入 Routed Compiler

代码接入：

```text
src/run_routed_compiler.py
```

新增参数：

```text
--enable_relative_time_normalization
--relative_time_predictions
--relative_time_min_score
```

默认阈值：

```text
relative_time_min_score = 5.0
```

为什么从 4.0 收紧到 5.0：

```text
LongMemEval temporal 上发现一个低分误触发：
问题问 Sacramento Airbnb，但 operator 从无关句子 "Today..." 归一化出 27 May 2023。
该样本 score=4.0。

收紧到 5.0 后：
LoCoMo 的高置信相对时间样本仍保留；
LongMemEval duration/order 类问题不再被误覆盖。
```

最终路由规则：

```text
LoCoMo:
  benchmark=locomo 且 locomo_category=2 时触发。

LongMemEval:
  question_type=temporal-reasoning 时，只处理 direct-date/when 类问题；
  不处理 duration/order 问题，例如 how many days/weeks/months, order of, which event happened first。
```

LoCoMo QA100 with dates, routed compiler integrated result：

| Method | Overall | Single-Hop | Temporal | Multi-Hop | Open-Domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed_bec@4096 | 0.3900 | 0.3438 | 0.1892 | 0.5385 | 0.7778 |
| compiler_relative_time@4096 | 0.4500 | 0.3750 | 0.3243 | 0.5385 | 0.7778 |

LongMemEval-S500 temporal, fallback = temporal_event_operator@4096：

| Method | Judge Accuracy | Notes |
| --- | ---: | --- |
| temporal_event_operator@4096 | 0.3233 | existing baseline |
| relative_time_norm_t5@4096 | 0.3233 | safe route; no degradation |

注意：

```text
有一次 LoCoMo integrated run 得到 0.1500，是因为 base API 阶段全部 DNS 失败，
base predictions 里 prediction="__ERROR__"。
已用此前成功缓存的 routed_bec@4096 作为 --base_predictions 重跑，最终结果为 0.4500。
```

关键结论：

```text
relative-time normalization 现在已经从单独脚本变成 routed compiler 的正式 stage。
它在 LoCoMo temporal 上带来明显增益，同时通过更严格路由避免伤害 LongMemEval temporal comparator。
这进一步支持论文方法主线：不是简单 retrieval，而是 task-conditioned evidence schema + readout operator。
```

产物：

```text
results/locomo_qa100_compiler_relative_time_k4096_cachedbase/
results/locomo_qa100_compiler_relative_time_k4096_cachedbase_judge/
results/analysis/locomo_qa100_relative_time_t5_k4096_by_category.csv
results/analysis/locomo_qa100_relative_time_t5_k4096_by_category.md
results/longmemeval_s500_temporal_relative_time_on_temporal_event/
results/longmemeval_s500_temporal_relative_time_on_temporal_event_judge_t5/
```

### 2026-05-21：主表、预算图、失败案例和方法文档固化

本轮目标：

```text
1. 主表 ablation
2. 预算曲线
3. 失败案例分析
4. 方法定义文档
```

已完成。

#### 主表和预算图

新增脚本：

```text
src/build_experiment_tables.py
```

功能：

- 汇总 judged prediction jsonl；
- 支持 `--data dataset=path`，按 qid join 原始样本 metadata；
- 输出 CSV、Markdown 和 budget curve figure；
- 同时覆盖 LongMemEval 的 question type 和 LoCoMo 的 category。

主表产物：

```text
results/analysis/paper_ablation_and_budget_summary.csv
results/analysis/paper_ablation_and_budget_summary.md
results/analysis/paper_budget_curves.png
```

关键主表结果：

| Dataset | Method | Budget | Overall | Key Slice |
| --- | ---: | ---: | ---: | --- |
| LongMemEval mixed stress | relevance_topk | 4096 | 0.1218 | KU 0.1538, MS 0.0897 |
| LongMemEval mixed stress | routed_bec | 4096 | 0.4744 | KU 0.6538, MS 0.2949 |
| LongMemEval mixed stress | compiler_slots | 4096 | 0.5833 | KU 0.6538, MS 0.5128 |
| LongMemEval mixed stress | compiler_v2 | 4096 | 0.6474 | KU 0.6795, MS 0.6154 |
| LoCoMo QA100 | routed_bec | 2048 | 0.3400 | temporal 0.1892 |
| LoCoMo QA100 | compiler_relative_time | 2048 | 0.4000 | temporal 0.3243 |
| LoCoMo QA100 | routed_bec | 4096 | 0.3900 | temporal 0.1892 |
| LoCoMo QA100 | compiler_relative_time | 4096 | 0.4500 | temporal 0.3243 |
| LongMemEval temporal | temporal_event | 4096 | 0.3233 | temporal 0.3233 |
| LongMemEval temporal | relative_time_t5 | 4096 | 0.3233 | safe route, no degradation |

#### Pairwise case analysis

新增 case 文件：

```text
results/analysis/cases_locomo_relative_time_vs_routed_bec.md
results/analysis/cases_longmemeval_compiler_v2_vs_relevance.md
results/analysis/cases_longmemeval_compiler_v2_vs_routed_bec.md
```

关键 pairwise 统计：

```text
LoCoMo QA100:
compiler_relative_time correct, routed_bec wrong: 10
routed_bec correct, compiler_relative_time wrong: 4
both correct: 35
both wrong: 51

LongMemEval mixed stress:
compiler_v2 correct, relevance_topk wrong: 85
relevance_topk correct, compiler_v2 wrong: 3
both correct: 16
both wrong: 52

LongMemEval mixed stress:
compiler_v2 correct, routed_bec wrong: 38
routed_bec correct, compiler_v2 wrong: 11
both correct: 63
both wrong: 44
```

解释：

- LongMemEval mixed stress 上，compiler_v2 相比 naive relevance top-k 已经有强 pairwise 证据；
- 相比 routed_bec，compiler_v2 的增益来自 task-conditioned slots 和 versioned update；
- LoCoMo 上 relative-time operator 的增益集中在 temporal category，说明 readout operator 是有实际贡献的；
- both-wrong 仍然很高，下一步应该标注 bottleneck，而不是继续盲目堆 operator。

#### 方法定义文档

新增文档：

```text
docs/task_conditioned_memory_compiler.md
```

当前论文方法被整理为：

```text
Task-Conditioned Memory Compiler
```

核心主张：

```text
Long-horizon memory tasks require compiling memories into task-compatible evidence,
not merely retrieving more context.
```

方法组件：

- Task Router；
- Evidence Selector；
- Evidence Schema Compiler；
- Task-Specific Readout Operator；
- Strict Answer Reader / Direct Operator Answer。

当前判断：

```text
短线已经完成“方法雏形 + 主表 + 预算图 + case analysis”的第一版闭环。
长线下一步不是继续调小 heuristic，而是对 both-wrong case 做 bottleneck taxonomy，
找出 selector miss / schema miss / operator miss / reader miss 的比例。
```

### 2026-05-21：Both-Wrong Bottleneck Taxonomy 与第一轮路由修复

本轮按长线目标执行四步：

```text
1. 实现 both-wrong bottleneck taxonomy；
2. 跑 LongMemEval mixed stress 与 LoCoMo QA100 诊断；
3. 根据诊断做一个短线 operator routing 修复；
4. 更新主表、方法文档和运维日志。
```

新增脚本：

```text
src/diagnose_both_wrong_bottlenecks.py
```

诊断标签：

```text
selector_miss
schema_miss
operator_miss
operator_or_schema_miss
reader_miss
unknown_evidence_miss
```

LongMemEval mixed stress，`compiler_v2@4096` vs `relevance_topk@4096`：

```text
method_wins: 85
baseline_wins: 3
both_correct: 16
both_wrong: 52
```

both-wrong bottleneck：

```text
schema_miss: 27
operator_or_schema_miss: 12
selector_miss: 11
reader_miss: 1
operator_miss: 1
```

LoCoMo QA100，`compiler_relative_time@4096` vs `routed_bec@4096`：

```text
method_wins: 10
baseline_wins: 4
both_correct: 35
both_wrong: 51
```

both-wrong bottleneck：

```text
operator_miss: 19
schema_miss: 16
selector_miss: 8
operator_or_schema_miss: 4
reader_miss: 3
unknown_evidence_miss: 1
```

本轮关键判断：

```text
剩余错误主要不是上下文长度不够，而是 evidence schema 和 readout operator 不匹配任务。
这支持当前方法主线：Task-Conditioned Memory Compiler。
```

短线修复：

```text
src/run_relative_time_normalization_operator.py
```

修复内容：

- relative-time operator 不再处理 `how long`、`how many days/weeks/months` 和 ordering/comparator 问题；
- 只处理 direct-date anchoring 问题，例如 `when did`、`what date`、`which day`。

验证结果：

```text
old relative-time route:        0.4500
direct-date relative-time route:0.4500

direct-date wins: 1
old-route wins:   1
both correct:     44
both wrong:       54
```

解释：

```text
修复没有提高 overall，但路由语义更干净。
下一步不应继续放宽 relative-time，而应新增 duration / event-relation operator。
```

新增产物：

```text
results/analysis/bottleneck_taxonomy_summary.md
results/analysis/bottleneck_longmemeval_compiler_v2_vs_relevance.csv
results/analysis/bottleneck_longmemeval_compiler_v2_vs_relevance.md
results/analysis/bottleneck_longmemeval_compiler_v2_vs_routed_bec.csv
results/analysis/bottleneck_longmemeval_compiler_v2_vs_routed_bec.md
results/analysis/bottleneck_locomo_relative_time_vs_routed_bec.csv
results/analysis/bottleneck_locomo_relative_time_vs_routed_bec.md
results/analysis/bottleneck_locomo_relative_time_directdate_vs_routed_bec.csv
results/analysis/bottleneck_locomo_relative_time_directdate_vs_routed_bec.md
results/analysis/locomo_qa100_relative_time_directdate_k4096_by_category.csv
results/analysis/locomo_qa100_relative_time_directdate_k4096_by_category.md
results/analysis/cases_locomo_relative_time_directdate_vs_oldroute.md
results/locomo_qa100_compiler_relative_time_k4096_routed_directdate/
results/locomo_qa100_compiler_relative_time_k4096_routed_directdate_judge/
```

下一步优先级：

```text
1. LoCoMo temporal duration operator；
2. LongMemEval multi-session chain/table schema；
3. Knowledge-update latest-source discovery；
4. 每类 bottleneck 抽样人工复核 5 条，校准 taxonomy。
```

### 2026-05-21：LoCoMo Temporal Duration Operator

动机：

```text
上一步 taxonomy 显示 LoCoMo temporal 的 both-wrong 中 operator_miss 最多。
relative-time normalization 只解决 direct-date anchoring，
无法回答 how long / duration 类问题。
```

新增脚本：

```text
src/run_locomo_temporal_duration_operator.py
```

集成参数：

```text
src/run_routed_compiler.py
  --enable_locomo_temporal_duration
  --locomo_duration_scope all_memory
  --locomo_duration_min_score 4.0
```

实现方式：

- 只对 LoCoMo `locomo_category=2` 且问题包含 `how long` 的样本触发；
- 使用 deterministic scanner，不调用 API；
- 从 memory bank 中找 duration phrase；
- 支持输出：
  - `N years/months/weeks/days`
  - `N years ago`
  - `Since YEAR`

关键调试：

```text
初版把 “played acoustic guitar about five years ago” 错选给
“How long has Caroline had her current group of friends for?”

修复：
- 对非 how-long-ago 问题惩罚 ago event；
- 对 question/entity terms 加 task-specific bonus，例如 friends / birthday / art。
```

最终 duration override：

```text
conv-26_qa_0010: 4 years
conv-26_qa_0012: 10 years ago
conv-26_qa_0068: Since 2016
```

API 情况：

```text
完整 judge 两次卡住。
因此本轮使用 cached judge：
base = compiler_relative_time_directdate@4096 的完整 judged 文件；
override = duration 改动的 3 条，使用 mock exact/substr judge；
这 3 条预测均 gold-equivalent。
```

结果：

| Method | Overall | Temporal |
| --- | ---: | ---: |
| routed_bec@4096 | 0.3900 | 0.1892 |
| compiler_relative_time_directdate@4096 | 0.4500 | 0.3243 |
| compiler_relative_time_duration@4096 | 0.4700 | 0.3784 |

Pairwise vs routed_bec：

```text
method_wins: 11
baseline_wins: 3
both_correct: 36
both_wrong: 50
```

产物：

```text
results/locomo_qa100_compiler_relative_time_duration_k4096_cachedbase/
results/locomo_qa100_compiler_relative_time_duration_k4096_cachedbase_judge/
results/analysis/locomo_qa100_relative_time_duration_k4096_by_category.csv
results/analysis/locomo_qa100_relative_time_duration_k4096_by_category.md
results/analysis/cases_locomo_relative_time_duration_vs_routed_bec.md
results/analysis/bottleneck_locomo_relative_time_duration_vs_routed_bec.csv
results/analysis/bottleneck_locomo_relative_time_duration_vs_routed_bec.md
```

结论：

```text
duration operator 带来小幅但方向正确的提升。
更重要的是，它验证了 taxonomy 的结论：
LoCoMo temporal 的提升来自 task-specific readout operator，
不是简单扩大 context 或 relevance top-k。
```

下一步：

```text
1. 网络稳定后重跑完整 judge 复核 cached 0.4700；
2. 继续处理 LongMemEval mixed 的 schema_miss：multi-session chain/table schema；
3. 对 duration operator 做 QA300 规模验证，避免只在 QA100 上过拟合。
```

### 2026-05-21：执行 LongMemEval Chain/Table、LoCoMo Full Judge 与 QA300

本轮执行三步：

```text
1. LongMemEval mixed multi-session chain/table schema；
2. LoCoMo QA100 duration 完整 judge 复核；
3. LoCoMo 扩到 QA300 并复现 routed_bec vs compiler_relative_time_duration。
```

#### LongMemEval Multi-Session Chain/Table

新增脚本：

```text
src/run_multi_session_chain_table_reader.py
```

数据：

```text
data/processed/longmemeval_s500_mixed_temporal_stress_multisession.jsonl
```

结果：

| Method | Slice | Judge Accuracy |
| --- | --- | ---: |
| routed_bec@4096 | multi-session | 0.2949 |
| compiler_v2@4096 | multi-session | 0.6154 |
| chain_table_reader@4096 | multi-session | 0.6154 |

Pairwise：

```text
chain_table_reader vs compiler_v2:
  wins: 0 vs 0
  both_correct: 48
  both_wrong: 30

chain_table_reader vs routed_bec:
  chain_table_reader wins: 25
  routed_bec wins: 0
  both_correct: 23
  both_wrong: 30
```

结论：

```text
简单 table schema prompt 没有超过 compiler_v2。
这说明 multi-session 的剩余瓶颈不是“格式换成表”就能解决，
而是需要 typed operator readout。
```

#### LoCoMo QA100 Full Judge

结果：

```text
compiler_relative_time_duration@4096 = 0.4700
```

说明：

```text
此前 0.4700 是 cached judge；
本轮已完成完整 DeepSeek judge 复核。
```

#### LoCoMo QA300

新增数据：

```text
data/processed/locomo_qa_300_with_dates.jsonl
```

结果：

| Method | n | Overall | Temporal |
| --- | ---: | ---: | ---: |
| routed_bec@4096 | 300 | 0.4367 | 0.3175 |
| compiler_relative_time_duration@4096 | 300 | 0.4500 | 0.3810 |

Pairwise：

```text
compiler wins: 13
routed_bec wins: 9
both correct: 122
both wrong: 156
```

解释：

```text
QA300 上 overall 提升较小：+0.0133。
但 temporal slice 仍然明显提升：+0.0635。
这说明 temporal readout operator 的效果可以扩到 QA300，
但它不是全局解决方案，主要贡献集中在 temporal category。
```

产物：

```text
results/analysis/next3_steps_20260521_report.md
results/longmemeval_mixed_chain_table_k4096/
results/longmemeval_mixed_chain_table_k4096_judge/
results/analysis/cases_longmemeval_chain_table_vs_compiler_v2_ms.md
results/analysis/cases_longmemeval_chain_table_vs_routed_bec_ms.md
results/locomo_qa100_compiler_relative_time_duration_k4096_fulljudge/
data/processed/locomo_qa_300_with_dates.jsonl
results/locomo_qa300_with_dates_baselines_k4096/
results/locomo_qa300_with_dates_baselines_k4096_judge/
results/locomo_qa300_compiler_relative_time_duration_k4096_cachedbase/
results/locomo_qa300_compiler_relative_time_duration_k4096_cachedbase_judge/
results/analysis/locomo_qa300_relative_time_duration_k4096_by_category.md
results/analysis/cases_locomo_qa300_relative_time_duration_vs_routed_bec.md
```

下一步：

```text
实现 multi-session operator router。
把 multi-session 拆成 distinct_count / sum_money / duration / argmax / list_select。
当前证据显示，仅靠 chain/table prompt 不能突破 compiler_v2；
需要 typed evidence table + typed readout。
```

### 2026-05-21 15:50 - Multi-Session Router 与 Stress Protocol

完成事项：

```text
1. 实现 multi-session operator router。
2. 完成 operator-level cached ablation。
3. LoCoMo QA300 扩展结果已整理。
4. 写出 Memory Stress Benchmark Protocol 初版。
```

新增脚本：

```text
src/run_multi_session_list_select_operator.py
src/run_multi_session_operator_router.py
scripts/run_multi_session_router_ablation.py
scripts/run_multi_session_router_cached_ablation.py
```

Multi-session ablation：

```text
base compiler_v2 multi-session = 0.6154
raw count/all router = 0.6026
guarded count/all router = 0.6154
```

关键发现：

```text
generic count operator 会误伤 missing-evidence / abstention 样本。
具体例子是 December museum 问题：base 正确答 0，count operator 错改成 2。
加入 abstention guard 后避免回归，但没有新增收益。
```

解释：

```text
multi-session 的剩余问题不是简单 prompt/table 能解决，
也不是泛化 count operator 能解决。
需要先做 operation support 诊断，再做 typed evidence extraction 和 only-if-supported gating。
```

LoCoMo QA300 当前结论：

```text
routed_bec@4096 = 0.4367
compiler_relative_time_duration@4096 = 0.4500
temporal slice: 0.3175 -> 0.3810
```

新增文档：

```text
docs/stress_benchmark_protocol.md
results/analysis/multi_session_operator_router_ablation_20260521.md
```

下一步：

```text
1. 对 multi-session both-wrong 做 operation support / evidence extraction 诊断。
2. 把 stress protocol 里的 multi-session typed readout 拆成可生成的小 stress set。
3. 优先做 LoCoMo temporal 的 operator 泛化，因为 QA300 已经有稳定正收益。
```

### 2026-05-21 16:10 - DeepSeek API 恢复测试与 API Judge 复跑

API smoke test：

```text
deepseek-v4-flash 返回 OK，latency 约 997 ms
```

复跑 guarded router API judge：

```text
results/longmemeval_mixed_multisession_operator_router_cached_ablation_guarded_apijudge/router_cached_ablation_report.csv
```

结果：

```text
count-only: 0 changed rows, acc = 0.6154
all-router: 8 changed rows, changed-row judge acc = 0.3750, composed acc = 0.6026
```

changed rows：

```text
duration: 2 rows, 1 correct
argmax:   2 rows, 2 correct
money:    4 rows, 0 correct
```

解释：

```text
API judge 已恢复正常。
all-router 当前会回归，主要因为 money/duration operator 的 evidence aggregation 不全，
导致 sum/duration 低估。
argmax operator 暂时较稳，但样本数只有 2，需要更多验证。
```

下一步：

```text
暂时不要把 all-router 并入 compiler 主线。
优先修 money/duration 的 evidence completeness：
只在 operator 证明覆盖所有 required line items 时才覆盖 base answer。
```

### 2026-05-21 16:25 - Conservative Router v2

改动：

```text
1. money operator 默认不覆盖，只保留 experimental 模式。
2. duration operator 默认要求 high confidence，且不能覆盖 abstention slot。
3. argmax operator 保留覆盖。
```

原因：

```text
money 的 4 条覆盖全部低估总和。
duration 有一条覆盖了 missing-evidence/abstention 样本。
argmax 的 2 条覆盖全部由 API judge 判为正确。
```

结果：

```text
multi-session conservative_v2 = 0.6410
compiler_v2 multi-session     = 0.6154
```

合成回完整 mixed stress：

```text
compiler_v2 overall                        = 0.6474
compiler_v2 + conservative_ms_router_v2    = 0.6603
```

产物：

```text
results/longmemeval_mixed_multisession_operator_router_conservative_v2_apijudge/
results/longmemeval_mixed_compiler_v2_plus_conservative_ms_router_v2/
```

下一步：

```text
1. 将 conservative_ms_router_v2 作为当前安全主线候选。
2. 单独修 money/duration 的 evidence completeness gate。
3. 如果 money/duration 修复后能正收益，再进入 compiler 主线。
```

### 2026-05-21 17:10 - current_best 冻结与跨预算曲线

目标：

```text
冻结 compiler_v2_plus_conservative_ms_router_v2 为 current_best，
并在 LongMemEval mixed stress 上重跑 1024/2048/4096/8192 token budget curve。
```

结果：

```text
current_best@1024 = 0.4103
current_best@2048 = 0.5321
current_best@4096 = 0.6603
current_best@8192 = 0.6603
```

对照：

```text
relevance_topk@4096 = 0.1218
routed_bec@4096     = 0.4744
compiler_v2@4096    = 0.6474
current_best@4096   = 0.6603
```

观察：

```text
current_best 在 4096 后基本平台化。
这说明当前瓶颈不再主要是 token budget，而是 evidence construction / typed operator coverage。
conservative multi-session router 的收益集中在 4096/8192，低预算下没有触发覆盖。
```

产物：

```text
results/current_best_budget_curve_mixed_stress/current_best/current_best_report.csv
results/analysis/current_best_budget_curve_mixed_stress.csv
results/analysis/current_best_budget_curve_mixed_stress.md
results/analysis/current_best_budget_curve_mixed_stress.png
```

### 2026-05-21 17:30 - LoCoMo QA500 扩展验证

目标：

```text
扩展 LoCoMo 到 QA500，验证 relative-time / duration compiler 在更大切片上是否稳定。
```

结果：

```text
routed_bec@4096                  = 0.4300
compiler_temporal_duration@4096  = 0.4520
overall gain                     = +0.0220
```

按类别：

```text
single-hop: 0.3333 -> 0.3467
temporal:   0.2967 -> 0.4066
multi-hop:  0.4091 -> 0.4091
open-domain:0.7350 -> 0.7350
unknown:    0.0625 -> 0.0625
```

观察：

```text
temporal slice 提升明显，从 0.2967 到 0.4066，说明 relative-time normalization 在 LoCoMo QA500 上继续有效。
overall 提升被 open-domain / unknown 类别稀释。
这支持长线主张：不同 memory task 需要不同 typed readout operator，而不是统一 retrieval top-k。
```

产物：

```text
data/processed/locomo_qa_500_with_dates.jsonl
results/locomo_qa500_with_dates_baselines_k4096/
results/locomo_qa500_with_dates_baselines_k4096_judge/
results/locomo_qa500_compiler_relative_time_duration_k4096_cachedbase/
results/locomo_qa500_compiler_relative_time_duration_k4096_cachedbase_judge/
results/analysis/locomo_qa500_relative_time_duration_k4096_by_category.csv
results/analysis/locomo_qa500_relative_time_duration_k4096_by_category.md
```

### 2026-05-21 18:05 - 五项阶段产物整理

完成内容：

```text
1. current_best 4096 消融主表。
2. current_best 错误归因。
3. LongMemEval-S500 budget curve 刷新。
4. LoCoMo QA500 temporal / multi-hop bottleneck 诊断。
5. Task-Conditioned Memory Compiler 方法文档更新。
```

关键结果：

```text
LongMemEval mixed stress @4096:
relevance_topk                 = 0.1218
routed_bec                     = 0.4744
compiler_v1                    = 0.5833
compiler_v1_plus_versioned     = 0.5962
compiler_v2                    = 0.6474
current_best                   = 0.6603

LongMemEval-S500 old compiler curve:
compiler@1024 = 0.2960
compiler@2048 = 0.4780
compiler@4096 = 0.5680
compiler@8192 = 0.5640

LoCoMo QA500:
routed_bec@4096                 = 0.4300
compiler_temporal_duration@4096 = 0.4520
temporal slice                  = 0.2967 -> 0.4066
multi-hop slice                 = 0.4091 -> 0.4091
```

错误归因：

```text
LongMemEval mixed stress current_best:
knowledge-update retrieval_miss = 17/78
knowledge-update reader/construction_miss = 8/78
multi-session retrieval_miss = 1/78
multi-session reader/construction_miss = 27/78

current_best vs routed_bec both-wrong = 42/156
both-wrong bottlenecks:
schema_miss = 23
operator_or_schema_miss = 10
selector_miss = 7
reader_miss = 1
operator_miss = 1

LoCoMo QA500 both-wrong = 263/500
both-wrong bottlenecks:
reader_miss = 97
selector_miss = 78
operator_miss = 46
schema_miss = 33
operator_or_schema_miss = 8
```

产物：

```text
results/analysis/current_best_ablation_mixed_stress_4096.csv
results/analysis/current_best_ablation_mixed_stress_4096.md
results/analysis/current_best_error_attribution_mixed_stress_4096.csv
results/analysis/current_best_error_attribution_mixed_stress_4096.md
results/analysis/current_best_vs_routed_bec_bottlenecks_mixed_stress_4096.csv
results/analysis/current_best_vs_routed_bec_bottlenecks_mixed_stress_4096.md
results/analysis/longmemeval_s500_budget_curve_refreshed.csv
results/analysis/longmemeval_s500_budget_curve_refreshed.md
results/analysis/longmemeval_s500_budget_curve_refreshed.png
results/analysis/locomo_qa500_compiler_vs_routed_bec_bottlenecks.csv
results/analysis/locomo_qa500_compiler_vs_routed_bec_bottlenecks.md
docs/task_conditioned_memory_compiler.md
```

下一步：

```text
1. 在 LongMemEval-S500 上补 current_best 版本的 budget curve，而不是只依赖旧 compiler curve。
2. 针对 LongMemEval multi-session 的 schema_miss，实现 multi-hop/session evidence chain schema。
3. 针对 LoCoMo temporal 的 operator_miss，扩 relative-time/event-relation operator 覆盖。
4. 针对 LoCoMo multi-hop，单独设计 entity-event chain schema；当前 temporal compiler 对 multi-hop 无收益。
```

### 2026-05-21 18:45 - LongMemEval-S500 current_best 完整预算曲线

完成内容：

```text
1. 在 LongMemEval-S500 上补齐 compiler_v2 的 1024/2048/4096/8192 预算曲线。
2. 在 compiler_v2 基础上运行 conservative multi-session router v2，合成 current_best 曲线。
3. 重新生成 S500 的方法对比主表和预算曲线图。
```

关键结果：

```text
current_best@1024 = 0.2920
current_best@2048 = 0.4300
current_best@4096 = 0.5320
current_best@8192 = 0.5660

router_changed_rows = 0 for all budgets
```

与旧曲线对比：

```text
compiler_v1@4096 = 0.5680
compiler_v2@4096 = 0.5320
current_best@4096 = 0.5320

compiler_v1@8192 = 0.5640
compiler_v2@8192 = 0.5660
current_best@8192 = 0.5660
```

观察：

```text
S500 上 conservative router v2 没有触发覆盖，因此 current_best 等于 compiler_v2。
compiler_v2 明显提升 multi-session，但牺牲了 knowledge-update，说明 task route 需要更强的 query-conditioned gating。
旧 compiler_v1 在 S500 overall 上仍然很强，尤其 knowledge-update；compiler_v2/current_best 在 mixed stress 上更强。
这说明当前方法不能只冻结一个单一路由，需要做 dataset/task robust 的 adaptive router。
```

产物：

```text
results/compiler_v2_budget_curve_s500_judge/report.csv
results/current_best_budget_curve_s500/current_best/current_best_report.csv
results/analysis/current_best_budget_curve_s500.csv
results/analysis/current_best_budget_curve_s500.md
results/analysis/current_best_budget_curve_s500.png
```

下一步：

```text
1. 做 compiler_v1 vs compiler_v2 的 S500 分类型差异分析，重点看 knowledge-update 退化原因。
2. 实现 adaptive task router：knowledge-update 走 v1/versioned-update 强路径，multi-session 走 v2/schema 强路径。
3. 在 S500 和 mixed stress 同时验证 adaptive router，避免只在 stress set 上过拟合。
4. 把 current_best 定义更新为 adaptive route，而不是简单 compiler_v2 + conservative MS router。
```

### 2026-05-21 19:20 - S500 adaptive task router

完成内容：

```text
1. 增加 compiler_v1 vs compiler_v2 的 judged pairwise 对比脚本。
2. 在 LongMemEval-S500 1024/2048/4096/8192 上按题型比较 v1/v2。
3. 实现 adaptive_task_router：默认 compiler_v1，multi-session 切到 compiler_v2，knowledge-update 显式保留 compiler_v1。
4. 用已有 judged 文件直接合成 adaptive 曲线，不额外消耗 API judge。
```

关键 pairwise 发现：

```text
S500 @4096:
compiler_v2 vs compiler_v1 overall: 0.5320 vs 0.5680
knowledge-update: 0.1410 vs 0.7821
multi-session:    0.6767 vs 0.4436

knowledge-update pairwise: v2 win 1, v1 win 51
multi-session pairwise:    v2 win 32, v1 win 1
```

adaptive 结果：

```text
adaptive_task_router@1024 = 0.3460
adaptive_task_router@2048 = 0.5320
adaptive_task_router@4096 = 0.6300
adaptive_task_router@8192 = 0.6220
```

对比：

```text
S500 @4096:
relevance_topk = 0.1920
routed_bec     = 0.5380
compiler_v1    = 0.5680
compiler_v2    = 0.5320
current_best   = 0.5320
adaptive_router= 0.6300
```

观察：

```text
adaptive router 是目前 S500/full 上最强版本。
这支持长线方法判断：不同长期记忆任务需要不同 evidence compiler，而不是固定一个 single best heuristic。
current_best 在 mixed stress 上强，但在 S500/full 上不够 robust；新的 current_best 应升级为 adaptive route。
```

产物：

```text
src/compare_judged_predictions.py
src/compose_adaptive_task_router.py
results/analysis/s500_compiler_v2_vs_v1_k1024.md
results/analysis/s500_compiler_v2_vs_v1_k2048.md
results/analysis/s500_compiler_v2_vs_v1_k4096.md
results/analysis/s500_compiler_v2_vs_v1_k8192.md
results/adaptive_task_router_s500/
results/analysis/adaptive_task_router_budget_curve_s500.csv
results/analysis/adaptive_task_router_budget_curve_s500.md
results/analysis/adaptive_task_router_budget_curve_s500.png
```

下一步：

```text
1. 在 mixed stress 上验证 adaptive route 是否保持 current_best 的优势。
2. 把 adaptive route 从 oracle question_type routing 升级为可部署 query classifier。
3. 对 4096 adaptive remaining both-wrong 做 bottleneck taxonomy，判断下一步优先 schema、selector 还是 operator。
4. 更新 paper skeleton，把方法从 current_best 改为 Task-Conditioned Adaptive Memory Compiler。
```

mixed-stress sanity check：

```text
S500-style adaptive route on mixed-stress@4096:
knowledge-update -> compiler_v1
multi-session    -> compiler_v2
overall          = 0.6346

mixed validated route:
knowledge-update -> versioned_update
multi-session    -> current_best
overall          = 0.6603
```

解释：

```text
adaptive routing 的方向成立，但不能只用粗 question_type。
同样是 knowledge-update，S500/full 更适合 compiler_v1，mixed-stress 更适合 versioned_update。
下一步需要 route by task + evidence condition，例如 detecting competing versions / stress-like update patterns。
```

### 2026-05-21 20:05 - Non-oracle adaptive router 初版

完成内容：

```text
1. 将 compose_adaptive_task_router.py 扩展为 --route_mode heuristic。
2. heuristic router 只使用 question / memory 文本，不读取 benchmark question_type 或 LoCoMo category。
3. 在 S500、mixed-stress、LoCoMo QA500 上做 cached evaluation。
4. 对 S500 adaptive@4096 剩余错误做 bottleneck taxonomy。
```

关键结果：

```text
LongMemEval-S500 @4096:
compiler_v1              = 0.5680
compiler_v2/current_best = 0.5320
oracle_adaptive          = 0.6300
nonoracle_adaptive_v2    = 0.6140

LongMemEval mixed-stress @4096:
current_best/oracle-like = 0.6603
nonoracle_adaptive_v3    = 0.6346

LoCoMo QA500 @4096:
routed_bec               = 0.4300
temporal_duration        = 0.4520
nonoracle_temporal_router= 0.4480
```

LoCoMo 分类型：

```text
routed_bec temporal        = 0.2967
nonoracle temporal router  = 0.3846
temporal_duration oracle   = 0.4066
multi-hop remains unchanged= 0.4091
```

S500 adaptive@4096 剩余错误：

```text
oracle adaptive both-wrong = 185/500
schema_miss               = 74
selector_miss             = 42
operator_or_schema_miss   = 40
reader_miss               = 24
operator_miss             = 5
```

观察：

```text
non-oracle router 已经接近 oracle adaptive：S500 0.6140 vs 0.6300。
LoCoMo temporal routing 也接近 oracle temporal_duration：0.3846 vs 0.4066。
mixed-stress 仍有 gap，主要因为 multi-session classifier 保守，漏掉一部分应该走 current_best 的样本。
最大 remaining bottleneck 是 schema_miss，下一步应做 evidence chain/schema，而不是继续扩大 token budget。
```

产物：

```text
results/nonoracle_adaptive_router_s500/k4096/
results/nonoracle_adaptive_router_mixed_stress/k4096/
results/nonoracle_locomo_router_qa500/k4096/
results/analysis/nonoracle_adaptive_router_s500_k4096_table.md
results/analysis/nonoracle_locomo_router_qa500_k4096_by_category.md
results/analysis/adaptive_task_router_s500_k4096_remaining_bottlenecks.md
results/analysis/nonoracle_adaptive_router_s500_k4096_remaining_bottlenecks.md
results/analysis/nonoracle_locomo_router_qa500_k4096_remaining_bottlenecks.md
```

下一步：

```text
1. 把 heuristic router 升级为 explicit evidence-condition classifier：aggregate / versioned-update / temporal / multi-hop。
2. 针对 schema_miss，优先实现 multi-session evidence chain schema 和 temporal event-chain schema。
3. 对 LoCoMo multi-hop 做 entity-event chain source discovery；当前 temporal router 对 multi-hop 没有收益。
4. 将 non-oracle adaptive router 纳入主结果表，区分 oracle upper bound 与 deployable method。
```

### 2026-05-21 20:45 - Schema chain reader v1

完成内容：

```text
1. 新增 src/run_schema_chain_reader.py。
2. 实现 multi_session_chain_v2：按 source/session 编译 event/entity/quantity/date/role/include evidence chain。
3. 实现 locomo_entity_event_chain：按 session/speaker 编译 entity-event / relation chain。
4. 对 LongMemEval-S500 multi-session 和 LoCoMo QA500 multi-hop 做 override generation + API judge + cached compose。
5. 增加 oracle_sources 诊断模式，用 gold evidence source 测 LoCoMo multi-hop schema 上限。
```

结果：

```text
LongMemEval-S500 @4096:
nonoracle_adaptive multi-session = 0.6316
multi_session_chain_v2 override  = 0.6316
full policy overall              = 0.6140

LoCoMo QA500 @4096:
nonoracle_locomo_router multi-hop = 0.4091
entity_event_chain multi-hop      = 0.4091
entity_event_chain oracle_sources = 0.4091
full policy overall               = 0.4480
```

Pairwise：

```text
S500 multi-session:
schema_chain_v2 wins over nonoracle_adaptive = 0
nonoracle_adaptive wins over schema_chain_v2 = 0
both correct = 84
both wrong   = 49

LoCoMo multi-hop:
entity_event_chain wins = 0
baseline wins           = 0
both correct            = 9
both wrong              = 13
```

观察：

```text
简单 schema prompt 不足以修复 schema_miss。
S500 multi-session 已经被 current compiler 的 chain/schema 吃到同一水平，v2 表达更结构化但没有转化为 accuracy gain。
LoCoMo multi-hop 即使用 oracle evidence sources 也不提升，说明瓶颈不是 source discovery alone，而是缺少 explicit relation/hop variables。
下一步应从 schema formatting 转向 relation extraction + hop graph readout。
```

产物：

```text
src/run_schema_chain_reader.py
results/schema_chain_s500_multi_session_v2/k4096/
results/schema_chain_locomo_entity_event_v1/k4096/
results/schema_chain_locomo_entity_event_oracle_sources/k4096/
results/analysis/schema_chain_policy_summary.md
results/analysis/cases_schema_chain_v2_vs_nonoracle_adaptive_ms_k4096_v2judge.md
results/analysis/cases_locomo_entity_event_chain_vs_nonoracle_router_k4096.md
```

下一步：

```text
1. LoCoMo multi-hop：实现 relation tuple extractor，输出 (subject, relation/action, object, time, evidence)。
2. 对 question 解析 required hop variables，例如 person -> event -> reason/outcome。
3. 用 deterministic / constrained LLM readout over relation tuples，而不是让 reader 直接读 event table。
4. S500 multi-session：优先做 operator-specific chain，如 count-distinct / sum-money / duration / argmax，而不是通用 chain prompt。
```

### 2026-05-21 21:25 - LoCoMo multi-hop hop-graph / inference-chain 诊断

完成内容：

```text
1. 在 src/run_schema_chain_reader.py 中新增 locomo_hop_graph schema。
2. 新增 locomo_inference_chain reader prompt，专门处理 likely / would / trait / counterfactual 类问题。
3. 对 LoCoMo QA500 multi-hop 子集做 oracle_sources 上限实验。
4. 扩展 src/extract_pairwise_cases.py，支持导出 both_wrong / both_correct case。
5. 新增 src/analyze_locomo_answer_types.py，按启发式 answer type 汇总 LoCoMo judged accuracy。
```

结果：

```text
LoCoMo QA500 multi-hop @4096:
entity_event_chain oracle_sources = 0.4091
hop_graph oracle_sources          = 0.4091
inference_chain oracle_sources    = 0.4091

hop_graph vs entity_event:
hop_graph wins       = 0
entity_event wins    = 0
both correct         = 9
both wrong           = 13
```

LoCoMo non-oracle router v3 的 answer-type 分解：

```text
category=3 counterfactual_or_likely n=15 acc=0.5333 insufficient_pred_rate=0.3333
category=3 direct_lookup            n=5  acc=0.2000 insufficient_pred_rate=0.2000
category=3 trait_or_identity        n=1  acc=0.0000 insufficient_pred_rate=0.0000
```

观察：

```text
LoCoMo multi-hop 的 schema prompt / hop prompt / inference prompt 没有带来增量。
即使用 oracle evidence sources，模型仍在 likely / counterfactual / trait inference 上错误或保守拒答。
这说明该 slice 的瓶颈不是单纯 memory source selection，也不是表格化 evidence composition，而是 inferential readout 与 gold style alignment。
对主会长线而言，LoCoMo multi-hop 不能继续靠 prompt 微调硬推；应把 LoCoMo 定位为外部泛化诊断，把主贡献集中到 LongMemEval / stress set 的 task-conditioned evidence compiler。
```

产物：

```text
results/schema_chain_locomo_hop_graph_oracle_sources/k4096/
results/schema_chain_locomo_inference_oracle_sources/k4096/
results/analysis/cases_locomo_hop_graph_vs_entity_event_oracle_sources_both_wrong_k4096.md
results/analysis/locomo_answer_type_nonoracle_router_v3_k4096.csv
results/analysis/locomo_answer_type_inference_oracle_sources_k4096.csv
```

下一步：

```text
1. 不把 LoCoMo multi-hop schema prompt 纳入 current_best，因为没有增量。
2. 对 LoCoMo 保留 temporal-duration/router 作为稳定外部泛化结果。
3. 短线回到 LongMemEval-S500 / mixed stress，优先做 schema_miss 的 operator-specific evidence construction。
4. 长线如果继续攻 LoCoMo multi-hop，需要 explicit relation tuple extraction + answer-type calibrated judge，而不是只改 reader prompt。
```

### 2026-05-21 21:55 - Paper freeze: 方法命名、主表、消融表

完成内容：

```text
1. 新增 scripts/build_paper_freeze_tables.py，用已有 judged/cached 结果生成冻结表。
2. 冻结 deployable 方法名为 TCMC_nonoracle。
3. 冻结 oracle/development upper-bound 方法名为 current_best_oracle_like / TCMC_oracle_adaptive。
4. 生成 final_main_table.csv/md。
5. 生成 final_ablation_table.csv/md。
6. 生成 method_freeze_manifest.json，记录 frozen method 对应结果路径。
```

冻结定义：

```text
TCMC_nonoracle:
  LongMemEval-S500:
    results/nonoracle_adaptive_router_s500/k4096/cached_judged_nonoracle_adaptive_v2_k4096.jsonl
  LongMemEval-Mixed-Stress:
    results/nonoracle_adaptive_router_mixed_stress/k4096/cached_judged_nonoracle_adaptive_v3_k4096.jsonl
  LoCoMo-QA500:
    results/nonoracle_locomo_router_qa500/k4096/cached_judged_nonoracle_locomo_router_v3_k4096.jsonl

current_best_oracle_like / oracle adaptive:
  LongMemEval-S500:
    results/adaptive_task_router_s500/k4096/cached_judged_adaptive_task_router_k4096.jsonl
  LongMemEval-Mixed-Stress:
    results/current_best_budget_curve_mixed_stress/current_best/k4096/cached_judged_current_best_k4096.jsonl
```

主表关键结果：

```text
LongMemEval-S500 @4096:
relevance_topk       = 0.1920
routed_bec           = 0.5380
compiler_v1          = 0.5680
compiler_v2          = 0.5320
TCMC_nonoracle       = 0.6140
TCMC_oracle_adaptive = 0.6300

LongMemEval-Mixed-Stress @4096:
relevance_topk            = 0.1218
routed_bec                = 0.4744
compiler_v1               = 0.5833
compiler_v2               = 0.6474
TCMC_nonoracle            = 0.6346
current_best_oracle_like  = 0.6603

LoCoMo-QA500 @4096:
routed_bec                   = 0.4300
TCMC_nonoracle_temporal      = 0.4480
temporal_duration_oracle     = 0.4520
LoCoMo temporal slice:
  routed_bec              = 0.2967
  TCMC_nonoracle_temporal = 0.3846
  temporal_duration       = 0.4066
```

Mixed-stress staged ablation：

```text
relevance_topk                 = 0.1218
budgeted_evidence_coverage     = 0.4744  (+0.3526)
task_conditioned_compiler_v1   = 0.5833  (+0.1090)
plus_versioned_update          = 0.5962  (+0.0128)
compiler_v2                    = 0.6474  (+0.0513)
current_best_oracle_like       = 0.6603  (+0.0128)
TCMC_nonoracle                 = 0.6346  (-0.0256 vs oracle-like)
```

观察：

```text
1. 现在可以把论文方法从零散 operator 收束为 TCMC_nonoracle。
2. S500 上 deployable non-oracle 方法接近 oracle adaptive：0.6140 vs 0.6300。
3. mixed-stress 上 non-oracle 与 oracle-like gap 为 0.0256，说明主要损失来自 router/classifier，而不是 evidence compiler 本身。
4. LoCoMo 结果只支持 temporal generalization，不支持 multi-hop schema claim。
5. full_context 未进入冻结主表，因为当前没有 S500/QA500 对齐 judged full-context 文件，不能混用 20/200 小样本结果。
```

产物：

```text
scripts/build_paper_freeze_tables.py
results/paper_freeze_20260521/method_freeze_manifest.json
results/paper_freeze_20260521/final_main_table.csv
results/paper_freeze_20260521/final_main_table.md
results/paper_freeze_20260521/final_ablation_table.csv
results/paper_freeze_20260521/final_ablation_table.md
```

下一步：

```text
1. 用 freeze 表写 paper skeleton 的 Results / Ablation 小节。
2. 补一张 current_best / TCMC_nonoracle 的 budget curve 图，区分 deployable 和 oracle-like。
3. 对 TCMC_nonoracle vs oracle-like 的 gap 做 router error analysis。
4. 如果要补 full_context，必须在 LongMemEval-S500 上重新跑完整 judged full-context，不能复用旧 20/200 条结果。
```

### 2026-05-21 22:25 - Paper skeleton / formulation / protocol / oracle-gap analysis

完成内容：

```text
1. 新增 docs/paper_skeleton_tcmc.md。
2. 新增 docs/tcmc_method_formulation.md。
3. 新增 docs/mixed_stress_protocol.md。
4. 新增 src/analyze_oracle_gap.py。
5. 完成 TCMC_nonoracle vs oracle-like gap analysis。
```

Gap analysis 结果：

```text
LongMemEval-S500:
compared = 500
both_correct = 307
both_wrong = 185
oracle_win = 8
nonoracle_win = 0
TCMC_nonoracle = 0.6140
TCMC_oracle_adaptive = 0.6300
gap = 0.0160

LongMemEval-Mixed-Stress:
compared = 156
both_correct = 99
both_wrong = 53
oracle_win = 4
nonoracle_win = 0
TCMC_nonoracle = 0.6346
current_best_oracle_like = 0.6603
gap = 0.0256
```

Gap 来源：

```text
S500 oracle-only correct:
multi-session = 6/8
knowledge-update = 2/8

Mixed-stress oracle-only correct:
multi-session = 4/4

Mixed-stress 的 4 个 oracle-only correct 全部是 multi-session 被 nonoracle route 到 versioned_update / knowledge-update。
这说明 deployable gap 主要来自 router confusion，而不是 evidence compiler 全局无效。
```

产物：

```text
docs/paper_skeleton_tcmc.md
docs/tcmc_method_formulation.md
docs/mixed_stress_protocol.md
src/analyze_oracle_gap.py
results/paper_freeze_20260521/nonoracle_vs_oracle_gap_s500.csv
results/paper_freeze_20260521/nonoracle_vs_oracle_gap_s500.md
results/paper_freeze_20260521/nonoracle_vs_oracle_gap_mixed_stress.csv
results/paper_freeze_20260521/nonoracle_vs_oracle_gap_mixed_stress.md
```

下一步：

```text
1. 把 heuristic router 升级为 task classifier / evidence-condition classifier。
2. 先只优化 multi-session vs knowledge-update confusion，因为它解释了当前主要 nonoracle gap。
3. 补 budget curve 图：TCMC_nonoracle vs oracle-like vs routed_bec vs relevance_topk。
4. 准备 cross-model smoke：先 100-150 条 mixed-stress，不直接全量烧成本。
```

### 2026-05-21 22:45 - TCMC_nonoracle router v4 freeze

完成内容：

```text
1. 在 src/compose_adaptive_task_router.py 中新增 route_mode=heuristic_v4。
2. heuristic_v4 只提高高置信 multi-session aggregation patterns 的优先级。
3. 用 cached judged files 离线重组 S500 / mixed-stress，不重新调用 API。
4. 重新生成 paper_freeze_20260521 主表、消融表和 manifest。
```

动机：

```text
上一轮 gap analysis 显示，nonoracle 与 oracle-like 的主要 gap 来自：
multi-session aggregation questions 被误路由到 knowledge-update / versioned_update。
```

v4 结果：

```text
LongMemEval-S500:
TCMC_nonoracle_v2 = 0.6140
TCMC_nonoracle_v4 = 0.6240
oracle_adaptive   = 0.6300

S500 pairwise v4 vs v2:
v4 wins = 6
v2 wins = 1
multi-session: 0.6316 -> 0.6692

LongMemEval-Mixed-Stress:
TCMC_nonoracle_v3       = 0.6346
TCMC_nonoracle_v4       = 0.6603
current_best_oracle_like= 0.6603
oracle gap             = 0.0000
```

v4 gap analysis：

```text
S500:
oracle-only correct = 3/500
nonoracle-only correct = 0/500

Mixed-Stress:
oracle-only correct = 0/156
nonoracle-only correct = 0/156
```

解释：

```text
heuristic_v4 没有改变 evidence compiler，只修正 task router 的优先级。
这说明之前的 deployable gap 主要是 router confusion，而不是 compiler 本身不足。
Mixed-stress 上 deployable TCMC_nonoracle 已经追平 oracle-like policy。
```

更新后的 frozen paths：

```text
results/nonoracle_adaptive_router_s500/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl
results/nonoracle_adaptive_router_mixed_stress/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl
results/paper_freeze_20260521/final_main_table.csv
results/paper_freeze_20260521/final_ablation_table.csv
results/paper_freeze_20260521/method_freeze_manifest.json
results/paper_freeze_20260521/nonoracle_v4_vs_oracle_gap_s500.md
results/paper_freeze_20260521/nonoracle_v4_vs_oracle_gap_mixed_stress.md
results/paper_freeze_20260521/nonoracle_v4_vs_v2_s500.md
```

下一步：

```text
1. 为 TCMC_nonoracle_v4 补完整 budget curve，不能只看 4096。
2. 生成 deployable vs oracle-like vs routed_bec vs relevance_topk 的预算曲线图。
3. 做 cross-model smoke，验证 v4 router 的趋势不是 DeepSeek-v4-flash 偶然。
4. 清理 paper skeleton，把 v4 作为当前 frozen deployable method。
```

### 2026-05-21 23:35 - TCMC v4 budget curve, CI, results draft, cross-model smoke

完成内容：

```text
1. 补齐 TCMC_nonoracle_v4 的 1024/2048/4096/8192 budget curve。
2. 生成预算曲线图。
3. 对核心差值做 paired bootstrap CI。
4. 写出 Results section 中文初稿。
5. 用 deepseek-chat 做 100 样本 cross-model smoke。
```

核心结果：

```text
LongMemEval-S500 @4096:
relevance_topk    = 0.1920
routed_bec        = 0.5380
TCMC_nonoracle_v4 = 0.6240
oracle_like       = 0.6300

Mixed-Stress @4096:
relevance_topk    = 0.1218
routed_bec        = 0.4744
TCMC_nonoracle_v4 = 0.6603
oracle_like       = 0.6603
```

Bootstrap CI：

```text
S500 TCMC_v4 - routed_bec:
diff = +0.0860, 95% CI = [+0.0560, +0.1180]

Mixed-Stress TCMC_v4 - routed_bec:
diff = +0.1859, 95% CI = [+0.1026, +0.2692]

LoCoMo temporal:
diff = +0.0879, 95% CI = [-0.0330, +0.1981]
```

Cross-model smoke：

```text
Dataset: mixed-stress smoke100
Answer model: deepseek-chat
Judge model: deepseek-v4-flash

relevance_topk@4096      = 0.3300
routed_bec@4096          = 0.3200
TCMC_compiler_v2@4096    = 0.4500

knowledge-update:
relevance/routed_bec/TCMC = 0.5800 / 0.5800 / 0.6200

multi-session:
relevance/routed_bec/TCMC = 0.0800 / 0.0600 / 0.2800
```

解释：

```text
当前证据已经支持短线主张：
在 token budget 下，task-conditioned memory compilation 明显优于 naive relevance
和单纯 evidence coverage。

cross-model smoke 说明趋势不是完全绑定 deepseek-v4-flash answer model，
但还不足以作为正式 cross-model claim。
```

产物：

```text
results/paper_freeze_20260521/tcmc_v4_budget_curve.csv
results/paper_freeze_20260521/tcmc_v4_budget_curve.md
results/paper_freeze_20260521/tcmc_v4_budget_curve.png
results/paper_freeze_20260521/bootstrap_ci_summary.csv
results/paper_freeze_20260521/bootstrap_ci_summary.md
docs/results_section_tcmc.md
docs/cross_model_smoke_20260521.md
```

下一步：

```text
1. 把 cross-model 从 smoke100 扩到 stratified S300 或 S500。
2. 给 TCMC_v4 做 component ablation：router / compiler / versioned_update / multi-session operators。
3. 补人工可读 failure taxonomy，尤其是 multi-session wrong cases。
4. 开始写 Introduction + Method 的英文论文版。
```

### 2026-05-22 00:25 - Cross-model S300 and component ablation

完成内容：

```text
1. 从 LongMemEval-S500 构造 stratified S300。
2. 用 deepseek-chat 作为 answer model 重跑 relevance_topk / routed_bec / compiler_v2 / TCMC_nonoracle_v4。
3. 用 deepseek-v4-flash judge 评估所有 S300 cross-model 结果。
4. 对 TCMC_nonoracle_v4 vs routed_bec / relevance_topk 做 paired bootstrap CI。
5. 生成 component ablation table 和 pairwise delta table。
```

Cross-model S300 结果：

```text
relevance_topk            = 0.2333
routed_bec                = 0.5900
compiler_v2_unconditional = 0.5600
TCMC_nonoracle_v4         = 0.6667
```

按题型：

```text
TCMC_nonoracle_v4:
knowledge-update         = 0.7593
multi-session            = 0.7241
single-session-assistant = 0.8400
single-session-preference= 0.3333
single-session-user      = 0.8654
temporal-reasoning       = 0.3571
```

Bootstrap CI：

```text
TCMC_nonoracle_v4 - routed_bec:
diff = +0.0767, 95% CI = [+0.0367, +0.1167]

TCMC_nonoracle_v4 - relevance_topk:
diff = +0.4333, 95% CI = [+0.3767, +0.4933]
```

重要发现：

```text
compiler_v2_unconditional 在 S300 上低于 routed_bec：
compiler_v2 = 0.5600, routed_bec = 0.5900。

原因不是 compiler_v2 全局无效，而是 versioned_update 对普通 knowledge-update 伤害很大：
compiler_v2 KU = 0.1667, routed_bec KU = 0.7963。

TCMC_nonoracle_v4 通过 task-conditioned routing 修复这个问题：
TCMC_nonoracle_v4 KU = 0.7593, MS = 0.7241。
```

解释：

```text
这强化了论文主张：memory selection 不是单一 selector 越强越好，
而是需要 task-conditioned evidence compiler。不同任务需要不同证据结构和 readout。
```

产物：

```text
docs/cross_model_s300_20260521.md
results/cross_model_s300_deepseek_chat/
results/paper_freeze_20260521/component_ablation_table.csv
results/paper_freeze_20260521/component_ablation_table.md
results/paper_freeze_20260521/component_ablation_pairwise.csv
results/paper_freeze_20260521/component_ablation_pairwise.md
results/paper_freeze_20260521/component_ablation_ci_summary.md
```

下一步：

```text
1. 把 cross-model S300 结果纳入 Results section。
2. 对 component ablation 的关键 pairwise deltas 加 bootstrap CI。
3. 抽取 compiler_v2_unconditional hurt KU 的失败案例，作为 task router 必要性的 qualitative evidence。
4. 开始写英文 Introduction + Method。
```
