# Top-Conference Execution Plan

目标：把当前 MVP/实验型系统推进到 ICML / ICLR / NeurIPS 主会可审稿形态。

核心论文定位：

> Long-horizon assistant memory should not be framed as longer-context retrieval alone. It should be framed as reader-calibrated, task-conditioned evidence compilation under a token budget.

中文解释：

> 长期助手记忆不是“多塞上下文”，而是在预算约束下，把记忆编译成当前 reader 模型能读懂、当前任务真正需要的证据。

## 阶段 1：短线 1-2 周，冻结可信主结果

### 1. 冻结 RC-TCMC 主方法和预算曲线

状态：基本完成。

当前冻结主结果：

- Dataset: LongMemEval-S500 calibration-to-heldout
- Calibration: 50 examples
- Heldout: 450 examples
- Budget curve: 1024 / 2048 / 4096 / 8192
- Readers:
  - Qwen3.5-Flash
  - DeepSeek-Chat
- Judge: DeepSeek-v4-Flash

核心结果：

- Qwen3.5-Flash:
  - relevance@4096 = 0.2067
  - RC-TCMC@4096 = 0.5844
- DeepSeek-Chat:
  - relevance@4096 = 0.1978
  - RC-TCMC@4096 = 0.6333

预算效率结论：

- Qwen RC-TCMC@2048 = 0.5289 > relevance@8192 = 0.3089
- DeepSeek RC-TCMC@2048 = 0.5489 > relevance@8192 = 0.3089

Artifacts:

- `results/overnight_20260522_reader_calibrated/summary.md`
- `results/overnight_20260522_reader_calibrated/summary.csv`
- `results/overnight_20260522_reader_calibrated/reader_calibrated_budget_curve.png`
- `paper/main.pdf`

### 2. 补完整 ablation 表

状态：已生成初版，需要写进论文。

当前关键组件结论：

- `relevance_selection -> budgeted_evidence_coverage`: +0.3460 on LongMemEval-S500
- `budgeted_evidence_coverage -> task_conditioned_compiler`: +0.0300
- `slot_and_versioned_readout` 曾导致 S500 回退，支持 reader calibration 必要性
- `nonoracle_router_v4`: +0.0920，说明 router/校准不是 cosmetic layer

Artifacts:

- `results/paper_freeze_20260521/component_ablation_table.md`
- `results/paper_freeze_20260521/component_ablation_pairwise.md`

### 3. 正式化 preference recommendation operator

状态：probe 已显示有效，下一步是正式纳入可复现实验。

已发现：

- 原 preference profile prompt 容易只输出偏好画像；
- LongMemEval preference gold 往往期待 personalized recommendation；
- 新 prompt `preference_recommendation_answer` 只改 readout，就让：
  - Qwen preference: 0.0370 -> 0.3333
  - DeepSeek preference: 0.3333 -> 0.4074

下一步：

1. 把 preference prompt mode 做成 `run_routed_compiler.py` 参数；
2. 在新的 stratified split 上跑 clean probe；
3. 如果稳定，再进入正式主方法或 ablation。

### 4. 写 2-3 个强 case study

状态：已提取，下一步要压缩成论文可读版本。

最关键 pairwise:

- DeepSeek RC-TCMC@2048 vs relevance@8192:
  - TCMC wins = 135
  - relevance wins = 27
- Qwen RC-TCMC@2048 vs relevance@8192:
  - TCMC wins = 125
  - relevance wins = 26

Artifacts:

- `docs/cases_deepseek_tcmc2048_vs_relevance8192.md`
- `docs/cases_qwen_tcmc2048_vs_relevance8192.md`

## 阶段 2：中线 3-6 周，补主会可信度

### 1. LoCoMo QA500 正式表

目的：

证明 RC-TCMC 不是只对 LongMemEval 有效。

当前已有信号：

- LoCoMo-QA500 routed_bec overall = 0.4300
- temporal entity-event graph gate v2 overall = 0.5040
- temporal slice: 0.2967 -> 0.6923

下一步：

1. 确认 LoCoMo 数据处理协议；
2. 固定非 oracle route；
3. 生成正式主表和 bootstrap CI；
4. 在论文中作为 external generalization evidence。

### 2. Mixed stress benchmark 正式协议

目的：

把方法优势从自然 benchmark 转成可控 failure mode：

- conflict update
- distractor injection
- redundancy overload
- temporal shift
- missing evidence / abstention

当前已有信号：

- Mixed Stress relevance = 0.1218
- routed_bec = 0.4744
- current best = 0.6603

下一步：

1. 写清构造协议；
2. 统计每类 stress 数量；
3. 生成每类 stress 的主表；
4. release construction scripts。

### 3. Cross-model 再加一个便宜 API 模型

目的：

防止审稿人认为方法只适配 DeepSeek/Qwen。

候选：

- Qwen3.5-Flash 已有；
- DeepSeek-Chat 已有；
- 可补一个第三方 cheap reader，如 Gemini Flash Lite / GLM / Moonshot cheap model，取决于付款和 API 稳定性。

原则：

不要盲目堆模型。第三个模型只需要跑主 budget=4096 和必要 bootstrap。

### 4. 人工 judge validation

目的：

防止语义 judge 被质疑。

最低要求：

- 100 cases；
- 覆盖 TCMC win / baseline win / both wrong / both correct；
- 人工标注 judge 是否合理；
- 报告 agreement。

当前已有初步 audit：

- API judge agrees on 99/100 TCMC predictions and 99/100 baseline predictions.

下一步：

把 audit protocol 和 sample manifest 写成 appendix。

## 阶段 3：长线 2-3 个月，冲主会形态

### 1. 把 heuristic pipeline 提炼成优化问题

目标形式：

```text
maximize U_theta(q, E)
subject to cost(E) <= B
```

其中：

- `q`: current query
- `M`: memory bank
- `E`: compiled evidence object
- `theta`: reader model
- `B`: token budget

关键变化：

从 memory selection:

```text
select top-k memories
```

升级为 evidence compilation:

```text
route query -> select evidence -> compile schema -> calibrated readout
```

### 2. 把 router 和 compiler 形式化

模块定义：

```text
z = r(q, M)
S = s_z(q, M, B)
E = c_z(q, S)
y = o_z(theta, q, E)
```

其中：

- `r`: task router
- `s_z`: budgeted selector
- `c_z`: evidence compiler
- `o_z`: reader/operator

### 3. 论文贡献重写

不要写成：

> We propose a better retrieval method.

应该写成：

> We introduce reader-calibrated task-conditioned evidence compilation for long-horizon assistant memory under token budgets.

### 4. 完成论文 appendix

需要补齐：

- related work
- implementation details
- prompt templates
- benchmark construction
- judge validation
- reproducibility
- limitations

## 当前优先级

马上执行顺序：

1. 把 preference recommendation operator 接入正式 compiler 参数；
2. 跑一个 clean split preference probe；
3. 把 ablation + budget curve + case study 写进 paper draft；
4. 整理 LoCoMo 和 mixed stress 的正式表入口；
5. 再决定是否补第三个 cheap API reader。
