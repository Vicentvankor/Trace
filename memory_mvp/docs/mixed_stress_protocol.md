# LongMemEval Mixed-Stress Protocol

目的：

```text
构造一个小规模、可复现、针对长期记忆瓶颈的 stress suite，用来检验 memory selection / evidence compilation 是否真的优于 relevance top-k 和简单 budgeted coverage。
```

核心假设：

```text
在长期助手记忆中，模型失败往往来自冲突更新、跨 session 聚合、时间变化、冗余和干扰，而不是单纯上下文窗口不够。
```

## 1. 数据来源

基础数据：

```text
LongMemEval-S500
data/processed/longmemeval_s_500.jsonl
```

Mixed-stress 当前使用文件：

```text
data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl
```

当前评估规模：

```text
n = 156
```

当前主要覆盖：

- knowledge-update；
- multi-session。

说明：

当前 mixed-stress 是 MVP/V2 protocol，还不是最终公开 benchmark 版本。它的作用是快速暴露 memory selection 和 evidence compiler 的核心差异。

## 2. 设计原则

Stress suite 不应该只是让问题更长，而应该让 memory system 面临真实长期记忆压力：

1. **Conflict update**：旧事实与新事实冲突，系统必须使用最新或最有效版本；
2. **Temporal shift**：答案依赖时间顺序或相对新旧关系；
3. **Distractor injection**：加入语义相关但答案错误的干扰记忆；
4. **Redundancy overload**：加入重复或近似重复记忆，测试 reader burden；
5. **Multi-session aggregation**：答案分散在多个 session，需要计数、求和、列表、argmax、duration 等 readout；
6. **Budget pressure**：所有方法在同一 token budget 下比较，避免靠塞更多上下文取胜。

## 3. 样本构造单位

每条样本统一为：

```json
{
  "qid": "...",
  "question": "...",
  "answer": "...",
  "memory_bank": [
    {
      "id": "...",
      "time": 12,
      "text": "...",
      "tokens": 128
    }
  ],
  "meta": {
    "question_type": "knowledge-update | multi-session | temporal-reasoning | ...",
    "answer_session_ids": ["..."],
    "stress_type": "..."
  }
}
```

要求：

- 保留原始 `qid`；
- 保留 `answer_session_ids`，仅用于诊断 / oracle upper bound，不给 nonoracle 方法使用；
- 保留 question type；
- 对 chunked memory，保留 source id 可追踪性。

## 4. 当前 Stress 类型

### 4.1 Knowledge-Update Conflict

目标：

```text
测试方法是否能选择最新或有效的事实版本，而不是被旧记忆误导。
```

典型形式：

```text
T1: Alice lives in Boston.
T2: Alice moved to Seattle.
Q: Where does Alice live now?
A: Seattle
```

需要能力：

- version tracking；
- stale memory suppression；
- latest evidence selection；
- conflict-aware composition。

### 4.2 Multi-Session Aggregation

目标：

```text
测试方法是否能跨多个 session 聚合 evidence，而不是只取局部相关 memory。
```

典型问题：

- How many ...?
- How much total ...?
- Which ... was the most ...?
- How long ...?
- List all ...

需要能力：

- source coverage；
- distinct counting；
- numeric extraction；
- aggregation operator；
- evidence chain schema。

### 4.3 Temporal Shift

目标：

```text
测试方法是否能处理 before / after / latest / previous / since 等时间约束。
```

需要能力：

- event-time extraction；
- temporal comparator；
- stale filtering；
- chronological consistency。

当前状态：

LongMemEval temporal 上仍是短板，LoCoMo temporal 上 relative-time / duration route 更有效。

### 4.4 Distractor / Redundancy

目标：

```text
测试更多 memory 是否会伤害 reader，以及 selection quality 是否比 brute-force context 更重要。
```

观察：

早期实验中出现过：

```text
ours@4 > relevance@32
ours@4 correct but ours@32 wrong
```

这支持：

```text
more memory can hurt reading
```

## 5. 方法设置

固定 budget：

```text
B = 4096 tokens
```

主要方法：

| Method | Role | 是否可部署 |
| --- | --- | --- |
| relevance_topk | baseline | 是 |
| routed_bec | strong baseline | 是 |
| compiler_v1 | ablation | 是 |
| compiler_v2 | ablation | 部分 oracle-like / development |
| TCMC_nonoracle | main deployable method | 是 |
| current_best_oracle_like | upper bound | 否 |

注意：

- `TCMC_nonoracle` 不使用 gold answer source；
- `current_best_oracle_like` 用于估计上限和 route gap；
- oracle-like 结果不能作为 deployable 主 claim。

## 6. 评估指标

主指标：

```text
semantic judge accuracy
```

辅助指标：

- per-type accuracy；
- average rendered memory tokens；
- average estimated input tokens；
- pairwise wins/losses；
- both-wrong bottleneck taxonomy；
- nonoracle vs oracle-like gap。

当前 judge：

```text
DeepSeek-v4-flash
```

后续需要：

- judge consistency；
- bootstrap confidence interval；
- cross-model judge 或人工小样本校验。

## 7. 当前冻结结果

路径：

```text
results/paper_freeze_20260521/final_main_table.csv
results/paper_freeze_20260521/final_ablation_table.csv
```

Mixed-stress @4096：

```text
relevance_topk            = 0.1218
routed_bec                = 0.4744
compiler_v1               = 0.5833
compiler_v2               = 0.6474
TCMC_nonoracle            = 0.6603
current_best_oracle_like  = 0.6603
```

消融：

```text
relevance_topk -> BEC:
  +0.3526

BEC -> compiler_v1:
  +0.1090

compiler_v1 -> compiler_v2:
  +0.0641 total after version/update refinements

oracle-like -> nonoracle:
  +0.0000
```

解释：

- relevance top-k 在 stress 下几乎失效；
- BEC 证明 budgeted evidence coverage 是强 baseline；
- TCMC 证明 task-conditioned compilation 进一步提升；
- heuristic_v4 后 nonoracle gap 在 mixed-stress 上归零，说明 deployable router 已匹配 development upper bound。

## 8. 可复现性要求

最终公开 protocol 应满足：

1. 明确输入 LongMemEval split；
2. 固定 random seed；
3. 固定 stress construction 脚本；
4. 输出每条样本的 stress metadata；
5. 不让 nonoracle 方法访问 `answer_session_ids`；
6. judge prompt 和 judge model 版本固定；
7. 所有 prediction / judged files 保存为 jsonl；
8. 主表从 jsonl 自动生成。

当前已有自动表生成：

```text
scripts/build_paper_freeze_tables.py
```

## 9. 当前局限

当前 mixed-stress 还不能直接声称为完整 benchmark：

- stress 类型覆盖还不均衡；
- temporal stress 在 LongMemEval 上仍需加强；
- abstention / missing evidence 未形成主表；
- 构造脚本需要整理成单一入口；
- 需要统计显著性；
- 需要跨模型验证。

## 10. 下一版 Protocol 目标

建议 V2 protocol：

```text
n = 300-500
每类 stress 至少 50-100 条
```

类别：

- conflict update；
- multi-session aggregation；
- temporal shift；
- distractor injection；
- redundancy overload；
- missing evidence / abstention。

每条样本增加：

```json
{
  "stress_type": "...",
  "source_qid": "...",
  "construction_seed": 42,
  "uses_gold_source_for_construction": false,
  "diagnostic_answer_sources": [...]
}
```

最终论文 claim 应谨慎写成：

```text
We introduce a LongMemEval-based mixed stress suite for controlled analysis of budgeted memory selection and task-conditioned evidence compilation.
```

而不是：

```text
We introduce a fully general long-term memory benchmark.
```
