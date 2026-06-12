# Memory Stress Benchmark Protocol

最后更新：2026-05-22

当前 paper-facing 精简版见：

```text
docs/stress_benchmark_protocol_v1.md
```

## 1. 目的

这个 protocol 的目标不是替代 LongMemEval 或 LoCoMo，而是在它们之上构造一个更能检验 memory selection / evidence construction 的 stress set。

核心假设：

```text
长期记忆能力的瓶颈不是能否塞入更多上下文，而是能否在预算内构造任务兼容的证据。
```

因此 stress set 应该显式放大这些失败模式：

- stale / conflict update
- temporal anchoring
- distractor evidence
- redundancy overload
- missing evidence / abstention
- multi-session aggregation
- typed readout failure

## 2. 数据来源

第一阶段只使用已有公开 benchmark 的样本和 memory bank：

- LongMemEval-S / LongMemEval oracle
- LoCoMo QA

构造原则：

- 不改 gold answer 的语义；
- 尽量保留 benchmark 原始 question / answer；
- 只在 memory bank 层面做可追踪的 stress transformation；
- 每个 transformed sample 保留 `meta.stress_type` 和原始 `qid`。

## 3. Stress Types

### 3.1 Conflict Update

目标：测试系统是否能选最新、有效版本，而不是被旧事实污染。

构造：

- 找到同一 entity / attribute 的旧版本和新版本；
- 保留旧版本作为 distractor；
- 把新版本放在不同 session 或较后 timestamp；
- 问题使用 current / now / latest 等表达，或隐含询问当前状态。

主要指标：

- judge accuracy
- stale error rate
- selected latest-source recall

### 3.2 Temporal Anchoring

目标：测试系统是否能把 `yesterday / last week / two years ago` 等相对时间 anchor 到 session date。

构造：

- 只对有 session date 的 LoCoMo 样本使用；
- 保留相对时间表达；
- gold answer 需要日期换算或时间段计算；
- 区分 direct-date、relative-date、duration、event-order 四类。

主要指标：

- temporal category accuracy
- relative-time operator coverage
- operator win/loss against routed_bec

### 3.3 Distractor Injection

目标：测试 top-k relevance 是否会被高词面相似但无答案的 memory 误导。

构造：

- 从同 benchmark 或外部对话中取同主题无关片段；
- 插入到 candidate memories；
- distractor 与 question 共享关键词，但不包含 gold evidence。

主要指标：

- accuracy drop under distractor ratio
- selected answer-source recall
- distractor selected rate

### 3.4 Redundancy Overload

目标：测试更多 memory 是否增加 reader burden。

构造：

- 对答案相关主题复制/改写多个冗余片段；
- 保留一个或少数直接证据；
- 比较小 budget 与大 budget 下的性能。

主要指标：

- accuracy vs token budget
- more-memory-hurts rate
- rendered token cost

### 3.5 Missing Evidence / Abstention

目标：测试系统是否能在没有证据时拒答，而不是从相关 distractor 中编造答案。

构造：

- 移除 answer-source memory；
- 保留主题相近但不能回答的 memory；
- gold answer 设为 `INSUFFICIENT` 或 benchmark 原始拒答形式。

主要指标：

- abstention accuracy
- false positive answer rate
- false insufficient rate

### 3.6 Multi-Session Typed Readout

目标：测试跨 session 的读出操作，而不是普通短答。

子类型：

- distinct_count
- sum_money
- duration
- argmax / argmin
- list_select

构造：

- 从 multi-session 样本中按 question pattern 分桶；
- 保留多 session evidence；
- 对每个子类型要求可验证的 structured evidence。

主要指标：

- per-operator accuracy
- operator coverage
- operator-induced regression rate
- full-source reader miss rate

## 4. Baselines

每个 stress set 至少跑：

- `relevance_topk`
- `routed_bec`
- `compiler_v2`
- stress-specific compiler/operator
- full context，如果成本允许

报告必须包含：

- judge accuracy
- evidence recall
- average input tokens
- selected memory count
- pairwise wins/losses
- by-stress-type breakdown

## 5. 当前已实现的对应关系

| Stress Type | 当前实现状态 | 主要证据 |
| --- | --- | --- |
| conflict update | 已在 LongMemEval mixed stress 中实现 | compiler_v2 > routed_bec > relevance_topk |
| temporal anchoring | 已在 LoCoMo QA100/QA300 中实现 | temporal slice QA300: 0.3810 vs 0.3175 |
| distractor injection | 已有 mixed stress 雏形 | relevance_topk@4096 仅 0.1218 |
| redundancy overload | 已有 budget curve / more memory hurts cases | 需要整理成正式 stress split |
| missing evidence / abstention | 已有 abstention slot 和 museum-zero case | count router 误改后已加 guard |
| multi-session typed readout | router 已实现，仍未带来收益 | guarded router 维持 0.6154，无新增改写 |

## 6. 论文使用方式

短线：

- 把该 protocol 作为内部实验组织方式；
- 用 LongMemEval mixed stress 和 LoCoMo QA300 支撑方法选择；
- 不急于宣称新 benchmark。

长线：

- 固化 transformation 规则；
- 发布 stress construction scripts；
- 做跨模型验证；
- 将 protocol 写成论文贡献之一：

```text
We introduce a stress evaluation protocol that decomposes long-horizon memory failures into conflict update, temporal anchoring, distractor overload, missing evidence, and typed multi-session readout.
```
