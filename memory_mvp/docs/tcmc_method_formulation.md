# TCMC 方法形式化

TCMC 全称：

```text
Task-Conditioned Memory Compiler
任务条件化记忆编译器
```

核心思想：

```text
长期记忆问答不是从 memory bank 里取 top-k，而是在预算 B 下，把原始 memory 编译成当前 query 所需的 evidence program / evidence schema。
```

## 1. 输入与目标

输入：

```text
q: 当前问题
M = {m_1, ..., m_n}: memory bank
B: token budget
```

每条 memory：

```text
m_i = (id_i, text_i, time_i, source_i, cost_i, meta_i)
```

目标：

```text
E*_B = argmax_E Utility(q, E)
s.t. E is compiled from M
     Cost(E) <= B
```

其中：

- `E` 不是 raw memory list，而是 task-compatible evidence；
- `Utility(q, E)` 表示给 reader 后能正确回答 query 的概率；
- `Cost(E)` 是 rendered memory tokens 或 estimated input tokens。

## 2. 为什么不是普通 top-k retrieval

普通 relevance top-k 假设：

```text
Utility(q, S) ≈ sum relevance(q, m_i)
```

但长期记忆任务里这个假设经常失败：

- 最新 memory 可能覆盖旧 memory；
- 问题可能要求跨 session 聚合；
- temporal query 需要时间归一化；
- 冲突 memory 会误导 reader；
- 冗余 memory 会增加 reader burden；
- 有些问题需要 operator，而不是文本抽取。

因此 TCMC 的目标是：

```text
Utility(q, E) = task compatibility + evidence coverage + temporal validity + conflict handling + readout executability
```

## 3. 总体算法

```text
Algorithm: Task-Conditioned Memory Compiler

Input:
  query q
  memory bank M
  budget B

1. z <- TaskRouter(q, M)
2. U <- EvidenceCompiler_z(q, M)
3. S <- BudgetedSelector_z(q, U, B)
4. P <- EvidenceComposer_z(q, S)
5. y <- ReaderOrOperator_z(q, P)

Return y
```

中文解释：

1. 判断问题是什么任务；
2. 根据任务把 memory 编译成 evidence units；
3. 在 token budget 下选择 evidence；
4. 组织成适合 reader 的 schema；
5. 用专门 reader/operator 得到答案。

## 4. Task Router

任务路由：

```text
z = f_router(q, M)
```

当前实现是 heuristic router，使用 query pattern 和 memory metadata。

主要任务类型：

| Task | 中文 | 需要的 evidence |
| --- | --- | --- |
| knowledge-update | 知识更新 | latest/versioned evidence |
| multi-session | 多 session 推理 | aggregation chain / count / sum / duration / argmax |
| temporal-reasoning | 时间推理 | event-time relation |
| single-session | 单 session 抽取 | direct evidence |
| locomo-temporal | LoCoMo 时间题 | relative-time anchored events |
| abstention | 拒答 | missing evidence check |

当前 frozen deployable 方法：

```text
TCMC_nonoracle = heuristic task router + frozen compiler branches
```

开发用 upper bound：

```text
TCMC_oracle_adaptive / current_best_oracle_like
```

## 5. Evidence Compiler

Evidence compiler 把 memory 从 raw text 转成 task-specific units。

### 5.1 Knowledge Update Compiler

目标：

```text
select latest valid evidence and suppress stale/conflicting evidence
```

近似表示：

```text
u_i = (entity, attribute, value, time, source, confidence, stale_risk)
```

当前实现：

- versioned evidence table；
- latest-source preference；
- conflict/stale suppression；
- reader-aware table composition。

### 5.2 Multi-Session Compiler

目标：

```text
compile scattered session memories into aggregation-ready evidence
```

问题类型：

- count / distinct count；
- sum money；
- duration；
- argmax；
- list selection；
- cross-session evidence chain。

当前结论：

- 泛化 chain schema 没有独立增益；
- operator-specific compiler 更有价值；
- remaining gap 主要来自 schema_miss / operator_or_schema_miss。

### 5.3 Temporal Compiler

目标：

```text
convert temporal cues into answer-relevant event-time evidence
```

包括：

- event source discovery；
- stale temporal evidence filtering；
- relative time normalization；
- duration comparator。

LongMemEval temporal 上当前没有明显增益；LoCoMo temporal 上有稳定收益。

### 5.4 LoCoMo Temporal Compiler

LoCoMo 特点：

- session 有日期；
- memory 中常出现 yesterday / last week；
- 问题需要把相对时间 anchor 到 session date。

当前结果：

```text
LoCoMo temporal:
routed_bec              = 0.2967
TCMC_nonoracle_temporal = 0.3846
temporal_duration       = 0.4066
```

## 6. Budgeted Selector

选择目标：

```text
S = argmax_{S subset U} F_z(q, S)
s.t. sum cost(u) <= B
```

当前近似：

```text
greedy select by task-conditioned utility / token cost
```

utility 由不同任务定义：

- relevance；
- coverage；
- recency / temporal validity；
- conflict penalty；
- source diversity；
- answer-source likelihood；
- operator compatibility。

重要发现：

```text
budgeted evidence coverage 用更少 memory tokens 显著超过 relevance top-k。
```

Mixed-stress：

```text
relevance_topk:
  acc = 0.1218
  avg input tokens = 4024.00

budgeted_evidence_coverage:
  acc = 0.4744
  avg input tokens = 1449.93
```

## 7. Composer / Reader / Operator

Composer：

```text
P = compose_z(q, S)
```

Reader / Operator：

```text
y = read_z(P, q)
```

不同任务使用不同 composition：

- versioned evidence table；
- compact evidence bullets；
- temporal event table；
- multi-session aggregation table；
- relative-time normalized facts。

经验结论：

- reader-aware composition 不是无条件有效；
- LoCoMo multi-hop 单纯 schema prompt 不提升；
- 真正有效的是 task-specific operator / compiler，而不是把同一批 evidence 换一种格式。

## 8. 当前 Frozen Methods

### 8.1 TCMC_nonoracle

可部署版本：

```text
heuristic router
+ frozen compiler branches
+ no gold task label
+ no gold answer source
```

路径：

```text
LongMemEval-S500:
results/nonoracle_adaptive_router_s500/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl

LongMemEval-Mixed-Stress:
results/nonoracle_adaptive_router_mixed_stress/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl

LoCoMo-QA500:
results/nonoracle_locomo_router_qa500/k4096/cached_judged_nonoracle_locomo_router_v3_k4096.jsonl
```

### 8.2 Oracle-like Upper Bound

开发分析用：

```text
TCMC_oracle_adaptive / current_best_oracle_like
```

用途：

- 估计 router gap；
- 判断 evidence compiler 上限；
- 不作为最终 deployable 方法 claim。

## 9. 实验上支持的方法主张

主张 1：

```text
Generic relevance retrieval is insufficient for long-horizon memory.
```

证据：

```text
LongMemEval-S500:
relevance_topk = 0.1920
TCMC_nonoracle = 0.6240

Mixed-Stress:
relevance_topk = 0.1218
TCMC_nonoracle = 0.6603
```

主张 2：

```text
Budgeted evidence coverage is a strong first step, but not enough.
```

证据：

```text
Mixed-Stress:
routed_bec = 0.4744
compiler_v1 = 0.5833
```

主张 3：

```text
Task-conditioned compilation gives additional gains.
```

证据：

```text
Mixed-Stress:
compiler_v1 = 0.5833
compiler_v2 = 0.6474
```

主张 4：

```text
A deployable router can approach oracle-like routing.
```

证据：

```text
LongMemEval-S500:
TCMC_nonoracle       = 0.6240
TCMC_oracle_adaptive = 0.6300
gap = 0.0060

Mixed-Stress:
TCMC_nonoracle           = 0.6603
current_best_oracle_like = 0.6603
gap = 0.0000
```

Gap analysis 进一步显示：

```text
LongMemEval-S500:
oracle-only correct = 3/500
nonoracle-only correct = 0/500

LongMemEval-Mixed-Stress:
oracle-only correct = 0/156
nonoracle-only correct = 0/156
```

主要 gap 来源：

```text
the previous multi-session vs knowledge-update confusion is largely fixed by heuristic_v4; the remaining S500 gap is limited to three boundary cases.
```

因此当前 TCMC 的主要改进方向是：

```text
replace heuristic router with a more reliable task classifier / evidence-condition classifier.
```

## 10. 当前方法边界

TCMC 当前不声称解决：

- LoCoMo multi-hop subjective inference；
- 所有开放域对话推断；
- learned router；
- parametric memory update；
- full benchmark SOTA。

当前更稳的 claim：

```text
TCMC improves budgeted evidence construction for long-horizon assistant memory tasks, especially update/conflict and multi-session stress settings, and generalizes to LoCoMo temporal reasoning.
```
