# Query-Conditioned Temporal Selection

## 1. 方法目标

当前项目的核心问题是：

> 在固定 memory budget 下，选择哪些 memories 最能帮助 reader 回答当前问题？

普通 relevance top-k 只看 query-memory 相似度，容易选到语义相关但已经过时的 stale memory。普通 recency top-k 只看时间，容易选到最新但与问题无关的 memory。

Query-conditioned temporal selection 的目标是把两者区分开：

- 如果问题在问当前状态、最新偏好、现在的位置、最新记录等，应该提高 recent memory 的权重，并压制被后续 memory 覆盖的旧 memory。
- 如果问题明确在问过去、之前、最初、某个历史阶段，则不应该盲目偏向最新 memory。
- 如果问题没有明显时间意图，则 temporal bias 应该弱化，避免 recency 误导。

因此，它不是简单加 recency，而是让 query 决定 temporal scoring 是否应该启用。

## 2. 当前实现

当前代码里的方法包括：

- `ours_query_temporal`
- `ours_query_temporal_adaptive`

核心流程分三步。

### 2.1 Query temporal profiling

先根据 question 估计两个 gating 系数：

```text
temporal_scale, suppress_scale = g(q)
```

其中：

- `temporal_scale` 控制 recency boost 的强度。
- `suppress_scale` 控制 stale-memory suppression 的强度。

当前规则：

```text
如果问题包含 historical markers:
  before / previous / prior / earlier / old / original / first / initial / during
  => temporal_scale = 0.0, suppress_scale = 0.0

如果问题包含 current markers:
  now / current / latest / recent / updated / changed / today / right now
  => temporal_scale = 1.0, suppress_scale = 1.0

如果问题像是在问 profile/state:
  what is my ...
  where do I ...
  who is my ...
  how many ... do I have ...
  => temporal_scale = 0.7, suppress_scale = 0.8

否则:
  temporal_scale = 0.25, suppress_scale = 0.0
```

### 2.2 Candidate scoring

对每条 memory `m_i` 计算：

```text
score_i =
  alpha * relevance(q, m_i)
  + beta * coverage_gain(q, m_i | S)
  + delta * temporal_scale(q) * recency(m_i)
  - gamma * redundancy(m_i, S)
  - eta * suppress_scale(q) * stale_risk(m_i)
```

其中：

- `relevance`：query 和 memory 的词面相似度。
- `coverage_gain`：该 memory 新覆盖了多少 query token。
- `recency`：memory 的相对时间新鲜度。
- `redundancy`：和已选 memory 的重复度。
- `stale_risk`：如果一条旧 memory 被后续高重叠 memory 覆盖，则增加惩罚。

### 2.3 Greedy budgeted selection

在给定 budget `k` 下，每轮选择当前 `score_i` 最高的 memory，直到选满 `k`：

```text
S = {}
while |S| < k:
  pick argmax_i score_i
```

adaptive 版本额外增加 early stopping：

```text
如果新增 memory 的 marginal gain 低于 threshold，则停止选择
```

这对应当前项目里的一个重要发现：更多 memory 会增加 reader burden，证据召回提升不一定带来最终回答提升。

## 3. 和已有方法的区别

| 方法 | 看 relevance | 看 recency | 看 conflict/stale | 由 query 控制 temporal bias | adaptive stop |
| --- | --- | --- | --- | --- | --- |
| relevance_topk | yes | no | no | no | no |
| recency_topk | no | yes | no | no | no |
| ours_coverage | yes | no | no | no | optional |
| ours_temporal_suppress | yes | yes | yes | no | optional |
| ours_query_temporal | yes | gated | gated | yes | optional |

Query-conditioned temporal selection 的定位是：

> 让 temporal / stale suppression 不再是固定全局规则，而是由当前问题的时间意图触发。

## 4. 当前实验结果

在 `LongMemEval-S500 knowledge-update conflict4` stress set 上：

| 方法 | Budget | Judge Acc | EM | F1 | Evidence Recall | Avg Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 32 | 0.3333 | 0.1282 | 0.1765 | 0.9231 | 32.00 |
| recency_topk | 32 | 0.5513 | 0.2949 | 0.3361 | 0.6282 | 32.00 |
| ours_temporal_suppress_adaptive | 16 | 0.4103 | 0.2308 | 0.2599 | 0.3590 | 15.65 |
| ours_query_temporal | 8 | not run | 0.1667 | 0.1939 | not run | 8.00 |
| ours_query_temporal_adaptive | 16 | not run | 0.1410 | 0.1691 | not run | 9.42 |

这说明当前 query-only temporal gating 没有超过 V2.6 的 `ours_temporal_suppress_adaptive`。因为 EM/F1 已经明显更低，暂时不值得再花 API token 跑 judge。

## 5. 关键负结果

当前版本的问题是：

> 只看 query 文本，无法稳定判断一个问题是否需要 knowledge update / stale suppression。

LongMemEval 的很多 knowledge-update 问题并不会显式写出 `now`、`latest`、`current`。例如问题可能只是问：

```text
What is my personal best time?
```

这个问题实际上需要最新记录，但 query 文本不一定包含明显 current marker。只靠 query pattern 会低估 temporal intent，导致 stale suppression 没有充分启用。

因此，query-conditioned 是正确方向，但 query-only 不够。

## 6. 下一版方法：Query + Memory-Conditioned Temporal Selection

下一步应该把 temporal gating 从：

```text
g(q)
```

升级成：

```text
g(q, M)
```

也就是同时看 query 和 memory bank。

核心思想：

1. 先找出和 query 高相关的一组候选 memories。
2. 检查这些候选里是否存在多个高重叠、不同时间的版本。
3. 如果存在 version chain，则说明当前问题可能涉及 update/conflict。
4. 对旧版本施加 stale penalty，对新版本提高 temporal priority。
5. 如果 query 明确要求 historical answer，则反过来关闭 stale suppression。

新的 scoring 可以写成：

```text
score_i =
  alpha * relevance(q, m_i)
  + beta * coverage_gain(q, m_i | S)
  + lambda(q, M) * recency(m_i)
  - gamma * redundancy(m_i, S)
  - mu(q, M) * stale_risk(m_i | M)
```

其中：

```text
lambda(q, M), mu(q, M)
```

不只由 query marker 决定，还由 memory bank 中是否存在 update/conflict pattern 决定。

## 7. 论文里的表述建议

当前可以这样写方法动机：

> Temporal relevance is query-dependent. A recent memory is useful when the query asks for the user's current state, but harmful when the query asks about a past state. We therefore model temporal selection as a query-conditioned scoring problem instead of using a global recency prior.

但实验结论要更谨慎：

> A query-only temporal gate is insufficient on LongMemEval knowledge-update stress tests, because many update-seeking questions do not contain explicit temporal markers. This motivates a memory-conditioned temporal selector that detects competing memory versions before applying stale suppression.

这条负结果是有价值的，因为它直接说明 V3 的 Versioned Memory Graph 不是为了复杂而复杂，而是由实验失败模式推出来的。

## 8. 已实现：`ours_memory_temporal`

当前已经实现 `ours_memory_temporal` 和 `ours_memory_temporal_adaptive`。

它们对应上面的 `g(q, M)` 思路，不再只靠 query marker 判断是否启用 temporal bias，而是加入 memory bank 中的 competing-version signal。

### 8.1 Version signal

先计算每条 memory 和 query 的 relevance：

```text
rel_i = relevance(q, m_i)
```

然后只保留 query-relevant candidates：

```text
rel_i >= max(0.02, 0.35 * max_j rel_j)
```

在这些候选里，如果两条 memory：

- 时间不同；
- token overlap 足够高；
- 都和 query 相关；

则认为它们可能是同一事实的 competing versions。

当前 lightweight version strength：

```text
version_strength = max overlap(m_i, m_j)
```

### 8.2 Temporal gate

如果 query 明确是 historical query，比如包含：

```text
before / previous / prior / earlier / old / original / first / initial / during
```

则关闭 temporal override：

```text
temporal_scale = 0
suppress_scale = 0
```

否则，如果 memory bank 中存在 competing versions，则启用 memory-conditioned temporal bias：

```text
memory_temporal = min(1.0, 0.4 + version_strength)
memory_suppress = min(1.0, 0.5 + version_strength)
```

最终 gate 取 query signal 和 memory signal 的较大值：

```text
temporal_scale = max(query_temporal, memory_temporal)
suppress_scale = max(query_suppress, memory_suppress)
```

### 8.3 Final score

最终选择分数为：

```text
score_i =
  alpha * relevance(q, m_i)
  + beta * coverage_gain(q, m_i | S)
  + delta * temporal_scale(q, M) * recency(m_i)
  - gamma * redundancy(m_i, S)
  - eta * suppress_scale(q, M) * stale_risk(m_i | M)
```

这比 `ours_query_temporal` 更接近论文主方法，因为它把 update/conflict 的判断从 query-only heuristic 推进到 candidate-version detection。

### 8.4 当前命令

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

下一步真实实验建议：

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
