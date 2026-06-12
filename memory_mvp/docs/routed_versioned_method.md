# Routed Versioned Memory Selection

## 当前方法定位

当前方法不是完整 V3 的 Versioned Memory Graph，而是一个 V3-lite 版本：

- 默认使用 budgeted evidence coverage，避免在普通样本上引入过强的 recency/version bias。
- 当 memory bank 中出现明显的旧版本记录时，router 才启用 versioned stale suppression。
- 在固定预算下选择 memories，目标是减少 stale/conflict 干扰，而不是最大化 evidence recall。

## 方法流程

```mermaid
flowchart TD
    A["Query q + Memory bank M"] --> B["Detect update/conflict records"]
    B --> C{"Version route triggered?"}
    C -- "No" --> D["Budgeted Evidence Coverage"]
    C -- "Yes" --> E["Parse old-version records"]
    E --> F["Estimate stale penalties"]
    F --> G["Version-aware budgeted selection"]
    D --> H["Selected memories S"]
    G --> H
    H --> I["Strict answer prompt"]
    I --> J["DeepSeek-V4-Flash answer"]
```

## Scoring Intuition

对每条 memory，selector 估计：

```text
utility(m | q, M) =
    relevance(q, m)
  + coverage_gain(m, selected)
  + temporal_bonus(q, m)
  - stale_version_penalty(m, q, M)
```

然后在 memory-count budget 下贪心选择。当前实验仍然使用 memory-count budget，而不是严格 token knapsack；这是 MVP 阶段可接受的近似。

## 为什么要 routed

裸 `ours_versioned` 在 conflict/update stress 上有收益，但在 clean LongMemEval-S500 上会退化。原因是 version bias 在没有显式冲突时可能误伤普通 evidence。

所以我们引入 router：

- clean set：没有检测到显式 version conflict，触发率 0/500。
- conflict/update stress：检测到显式 stale conflict，触发率 64/78。

这个结果说明 router 的作用不是调参刷分，而是把 version-aware 逻辑限制在它应该生效的场景。

## 当前可写成论文的方法名

短期建议命名：

**Strict Routed Version-Aware Budgeted Memory Selection Plus**

主线表述：

> We route each query to stale-version filtering when old-version records are detected; otherwise, we fall back to relevance-heavy selection.

## Strict Variant

Reader-aware prompt composition did not improve results. The current method therefore handles stale memories before prompting:

1. detect old-version records;
2. if none exist, fall back to relevance-heavy top-k retrieval;
3. if old-version records exist, remove them from the candidate pool;
4. run version-aware budgeted selection on the filtered pool.

This is the current paper-facing selector:

`ours_routed_versioned_strict_plus`

## 当前边界

这个方法还不是完整主会版：

- conflict parsing 主要依赖显式旧版本记录；
- 没有通用 entity-attribute-value 抽取；
- budget 仍是 memory-count，不是精确 token knapsack；
- coverage 与 version scoring 仍是 heuristic approximation。

下一阶段应把显式旧版本解析升级为 `(entity, attribute, value, time, confidence)` 的 Versioned Memory Graph。
