# PRISM-Aware Positioning

日期：2026-05-23

## 为什么 PRISM 需要认真处理

PRISM: Pareto-Efficient Retrieval over Intent-Aware Structured Memory for Long-Horizon Agents 是 2026-05-12 的同期 arXiv 工作。
它和我们的共同点很明显：

- 都关注 long-horizon agent memory；
- 都反对把更多 raw context 直接塞给 reader；
- 都强调 accuracy--context-cost frontier；
- 都是 training-free / inference-time；
- 都涉及 intent/task-aware memory access。

因此不能假装无关。正确做法是把它放进 related work，并明确技术对象差异。

## 最清楚的区分

| Axis | PRISM | RC-TCMC |
| --- | --- | --- |
| Main object | Graph-structured memory retrieval path / compressed evidence bundle | Reader-facing compiled evidence object `E_z` |
| Main question | Which graph paths/evidence bundles should be retrieved under cost? | What intermediate evidence representation should the reader consume under budget? |
| Method emphasis | Hierarchical bundle search, query-sensitive edge costing, evidence compression, adaptive intent routing | Operation routing, budgeted evidence selection, schema compilation, reader-calibrated readout |
| Evidence for novelty | Pareto frontier on LoCoMo | Same-selection rendering ablation plus cross-reader S500 gains |
| Best paper-safe framing | retrieval-side structured memory | readout-side evidence compilation |

## 我们最重要的新证据

Same-selection rendering ablation:

- 固定 `selected_memory_ids`；
- compiled evidence accuracy: `0.5380`；
- raw chronological accuracy: `0.4620`；
- compiled rendered tokens: `1485`；
- raw rendered tokens: `9225`。

这说明我们的核心贡献不是“检索到了不同东西”，而是：

> the same evidence sources become more useful when compiled into a reader-facing task schema.

## 论文里应该怎么说

Paper-safe sentence:

> Concurrent structured-memory retrieval systems such as PRISM reinforce the need to optimize the accuracy--context-cost frontier. RC-TCMC targets a complementary layer: after evidence sources are selected, it compiles them into reader-facing operation-specific evidence objects. Our same-selection ablation fixes the memory IDs and shows that compiled evidence improves accuracy while reducing rendered tokens, separating evidence representation from source retrieval.

## 不要怎么说

不要说：

- PRISM 不相关；
- 我们比 PRISM 更强；
- PRISM 只是 retrieval，我们才是 memory；
- 我们已经解决所有 long-horizon memory。

更稳的说法：

- PRISM 是 retrieval-side structured memory；
- RC-TCMC 是 reader-facing evidence compilation；
- 两者可以组合；
- 我们当前实验重点证明 representation layer 独立有价值。
