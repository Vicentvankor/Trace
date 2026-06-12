# Same-Selection Rendering Ablation

日期：2026-05-23

## 目的

这个实验用于回应两个潜在审稿质疑：

1. RC-TCMC 是否只是找到了不同的 memories？
2. RC-TCMC 是否只是 prompt engineering？

控制变量设置：

- 固定 `routed_bec@4096` 已选择的 `selected_memory_ids`；
- 不重新检索、不重新选择；
- 只改变 reader 看到的表示形式：
  - compiled evidence object；
  - raw chronological memory list。

因此这个实验隔离的是：

> 同一批 evidence source，被编译成任务证据对象是否比原始 memory list 更容易被 reader 使用。

## 结果

LongMemEval-S500，DeepSeek-v4-Flash reader/judge，500 examples。

| Group | n | Compiled | Same-selection raw | Delta | Compiled-only | Raw-only | Compiled tokens | Raw tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 500 | 0.5380 | 0.4620 | +0.0760 | 59 | 21 | 1484.79 | 9225.35 |
| Knowledge-update | 78 | 0.7821 | 0.6795 | +0.1026 | 15 | 7 | 705.92 | 11356.06 |
| Multi-session | 133 | 0.4211 | 0.3233 | +0.0977 | 22 | 9 | 2133.98 | 15122.35 |
| Single-session-preference | 30 | 0.4333 | 0.1667 | +0.2667 | 10 | 2 | 964.83 | 7169.33 |
| Temporal-reasoning | 133 | 0.2180 | 0.1504 | +0.0677 | 9 | 0 | 814.08 | 3973.93 |

## 结论

这个结果对论文主线很重要：

- 不是只靠 selection。选中的 memory IDs 完全相同，compiled evidence 仍然高出 +7.6pp。
- 不是只靠更多上下文。compiled evidence 平均只用 1.5K rendered memory tokens，而 raw 同源 memories 需要 9.2K tokens。
- 不是普通 top-k RAG。raw memory list 把更新、干扰、冗余、跨 session evidence 混在一起；RC-TCMC 把它变成 reader 可消费的 schema。
- 最强收益来自 preference、knowledge-update、multi-session，这符合论文的 task-conditioned evidence compilation 叙事。

## 论文可用表述

> To separate source selection from evidence rendering, we run a same-selection ablation: for every example, we keep exactly the same selected memory IDs as routed BEC, but render them either as a raw chronological memory list or as a compiled evidence object. Compiled rendering improves accuracy from 0.462 to 0.538 while reducing rendered memory tokens from 9225 to 1485 on average. This supports the claim that RC-TCMC is not merely retrieving different memories; it changes the reader-facing evidence representation.

## 文件

- Raw predictions: `results/rendering_ablation_s500_same_selection/predictions_raw_same_selection_k4096.jsonl`
- Raw judged: `results/rendering_ablation_s500_same_selection/judged_raw_same_selection_k4096.jsonl`
- Summary CSV: `results/rendering_ablation_s500_same_selection/rendering_ablation_summary.csv`
- Summary MD: `results/rendering_ablation_s500_same_selection/rendering_ablation_summary.md`
- Runner: `src/run_fixed_selection_rendering.py`
- Summarizer: `scripts/summarize_rendering_ablation.py`
