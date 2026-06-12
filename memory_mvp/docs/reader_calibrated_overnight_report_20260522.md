# Reader-Calibrated Overnight Report

## 一句话结论

RC-TCMC 的主要优势不是把更多 memory 塞进 prompt，而是把 memory 编译成 reader 能使用的任务证据；在两个 reader 上，2048-token RC-TCMC 已经超过 8192-token relevance top-k。

## 主预算曲线

| Reader | Budget | Relevance top-k | RC-TCMC | Delta |
| --- | ---: | ---: | ---: | ---: |
| deepseek-chat | 1024 | 0.1200 | 0.3511 | +0.2311 |
| deepseek-chat | 2048 | 0.1622 | 0.5489 | +0.3867 |
| deepseek-chat | 4096 | 0.1978 | 0.6333 | +0.4355 |
| deepseek-chat | 8192 | 0.3089 | 0.6178 | +0.3089 |
| qwen3.5-flash | 1024 | 0.1244 | 0.3511 | +0.2267 |
| qwen3.5-flash | 2048 | 0.1622 | 0.5289 | +0.3667 |
| qwen3.5-flash | 4096 | 0.2067 | 0.5844 | +0.3777 |
| qwen3.5-flash | 8192 | 0.3089 | 0.5822 | +0.2733 |

## 预算效率

| Reader | RC-TCMC@2048 | Relevance@8192 | Margin |
| --- | ---: | ---: | ---: |
| deepseek-chat | 0.5489 | 0.3089 | +0.2400 |
| qwen3.5-flash | 0.5289 | 0.3089 | +0.2200 |

## 4096-token 主结果

| Reader | Method | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deepseek-chat | Relevance top-k | 0.1978 | 0.1429 | 0.1250 | 0.9000 | 0.0000 | 0.1587 | 0.0750 |
| deepseek-chat | RC-TCMC | 0.6333 | 0.8286 | 0.6583 | 0.8800 | 0.3333 | 0.8889 | 0.3250 |
| qwen3.5-flash | Relevance top-k | 0.2067 | 0.1429 | 0.1333 | 0.9400 | 0.0370 | 0.1429 | 0.0833 |
| qwen3.5-flash | RC-TCMC | 0.5844 | 0.7000 | 0.6333 | 0.9200 | 0.0370 | 0.8889 | 0.2917 |

## Bootstrap CI 摘要

| Reader | Budget | Slice | Delta | 95% CI | Wins/Losses |
| --- | ---: | --- | ---: | --- | ---: |
| deepseek-chat | 1024 | Overall / 总体 | +0.2311 | [0.1911, 0.2733] | 107/3 |
| deepseek-chat | 1024 | Knowledge update / 知识更新 | +0.3429 | [0.2286, 0.4571] | 24/0 |
| deepseek-chat | 1024 | Multi-session / 多会话聚合 | +0.2250 | [0.1500, 0.3083] | 28/1 |
| deepseek-chat | 1024 | Temporal reasoning / 时间推理 | +0.2167 | [0.1417, 0.2919] | 27/1 |
| deepseek-chat | 2048 | Overall / 总体 | +0.3867 | [0.3400, 0.4356] | 181/7 |
| deepseek-chat | 2048 | Knowledge update / 知识更新 | +0.6571 | [0.5286, 0.7714] | 47/1 |
| deepseek-chat | 2048 | Multi-session / 多会话聚合 | +0.3750 | [0.2833, 0.4667] | 46/1 |
| deepseek-chat | 2048 | Temporal reasoning / 时间推理 | +0.2083 | [0.1250, 0.2917] | 28/3 |
| deepseek-chat | 8192 | Overall / 总体 | +0.3089 | [0.2600, 0.3578] | 153/14 |
| deepseek-chat | 8192 | Knowledge update / 知识更新 | +0.3286 | [0.2000, 0.4571] | 26/3 |
| deepseek-chat | 8192 | Multi-session / 多会话聚合 | +0.4750 | [0.3750, 0.5750] | 61/4 |
| deepseek-chat | 8192 | Temporal reasoning / 时间推理 | +0.1750 | [0.0917, 0.2583] | 26/5 |
| qwen3.5-flash | 1024 | Overall / 总体 | +0.2267 | [0.1867, 0.2689] | 105/3 |
| qwen3.5-flash | 1024 | Knowledge update / 知识更新 | +0.3429 | [0.2286, 0.4571] | 24/0 |
| qwen3.5-flash | 1024 | Multi-session / 多会话聚合 | +0.2250 | [0.1500, 0.3083] | 28/1 |
| qwen3.5-flash | 1024 | Temporal reasoning / 时间推理 | +0.2000 | [0.1250, 0.2750] | 25/1 |
| qwen3.5-flash | 2048 | Overall / 总体 | +0.3667 | [0.3200, 0.4133] | 168/3 |
| qwen3.5-flash | 2048 | Knowledge update / 知识更新 | +0.5857 | [0.4714, 0.7000] | 41/0 |
| qwen3.5-flash | 2048 | Multi-session / 多会话聚合 | +0.3667 | [0.2833, 0.4583] | 44/0 |
| qwen3.5-flash | 2048 | Temporal reasoning / 时间推理 | +0.2167 | [0.1417, 0.3000] | 27/1 |
| qwen3.5-flash | 8192 | Overall / 总体 | +0.2733 | [0.2244, 0.3200] | 140/17 |
| qwen3.5-flash | 8192 | Knowledge update / 知识更新 | +0.3000 | [0.1714, 0.4286] | 25/4 |
| qwen3.5-flash | 8192 | Multi-session / 多会话聚合 | +0.4500 | [0.3500, 0.5500] | 58/4 |
| qwen3.5-flash | 8192 | Temporal reasoning / 时间推理 | +0.1500 | [0.0667, 0.2333] | 23/5 |

## 目前最重要的发现

1. `Selection quality / 选择质量` 已经升级为 `Evidence compilation / 证据编译`：单纯 relevance 增加预算会提升，但远不如 TCMC 把记忆组织成 task-conditioned evidence。
2. `More context / 更多上下文` 不是单调收益：Qwen RC-TCMC 从 4096 到 8192 基本不涨，DeepSeek 从 4096 到 8192 还略降。
3. `Cross-reader robustness / 跨读者稳健性` 初步成立：Qwen3.5-Flash 和 DeepSeek-Chat 都有大幅正提升，且 bootstrap CI 远离 0。
4. `Preference memory / 偏好记忆` 仍是短板：当前 compact profile schema 对 preference slice 支撑不足，尤其 Qwen 几乎没有提升。
5. `Temporal reasoning / 时间推理` 有稳定提升但绝对分数仍低，是下一阶段最值得补 operator/schema 的方向。

补充 probe：新增 `preference_recommendation_answer / 偏好推荐读出提示词` 后，仅替换 preference slice，Qwen preference accuracy 从 0.0370 到 0.3333，DeepSeek 从 0.3333 到 0.4074。若只作为 merged heldout probe，整体会变成 Qwen 0.6022、DeepSeek 0.6378。这个结果暂时不能作为正式主表，因为它是在 heldout 诊断后提出的，但它清楚指出下一版方法应该加入 preference recommendation operator。

## Component ablation / 组件消融

已有缓存消融重新汇总在：

- `results/paper_freeze_20260521/component_ablation_table.md`
- `results/paper_freeze_20260521/component_ablation_pairwise.md`

最重要的组件结论：

1. 在 LongMemEval-S500 上，`relevance_selection -> budgeted_evidence_coverage` 带来最大增益：+0.3460，wins/losses = 176/3。
2. `budgeted_evidence_coverage -> task_conditioned_compiler` 继续带来 +0.0300，说明 schema/compiler 有额外贡献，但不是唯一来源。
3. 早期 `slot_and_versioned_readout` 在 S500 上整体回退 -0.0360，说明 versioned route 不能无条件启用；这正是 reader calibration 必要性的证据。
4. `nonoracle_router_v4` 在 S500 上从 0.5320 拉回到 0.6240，说明路由/校准不是 cosmetic layer，而是在避免错误 operator。
5. LoCoMo-QA500 从 0.4300 到 0.5040，提升小于 LongMemEval，但 temporal slice 从 0.2967 到 0.6923，说明方法在时间类问题上有外部迁移信号。

## Qualitative cases / 定性案例

已提取两组最关键案例：

- `docs/cases_deepseek_tcmc2048_vs_relevance8192.md`
- `docs/cases_qwen_tcmc2048_vs_relevance8192.md`

Pairwise counts：

| Reader | Comparison | TCMC wins | Relevance wins | Both correct | Both wrong |
| --- | --- | ---: | ---: | ---: | ---: |
| DeepSeek-Chat | RC-TCMC@2048 vs relevance@8192 | 135 | 27 | 112 | 176 |
| Qwen3.5-Flash | RC-TCMC@2048 vs relevance@8192 | 125 | 26 | 113 | 186 |

这些 case 直接支持核心叙事：relevance@8192 经常包含 answer evidence，但同时混入大量无关或旧证据，reader 会读错或保守拒答；RC-TCMC@2048 通过 evidence table / chain schema 把关键证据变成更容易读的输入。

## 下一步建议

1. 短线：把这份 overnight 结果作为当前主表冻结，优先补 qualitative case study，展示 relevance@8192 失败而 RC-TCMC@2048/4096 成功的样本。
2. 短线：专门诊断 preference slice，判断是 schema 缺失、reader 不会读 profile，还是 judge/答案形式问题。
3. 长线：把方法命名稳定为 RC-TCMC，并把贡献从 memory selection 扩展为 reader-calibrated evidence compilation under budget。
4. 长线：下一轮实验不要盲目加模型，应该优先补 ablation：router、coverage selector、compiler schema、specialist operators、reader calibration 各自贡献。
