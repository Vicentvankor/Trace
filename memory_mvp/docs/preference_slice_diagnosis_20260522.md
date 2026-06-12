# Preference Slice Diagnosis

## 结论

`single-session-preference / 单会话偏好` 不是当前 RC-TCMC 的主要胜利点，也是后续论文版需要单独处理的短板。

核心问题不是简单的 `memory selection / 记忆选择`，而是 `task-output mismatch / 任务输出不匹配`：

- 当前 preference compiler 更像在生成 `preference profile / 偏好画像`；
- LongMemEval 的 gold answer 往往期待 `personalized recommendation / 个性化建议`；
- judge 会把“只描述用户偏好、没有给出具体建议”的答案判错。

## 当前结果

| Reader | Budget | Preference Acc |
| --- | ---: | ---: |
| Qwen3.5-Flash RC-TCMC | 4096 | 0.0370 |
| Qwen3.5-Flash RC-TCMC | 8192 | 0.0370 |
| DeepSeek-Chat RC-TCMC | 4096 | 0.3333 |
| DeepSeek-Chat RC-TCMC | 8192 | 0.2222 |

## Preference recommendation prompt probe / 偏好推荐提示词探针

我新增了一个隔离 prompt mode：

```text
preference_recommendation_answer
```

它不改变 selector，只改变 preference subset 的读出目标：要求模型回答当前推荐问题，而不是只输出偏好画像。

Probe artifacts:

- `results/preference_recommendation_probe_20260522/qwen/judged_preference_recommendation_k4096_summary.csv`
- `results/preference_recommendation_probe_20260522/deepseek/judged_preference_recommendation_k4096_summary.csv`
- `results/preference_recommendation_probe_20260522/merged/qwen_main_with_preference_recommendation_probe_k4096.jsonl`
- `results/preference_recommendation_probe_20260522/merged/deepseek_main_with_preference_recommendation_probe_k4096.jsonl`

Probe result:

| Reader | Old preference acc | Probe preference acc | Merged overall if replacing preference slice |
| --- | ---: | ---: | ---: |
| Qwen3.5-Flash | 0.0370 | 0.3333 | 0.6022 |
| DeepSeek-Chat | 0.3333 | 0.4074 | 0.6378 |

Interpretation:

> Preference failures are strongly affected by the readout objective. A recommendation-oriented prompt fixes many Qwen failures and modestly improves DeepSeek.

Important caveat:

> This is a post-hoc heldout probe, not yet a formal main-result replacement. For a clean paper claim, freeze this operator and evaluate it on a new split or through a calibration-only selection protocol.

## 典型失败模式

### 1. Profile-only answer / 只输出偏好画像

Question:

> Can you suggest some accessories that would complement my current photography setup?

Gold expects:

> Sony-compatible accessories or high-quality photography gear.

Qwen prediction describes:

> Sony A7R IV compatibility, portability, mobile shooting.

Judge marks it wrong because the answer does not actually suggest concrete accessories.

Implication:

> Preference tasks need a `recommendation schema / 推荐 schema` rather than only a `preference profile schema / 偏好画像 schema`。

### 2. Wrong evidence focus / 证据焦点错位

Question:

> What should I serve for dinner this weekend with my homegrown ingredients?

Gold expects:

> Dinner suggestions using homegrown cherry tomatoes, basil, and mint.

Current predictions often retrieve or compile cocktail/mixology memories and infer spicy/fruity preferences.

Implication:

> The selector needs distinguish `domain-matched preference evidence / 领域匹配偏好证据` from globally similar lifestyle preferences.

### 3. Missing preparation resources / 漏掉已准备资源

Question:

> I’m a bit anxious about getting around Tokyo. Do you have any helpful tips?

Gold expects:

> Use the user's Suica card and TripIt app.

Current predictions mention money exchange or local customs but miss the concrete resources.

Implication:

> Preference routing should include `resource-aware personalization / 资源感知个性化`，not only topic preference.

## 对长线目标的影响

这不是坏消息。它反而帮我们把论文边界讲清楚：

1. RC-TCMC 已经强力解决 `knowledge-update / 知识更新`、`multi-session / 多会话聚合`、`user facts / 用户事实`；
2. `preference / 偏好` 暴露了更高阶 memory task：不是找事实，而是把历史偏好转化成当前建议；
3. 下一版方法可以把 preference 作为一个独立 operator，而不是强行塞进普通 evidence table。

## 下一步实现建议

实现一个 `preference_recommendation_operator / 偏好推荐算子`：

1. 输入：question + selected preference evidence；
2. 编译 schema：
   - `user goal / 用户当前目标`
   - `relevant preferences / 相关偏好`
   - `constraints and resources / 约束与已有资源`
   - `avoid / 不应推荐`
3. 输出要求：
   - 必须给出 short personalized recommendation；
   - 不允许只列 preference profile；
   - 若证据不足，再输出 `INSUFFICIENT`。

这个方向符合高分主会目标，因为它把方法从“检索事实”进一步推到“memory-conditioned action / 基于记忆的行动建议”，比普通 RAG reranking 更像长期助手 memory。
