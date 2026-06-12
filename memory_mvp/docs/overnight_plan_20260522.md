# 2026-05-22 Overnight Plan

## 长线目标

把当前项目从 MVP 推到更接近 ICLR / ICML / NeurIPS 主会要求的证据形态：

1. 不只证明一个模型有效，而是证明 reader-calibrated TCMC 能跨 reader model 泛化。
2. 不只给一个 4096 点，而是补 budget curve，证明 under token budget 的优势。
3. 不只报 overall，而是按 LongMemEval 能力切片报告，解释方法到底解决了什么。
4. 不只报点估计，而是补 paired bootstrap CI，证明提升不是偶然样本波动。
5. 不再使用不稳定的 versioned route 默认策略，所有新实验默认 conservative auto。

## 今晚执行策略

优先级从高到低：

1. LongMemEval-S500 heldout450 budget curve
   - answer models: `qwen3.5-flash`, `deepseek-chat`
   - methods: `relevance_topk`, reader-calibrated TCMC
   - budgets: 1024, 2048, 4096, 8192
   - 4096 已有，runner 会跳过或复用；主要补 1024/2048/8192。

2. Judge all new predictions
   - judge model: `deepseek-v4-flash`
   - report overall and by type.

3. Bootstrap CI
   - overall
   - knowledge-update
   - multi-session
   - temporal-reasoning

4. 汇总表
   - 输出 CSV 和 Markdown。
   - 重点看是否形成稳定结论：
     - TCMC 是否在多个 budget 上优于 relevance_topk。
     - Qwen 和 DeepSeek 是否方向一致。
     - 哪些能力切片仍是瓶颈。

5. 如果 6 小时内还有时间，再补 LoCoMo-QA500 conservative TCMC。

## 当前保守结论

S500 formal split 已经显示：

- Qwen3.5-Flash: model-aware TCMC `0.5844` vs relevance `0.2067`
- DeepSeek-Chat: model-aware TCMC `0.6333` vs relevance `0.1978`

这说明主线不应该再写成“某个固定模型上的启发式提升”，而应该写成：

> Long-horizon assistants need reader-calibrated task-conditioned memory compilation under token budgets.

## 明早优先看什么

1. `results/overnight_20260522_reader_calibrated/overnight.log`
2. `results/overnight_20260522_reader_calibrated/summary.md`
3. `results/overnight_20260522_reader_calibrated/summary.csv`
