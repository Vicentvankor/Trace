# TCMC 论文骨架

工作标题：

```text
When Long Context Is Not Memory:
Task-Conditioned Memory Compilation for Long-Horizon LLM Assistants
```

中文定位：

```text
长上下文不等于长期记忆。长期助手的关键瓶颈不是能塞多少历史，而是在预算受限时能否把历史编译成当前任务可读、可用、抗干扰的证据。
```

## 1. Abstract 草稿

Long-context language models can process increasingly large inputs, but long-horizon assistant tasks still fail when relevant memories are stale, conflicting, redundant, or scattered across sessions. We study memory use under a fixed token budget and argue that the key bottleneck is not raw context length alone, but task-conditioned evidence construction. We propose **Task-Conditioned Memory Compiler (TCMC)**, a training-free inference-time framework that routes each query to a memory task type, compiles candidate memories into task-compatible evidence units, selects evidence under a token budget, and invokes task-specific readers or operators. On LongMemEval-S500 and a LongMemEval mixed stress suite, TCMC substantially outperforms relevance top-k and budgeted evidence coverage baselines while using fewer rendered memory tokens. On LoCoMo-QA500, TCMC improves temporal reasoning through relative-time and duration-aware compilation, while revealing that multi-hop conversational inference remains a distinct readout challenge. These results suggest that long-horizon memory systems should optimize evidence construction, not merely retrieval depth or context size.

## 2. Introduction 结构

核心开场：

- 长上下文模型越来越强，但长期记忆任务仍然失败；
- 失败不是因为上下文窗口不够，而是 memory selection / evidence construction 不匹配任务；
- 普通 relevance top-k 在 temporal update、multi-session aggregation、conflict update 场景下很弱；
- full context / brute-force context 也不一定最优，因为冗余和冲突会增加 reader burden；
- 真实 memory system 需要在 token budget 下决定：选什么、如何组织、用什么 operator 读。

论文主张：

```text
Long-horizon memory should be treated as task-conditioned evidence compilation under budget, not as generic top-k retrieval.
```

贡献点：

1. **Problem framing**：形式化 budgeted long-horizon memory as task-conditioned evidence construction。
2. **Method**：提出 TCMC，一个 training-free / inference-time memory compiler，包含 task router、evidence compiler、budgeted selector、task-specific reader/operator。
3. **Benchmark protocol**：构造 LongMemEval mixed stress suite，覆盖 conflict update、multi-session aggregation、temporal shift 等场景。
4. **Empirical findings**：在 LongMemEval-S500 和 mixed stress 上，TCMC_nonoracle 明显优于 relevance top-k / BEC；在 LoCoMo-QA500 上 temporal 泛化有效，但 multi-hop 暴露 inferential readout bottleneck。

## 3. Problem Formulation

给定：

- query `q`
- memory bank `M = {m_i}`
- token budget `B`
- memory item `m_i = (text_i, time_i, source_i, cost_i, meta_i)`

目标：

```text
Construct evidence E_B from M such that cost(E_B) <= B and answer quality A(q, E_B) is maximized.
```

和普通 retrieval 的区别：

- retrieval top-k 只优化 generic relevance；
- TCMC 优化 task-conditioned utility；
- 不同任务需要不同 evidence representation：
  - knowledge update 需要 latest/versioned evidence；
  - multi-session 需要 aggregation chain；
  - temporal reasoning 需要 event-time normalization；
  - abstention 需要 missing-evidence detection；
  - LoCoMo temporal 需要 relative-time anchoring。

## 4. Method

TCMC pipeline：

```text
Input: query q, memory bank M, token budget B
1. z = TaskRouter(q, M)
2. U_z = EvidenceCompiler_z(q, M)
3. E_B = BudgetedSelector_z(U_z, B)
4. P = Composer_z(E_B, q)
5. answer = Reader_z(P)
```

组件：

- **Task Router**：判断 query 属于 knowledge-update、multi-session、temporal、single-session、LoCoMo temporal 等；
- **Evidence Compiler**：把 raw memory 转换成 task-compatible evidence units；
- **Budgeted Selector**：在 token budget 下选择 evidence；
- **Composer**：把 evidence 排成可读 schema；
- **Reader / Operator**：执行 task-specific reading，例如 versioned latest、count/sum/duration、relative-time normalization。

当前实现：

- `TCMC_nonoracle`：可部署 heuristic router；
- `TCMC_oracle_adaptive/current_best_oracle_like`：开发用 upper bound；
- `compiler_v1/v2`：不同阶段的 compiler ablation；
- `routed_bec`：Budgeted Evidence Coverage baseline。

## 5. Experiments

### 5.1 Datasets

LongMemEval-S500：

- 官方 LongMemEval-S 子集；
- 用于主任务能力评估；
- 按 question type 报告 knowledge-update、multi-session、temporal 等。

LongMemEval Mixed-Stress：

- 从 LongMemEval 构造的 stress suite；
- 重点覆盖 knowledge-update 和 multi-session；
- 用于检验冲突、冗余、跨 session 聚合下的 selection / compilation 能力。

LoCoMo-QA500：

- 外部 conversational memory 泛化；
- 当前主要使用 temporal slice 验证 relative-time / duration operator；
- multi-hop 作为失败分析，不作为当前核心 claim。

### 5.2 Baselines

- relevance top-k；
- routed BEC；
- compiler_v1；
- compiler_v2；
- TCMC_nonoracle；
- oracle-like upper bound。

### 5.3 Metrics

- semantic judge accuracy；
- per-type accuracy；
- rendered memory tokens；
- estimated input tokens；
- pairwise win/loss；
- oracle gap。

## 6. Main Results

冻结结果目录：

```text
results/paper_freeze_20260521/
```

关键结果：

```text
LongMemEval-S500 @4096:
relevance_topk       = 0.1920
routed_bec           = 0.5380
TCMC_nonoracle       = 0.6240
TCMC_oracle_adaptive = 0.6300

LongMemEval-Mixed-Stress @4096:
relevance_topk            = 0.1218
routed_bec                = 0.4744
TCMC_nonoracle            = 0.6603
current_best_oracle_like  = 0.6603

LoCoMo-QA500 @4096:
routed_bec                  = 0.4300
TCMC_nonoracle_temporal     = 0.4480
temporal_duration_oracle    = 0.4520
```

主要结论：

- BEC 已经大幅超过 relevance top-k，说明 budgeted evidence selection 很重要；
- TCMC 进一步超过 BEC，说明 task-conditioned compilation 带来额外收益；
- nonoracle 接近 oracle upper bound，说明 router 不是不可逾越瓶颈；
- LoCoMo temporal 有外部泛化，multi-hop 暂时不是当前方法强项。

## 7. Ablation

Mixed-stress staged ablation：

```text
relevance_topk                 = 0.1218
budgeted_evidence_coverage     = 0.4744  (+0.3526)
task_conditioned_compiler_v1   = 0.5833  (+0.1090)
plus_versioned_update          = 0.5962  (+0.0128)
compiler_v2                    = 0.6474  (+0.0513)
current_best_oracle_like       = 0.6603  (+0.0128)
TCMC_nonoracle                 = 0.6603  (+0.0000 vs oracle-like)
```

应强调：

- 最大跃迁来自 evidence coverage；
- 第二大跃迁来自 task-conditioned compiler；
- versioned update 和 compiler_v2 是稳定补强；
- nonoracle gap 小，说明 deployable router 有潜力。

## 8. Failure Analysis

当前已知失败：

- LongMemEval remaining bottleneck：schema_miss / selector_miss / operator_or_schema_miss；
- LoCoMo multi-hop：即使用 oracle evidence sources，hop graph / inference chain 仍不提升；
- LoCoMo multi-hop 错误多为 likely / counterfactual / trait inference，不是普通 memory selection。

论文写法：

```text
We do not claim to solve all conversational multi-hop inference. Instead, our evidence suggests that memory compilation improves budgeted evidence construction, while inferential readout remains a separate challenge.
```

### 8.1 Nonoracle vs Oracle Gap

S500：

```text
TCMC_nonoracle       = 0.6240
TCMC_oracle_adaptive = 0.6300
oracle-only correct  = 3/500
nonoracle-only correct = 0/500
```

Mixed-Stress：

```text
TCMC_nonoracle           = 0.6603
current_best_oracle_like = 0.6603
oracle-only correct      = 0/156
nonoracle-only correct   = 0/156
```

Gap 解释：

```text
After heuristic_v4, the remaining deployable gap is nearly closed. On S500, the last failures are a small number of aggregation/update boundary cases; on mixed-stress, the deployable router exactly matches the oracle-like policy.
```

这意味着下一步最值得优化的是 task router，而不是继续堆新的 reader prompt。

## 9. Limitations

- 当前 router 是 heuristic，不是 learned classifier；
- stress suite 需要进一步公开化、冻结构造脚本；
- judge 依赖 DeepSeek API，需要补 judge consistency；
- cross-model validation 尚未完成；
- LoCoMo multi-hop 暂无增益。

## 10. 下一步论文工程

优先级：

1. 完成 oracle gap analysis；
2. 把 Mixed-Stress protocol 写成独立 benchmark section；
3. 补 budget curve figure；
4. 做 cross-model smoke；
5. 生成第一版英文论文草稿。
