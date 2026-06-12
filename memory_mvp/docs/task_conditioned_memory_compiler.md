# Task-Conditioned Memory Compiler 方法说明

最后更新：2026-05-21

## 1. 方法定位

当前方法不再是单一的 `memory selection` 启发式，而是一个轻量的：

> Task-Conditioned Memory Compiler

核心思想是：

> 长期记忆问题不是只靠“选更多相关 memory”解决。不同问题需要不同形式的证据、不同的时间处理方式、不同的 readout operator。因此系统应该先判断任务类型，再把 memory bank 编译成 reader 更容易使用的证据结构。

这和普通 RAG 的区别是：

- RAG top-k 主要做 retrieval；
- 我们做的是 retrieval + evidence schema + task routing + operator readout；
- 目标不是最大化上下文长度，而是在预算内构造最可读、最少干扰、最符合任务的证据。

## 2. 问题形式化

给定问题 `q`、memory bank `M = {m_i}` 和 token budget `B`，目标是选择并组织一个证据集合 `E`：

```text
maximize   U(q, E)
subject to cost(E) <= B
```

这里的 `U(q, E)` 不是单纯的 relevance，而是任务条件下的 answer utility：

```text
U(q, E) =
  evidence_relevance
  + task_coverage
  + temporal_consistency
  + readout_compatibility
  - stale_conflict
  - redundancy
  - reader_burden
```

MVP 里我们用规则和轻量 scoring 近似这个目标；长线版本可以升级为结构化 versioned memory graph 和更严格的 knapsack / submodular optimization。

## 3. 当前 Pipeline

```mermaid
flowchart TD
    A["Question q + Memory bank M"] --> B["Task Router"]
    B --> C["Evidence Selector"]
    C --> D["Evidence Schema Compiler"]
    D --> E["Task-Specific Readout Operator"]
    E --> F["Strict Answer Reader / Direct Operator Answer"]
    F --> G["Prediction"]
```

### 3.1 Task Router

Router 根据问题和 memory bank 判断应该走哪类 evidence schema：

| Route | 触发场景 | 主要解决的问题 |
| --- | --- | --- |
| `budgeted_evidence_coverage` | 默认长期记忆 QA | 避免 top-k 只选重复相关片段 |
| `versioned_update` | 出现旧版本 / 新版本 competing memories | stale memory / knowledge update |
| `temporal_event` | 时间顺序、事件先后、日期问题 | temporal reasoning |
| `relative_time_normalization` | LoCoMo 里 yesterday / last week 等相对时间 | 相对时间需要 session date anchoring |
| `multi_session_operator` | count / money / duration / argmax 等跨 session 聚合 | multi-session operation failure |

### 3.2 Evidence Selector

Selector 不只按 query similarity 排序，而是尽量让 selected evidence 满足：

- 覆盖问题中的关键约束；
- 减少重复 memory；
- 避免旧版本和新版本同时污染 reader；
- 在 token budget 下保留直接证据；
- 对需要操作的问题保留可计算字段。

当前核心形式：

```text
score(m | q, S, M) =
  relevance(q, m)
  + marginal_coverage(q, m | S)
  + temporal_or_version_bonus(q, m, M)
  - stale_penalty(q, m, M)
  - redundancy(m, S)
```

### 3.3 Evidence Schema Compiler

不同任务需要不同 schema。当前实现里已经有这些 schema / operator 的雏形：

| Schema | Readout | 当前状态 |
| --- | --- | --- |
| direct evidence slots | LLM reader | 已用于 `routed_bec` |
| versioned latest evidence | LLM reader / override | 已用于 LongMemEval mixed stress |
| temporal event evidence | LLM reader | 已用于 LongMemEval temporal |
| relative time normalized evidence | direct operator answer | 已用于 LoCoMo QA100；当前只处理 direct-date anchoring |
| temporal duration evidence | direct operator answer | 已用于 LoCoMo QA100 `how long` duration questions |
| multi-session numeric table | direct/operator-assisted answer | 已有多轮实验，仍需收敛 |

## 4. 当前最关键实验结论

### 4.0 最新状态：current_best

当前冻结版本已经从单一路由推进到 adaptive route：

```text
previous_current_best = compiler_v2 + conservative multi-session router v2
adaptive_task_router = compiler_v1 by default
                     + compiler_v2 for multi-session
                     + compiler_v1 for knowledge-update
```

在 LongMemEval mixed stress 的 4096 token budget 上：

| Method | Judge Accuracy |
| --- | ---: |
| relevance_topk | 0.1218 |
| routed_bec | 0.4744 |
| compiler_v1 | 0.5833 |
| compiler_v1_plus_versioned_update | 0.5962 |
| compiler_v2 | 0.6474 |
| current_best | 0.6603 |

按类型：

| Method | Knowledge Update | Multi Session |
| --- | ---: | ---: |
| routed_bec | 0.6538 | 0.2949 |
| compiler_v2 | 0.6795 | 0.6154 |
| current_best | 0.6795 | 0.6410 |

解释：

- `routed_bec -> compiler_v1` 的主要收益来自 task-conditioned evidence slots；
- `compiler_v1 -> compiler_v1_plus_versioned_update` 的收益来自 knowledge-update/versioned evidence；
- `compiler_v2 -> current_best` 在 mixed stress 上来自 conservative multi-session router；在 S500/full 上 router 没有触发覆盖；
- 4096 到 8192 基本平台化，说明当前瓶颈不是继续增加 token，而是 evidence schema / operator coverage。

在 LongMemEval-S500/full 上，adaptive route 目前是最强版本：

| Method | 1024 | 2048 | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: |
| compiler_v1 | 0.2960 | 0.4780 | 0.5680 | 0.5640 |
| compiler_v2/current_best | 0.2920 | 0.4300 | 0.5320 | 0.5660 |
| adaptive_task_router | 0.3460 | 0.5320 | 0.6300 | 0.6220 |

解释：

- `compiler_v1` 保住 knowledge-update；
- `compiler_v2` 明显提升 multi-session；
- adaptive route 同时保留两者强项，在 S500/full 上超过单一路由；
- 这把方法核心进一步收敛为 Task-Conditioned Adaptive Memory Compiler。
- mixed-stress sanity check 显示，粗 question-type route 还不够；同样是 knowledge-update，S500/full 更适合 compiler_v1，而 mixed-stress 更适合 versioned_update。因此长线 router 应该使用 `task type + evidence condition`，而不是只用 `question_type`。

当前 non-oracle router 初版：

```text
route_mode = heuristic
inputs     = question + memory bank text
no benchmark question_type / LoCoMo category labels
```

结果：

| Dataset | Setting | Accuracy |
| --- | --- | ---: |
| LongMemEval-S500 | compiler_v1@4096 | 0.5680 |
| LongMemEval-S500 | oracle adaptive@4096 | 0.6300 |
| LongMemEval-S500 | non-oracle adaptive@4096 | 0.6240 |
| mixed stress | current_best/oracle-like@4096 | 0.6603 |
| mixed stress | non-oracle adaptive@4096 | 0.6603 |
| LoCoMo QA500 | routed_bec@4096 | 0.4300 |
| LoCoMo QA500 | non-oracle temporal router@4096 | 0.4480 |

解释：

- non-oracle adaptive 已经接近 oracle adaptive，但 mixed-stress 仍有 gap；
- LoCoMo temporal slice 从 0.2967 提到 0.3846，接近 oracle temporal-duration 的 0.4066；
- LoCoMo multi-hop 仍为 0.4091，说明下一步需要 entity-event chain schema，而不是 temporal operator。

Schema chain v1 结果：

| Dataset / Slice | Baseline | Schema Chain | Oracle Source Schema |
| --- | ---: | ---: | ---: |
| LongMemEval-S500 multi-session | 0.6316 | 0.6316 | - |
| LoCoMo QA500 multi-hop | 0.4091 | 0.4091 | 0.4091 |

解释：

- 通用 evidence-chain formatting 没有进一步提升 accuracy；
- LoCoMo multi-hop 即使用 oracle evidence source 也不提升，说明当前瓶颈不是简单 source miss，而是 relation/hop readout；
- 下一阶段方法应从“把证据排成表”升级为显式 relation tuple / hop graph：`(subject, relation, object, time, evidence)`。

### 4.1 LongMemEval Mixed Stress

在 `longmemeval_s500_mixed_temporal_stress` 上，4096 token budget：

| Method | Judge Accuracy |
| --- | ---: |
| relevance_topk | 0.1218 |
| routed_bec | 0.4744 |
| compiler_slots | 0.5833 |
| compiler_v2 | 0.6474 |
| current_best | 0.6603 |

解释：

- 单纯 relevance top-k 在混合 stress 里非常脆弱；
- budgeted evidence coverage 能明显提升；
- 加入 task-conditioned slots 和 versioned update 后继续提升；
- 这支持“selection quality + evidence construction”比 brute-force top-k 更关键。

Pairwise case 数量：

```text
compiler_v2 correct, relevance_topk wrong: 85
relevance_topk correct, compiler_v2 wrong: 3
both correct: 16
both wrong: 52
```

当前错误归因：

| Question Type | n | Acc | Retrieval Miss | Reader/Construction Miss |
| --- | ---: | ---: | ---: | ---: |
| knowledge-update | 78 | 0.6795 | 17 | 8 |
| multi-session | 78 | 0.6410 | 1 | 27 |

解释：

- knowledge-update 仍有明显 selector miss，需要更强 latest-source discovery；
- multi-session 几乎不是 retrieval miss，而是 schema/readout miss；
- both-wrong 诊断里 `schema_miss` 是最大项，这支持下一阶段重点做 multi-hop / multi-session evidence schema。

### 4.1b LongMemEval-S500 Full Budget Curve

在 `longmemeval_s_500` 上补齐 current_best 的完整预算曲线后，结果如下：

| Method | 1024 | 2048 | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 0.1160 | 0.1520 | 0.1920 | 0.3060 |
| routed_bec | 0.2420 | 0.4320 | 0.5380 | 0.5340 |
| compiler_v1 | 0.2960 | 0.4780 | 0.5680 | 0.5640 |
| compiler_v2 | 0.2920 | 0.4300 | 0.5320 | 0.5660 |
| current_best | 0.2920 | 0.4300 | 0.5320 | 0.5660 |
| adaptive_task_router | 0.3460 | 0.5320 | 0.6300 | 0.6220 |

关键分类型结果：

| Method | Budget | Knowledge Update | Multi Session | Temporal |
| --- | ---: | ---: | ---: | ---: |
| compiler_v1 | 4096 | 0.7821 | 0.4436 | 0.3233 |
| compiler_v2/current_best | 4096 | 0.1410 | 0.6767 | 0.3233 |
| compiler_v1 | 8192 | 0.7821 | 0.4436 | 0.2932 |
| compiler_v2/current_best | 8192 | 0.4231 | 0.6617 | 0.3008 |

解释：

- S500/full 上 conservative router v2 没有触发覆盖，`router_changed_rows = 0`，所以 current_best 等于 compiler_v2；
- compiler_v2 显著提升 multi-session，但在 knowledge-update 上明显弱于 compiler_v1；
- mixed stress 与 S500/full 的最优策略不完全一致，说明下一步不能继续堆单一 heuristic，而要做 adaptive task router；
- 这反而强化了论文主张：长期记忆不是统一 top-k 问题，而是 task-conditioned evidence compilation 问题。
- adaptive task router 直接验证了这个判断：按任务类型切换 compiler 后，S500/full 的 4096 accuracy 从 0.5680 提到 0.6300。

### 4.2 LoCoMo QA100 / QA500

在 `locomo_qa_100_with_dates` 上：

| Method | Budget | Overall | Temporal Category |
| --- | ---: | ---: | ---: |
| routed_bec | 2048 | 0.3400 | 0.1892 |
| compiler_relative_time | 2048 | 0.4000 | 0.3243 |
| routed_bec | 4096 | 0.3900 | 0.1892 |
| compiler_relative_time | 4096 | 0.4500 | 0.3243 |
| compiler_relative_time_duration | 4096 | 0.4700 | 0.3784 |

解释：

- LoCoMo 的 temporal 问题经常依赖 session date；
- 如果 memory 文本里只有 “yesterday / last week”，普通 reader 不一定能稳定换算；
- relative-time operator 把相对时间 anchor 到 session date，因此是一个清晰的 task-conditioned readout gain。
- 新增 temporal duration operator 后，`how long` 类问题从 direct-date route 中分离出来，进一步把 LoCoMo temporal slice 从 0.3243 提到 0.3784。

Pairwise case 数量：

```text
compiler_relative_time correct, routed_bec wrong: 10
routed_bec correct, compiler_relative_time wrong: 4
both correct: 35
both wrong: 51
```

在 `locomo_qa_500_with_dates` 上，4096 token budget：

| Method | Overall | Single-hop | Temporal | Multi-hop | Open-domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed_bec | 0.4300 | 0.3333 | 0.2967 | 0.4091 | 0.7350 |
| compiler_relative_time_duration | 0.4520 | 0.3467 | 0.4066 | 0.4091 | 0.7350 |

解释：

- temporal slice 从 0.2967 提到 0.4066，relative-time / duration route 在更大 LoCoMo 切片上继续稳定；
- multi-hop 仍然没有提升，说明当前 LoCoMo 方法主要解决 temporal normalization，还没有解决 multi-hop evidence chaining；
- open-domain 类别不受 memory compiler 影响，overall 提升会被稀释。

LoCoMo QA500 both-wrong 瓶颈：

```text
reader_miss              97
selector_miss            78
operator_miss            46
schema_miss              33
operator_or_schema_miss   8
```

其中 temporal both-wrong 主要是 `operator_miss`，multi-hop both-wrong 主要是 `operator_or_schema_miss / selector_miss / schema_miss`。

### 4.3 LongMemEval Temporal Safety

在 LongMemEval temporal set 上，relative-time operator 使用高阈值后没有误触发：

```text
temporal_event:      0.3233
relative_time_t5:    0.3233
relative_time_used:  0
```

解释：

- LoCoMo 的 relative time operator 对 LoCoMo 有收益；
- 在 LongMemEval temporal 上没有误伤；
- 这支持 routed operator 的安全性。

## 5. 当前方法的长线价值

从上三会角度，当前最有价值的不是某个小规则，而是下面这个论文主张：

> Long-horizon memory tasks require compiling memories into task-compatible evidence, not merely retrieving more context.

也就是说，我们可以把贡献组织成三层：

1. **Problem framing**：长期记忆的瓶颈是 task-conditioned evidence construction，而不是 raw context length。
2. **Method**：提出一个 training-free Task-Conditioned Memory Compiler，把 memory selection、evidence schema 和 readout operator 放进统一 pipeline。
3. **Evidence**：LongMemEval stress + LoCoMo QA100 上显示，schema/operator 能在固定 token budget 下显著提升 judge accuracy，并减少 brute-force retrieval 的 reader burden。

## 6. 当前不足

当前还不是主会最终形态，主要短板是：

- Router 仍然是规则驱动；
- Versioned memory 还不是通用 `(entity, attribute, value, time, confidence)` graph；
- Multi-session operator 还没有稳定收敛；
- LoCoMo 已扩到 QA500，但还需要更系统的 temporal / multi-hop 分层验证；
- Stress benchmark 需要整理成清晰、可复现、不会被认为过拟合的 protocol；
- 还缺跨模型验证。

## 7. Schema Chain 诊断更新

针对 `schema_miss`，已经测试了三类 reader-side schema：

| Dataset / Slice | Schema | Selection | Accuracy |
| --- | --- | --- | ---: |
| LongMemEval-S500 multi-session | multi_session_chain_v2 | non-oracle fallback | 0.6316 |
| LoCoMo QA500 multi-hop | entity_event_chain | non-oracle fallback | 0.4091 |
| LoCoMo QA500 multi-hop | entity_event_chain | oracle_sources | 0.4091 |
| LoCoMo QA500 multi-hop | hop_graph | oracle_sources | 0.4091 |
| LoCoMo QA500 multi-hop | inference_chain | oracle_sources | 0.4091 |

结论：

- LongMemEval multi-session 的通用 chain schema 没有超过当前 non-oracle adaptive router，说明简单格式化不是主要增量来源；
- LoCoMo multi-hop 即使用 oracle evidence sources 也没有超过 0.4091，说明问题不是 source discovery alone；
- `hop_graph` 和 `inference_chain` 与 `entity_event_chain` 的正确/错误集合完全重合：`wins=0/0, both_correct=9, both_wrong=13`；
- LoCoMo multi-hop 的剩余错误集中在 `counterfactual_or_likely`、`trait_or_identity`、主观归纳类问题，这更像 inferential readout / answer-style alignment，而不是 budgeted memory selection 本身。

因此 current_best 不吸收 LoCoMo schema-chain prompt。短线继续围绕 LongMemEval / stress set 做 operator-specific evidence construction；LoCoMo 保留 temporal-duration/router 作为泛化验证。

## 8. 下一步

短线：

1. 把 current_best 的主表、预算曲线、pairwise case 和方法文档作为当前冻结产物。
2. 基于 LongMemEval-S500/full 的 current_best 曲线，做 compiler_v1 vs compiler_v2 的分类型退化分析。
3. 针对 both-wrong case 持续做 bottleneck 标注：selector miss、schema miss、operator miss、reader miss。
4. 优先处理 taxonomy 暴露出的最大瓶颈：
   - LongMemEval mixed：`schema_miss`，需要 multi-session chain/table schema；
   - LoCoMo temporal：`operator_miss`，需要 duration / event-relation operator；
   - Knowledge-update：`selector_miss`，需要更强 latest-source discovery。
5. LoCoMo 下一步重点不是 general QA overall，而是 temporal operator coverage 和 multi-hop evidence chain。
6. 实现 adaptive task router：knowledge-update 使用 v1/versioned-update 强路径，multi-session 使用 v2/schema 强路径。

### 8.1 Paper Freeze 版本

当前论文实验冻结两个方法名：

- **TCMC_nonoracle**：可部署版本，使用 heuristic task router 在冻结 compiler branches 之间路由；
- **current_best_oracle_like / TCMC_oracle_adaptive**：开发用 upper bound，不作为最终 deployable claim。

冻结结果目录：

```text
results/paper_freeze_20260521/
```

主表：

```text
results/paper_freeze_20260521/final_main_table.csv
results/paper_freeze_20260521/final_main_table.md
```

消融表：

```text
results/paper_freeze_20260521/final_ablation_table.csv
results/paper_freeze_20260521/final_ablation_table.md
```

Manifest：

```text
results/paper_freeze_20260521/method_freeze_manifest.json
```

关键数字：

| Dataset | Method | Overall |
| --- | --- | ---: |
| LongMemEval-S500 | routed_bec | 0.5380 |
| LongMemEval-S500 | TCMC_nonoracle | 0.6240 |
| LongMemEval-S500 | TCMC_oracle_adaptive | 0.6300 |
| LongMemEval-Mixed-Stress | routed_bec | 0.4744 |
| LongMemEval-Mixed-Stress | TCMC_nonoracle | 0.6603 |
| LongMemEval-Mixed-Stress | current_best_oracle_like | 0.6603 |
| LoCoMo-QA500 | routed_bec | 0.4300 |
| LoCoMo-QA500 | TCMC_nonoracle_temporal_router | 0.4480 |

Mixed-stress 消融显示主要增益来自三步：

1. relevance top-k -> budgeted evidence coverage：`+0.3526`
2. coverage -> task-conditioned compiler v1：`+0.1090`
3. compiler v1/versioned update -> compiler v2：`+0.0513`

这支持当前论文主张：长期记忆任务需要 task-conditioned evidence construction，而不只是更多上下文或普通 relevance retrieval。

长线：

1. 把 router 从规则升级为 schema classifier。
2. 把 versioned update 从文本规则升级为 Versioned Memory Graph。
3. 把 selection 目标写成 budgeted submodular / knapsack approximation。
4. 构造公开 stress benchmark protocol。
5. 做 DeepSeek + 本地 7B + 强推理模型的 cross-model validation。
