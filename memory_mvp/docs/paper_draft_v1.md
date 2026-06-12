# When Long Context Is Not Memory:
# Task-Conditioned Memory Compilation for Long-Horizon LLM Assistants

Draft version: 2026-05-22

Current next revision plan:

```text
docs/main_paper_v2_plan.md
```

## Abstract

Long-context language models can process increasingly large inputs, yet long-horizon assistant tasks still fail when relevant memories are stale, conflicting, redundant, or scattered across sessions. We study assistant memory under a fixed token budget and argue that the key bottleneck is not raw context length alone, but whether the system constructs task-appropriate evidence for the reader. We propose **Task-Conditioned Memory Compilation (TCMC)**, a training-free inference-time framework that routes each query to a memory task type, selects evidence under a budget, compiles selected memories into task-specific evidence schemas, and invokes specialized readout operators when appropriate. On LongMemEval-S500, TCMC improves semantic judge accuracy from 0.5380 with budgeted evidence coverage and 0.1920 with relevance top-k to 0.6240. On a LongMemEval-derived mixed stress suite, TCMC improves from 0.4744 to 0.6603 over budgeted evidence coverage. On LoCoMo-QA500, a temporal entity-event graph extension improves temporal accuracy from 0.2967 to 0.6923, while multi-hop accuracy remains unchanged, revealing a boundary between memory compilation and inferential readout. These results suggest that long-horizon memory systems should optimize task-conditioned evidence construction, not merely retrieval depth or context size.

## 1. Introduction

Long-context language models have made it possible to place thousands or even millions of tokens in a prompt. This has encouraged a simple view of assistant memory: keep more history, retrieve the most relevant pieces, and let the model read them. However, long-horizon assistant memory is not merely a question of context capacity. A useful assistant must answer questions over evolving personal facts, updates, preferences, events, and missing evidence accumulated across many interactions. In these settings, the relevant information may already be present, yet the reader can still fail because the evidence is stale, redundant, scattered, or presented in a form mismatched to the query.

This mismatch appears because memory questions imply different operations. A knowledge-update query asks for the current valid value, so old versions must be suppressed rather than merely retrieved. A multi-session query may require counting, summing, or selecting across several sessions. A temporal query may require anchoring relative expressions such as "last week" to a session date. An abstention query requires recognizing that topically related memories are still insufficient. Treating all of these cases as the same relevance top-k problem loses the structure of the memory task.

Full-context prompting does not remove this problem. Adding more memories can increase the chance that answer evidence appears somewhere in the prompt, but it also increases reader burden: the model must resolve conflicts, ignore distractors, deduplicate repeated facts, and infer which evidence form matters. Under a realistic token budget, the memory system must therefore decide not only which memories to include, but also how those memories should be transformed into evidence.

We propose **Task-Conditioned Memory Compilation (TCMC)**. TCMC is a training-free, inference-time framework that routes each query to a memory task type, selects evidence under a budget, compiles selected memories into a task-specific evidence schema, and invokes an appropriate reader or operator. Instead of passing a raw relevance-ranked list into the prompt, TCMC constructs evidence objects such as versioned fact tables, multi-session evidence chains, preference profiles, or temporal event graphs. Specialist schemas are routed conservatively because they are beneficial only when the query and memory bank support the corresponding operation.

Empirically, TCMC shows that evidence construction is a first-order bottleneck. On LongMemEval-S500, TCMC reaches 0.6240 semantic judge accuracy at a 4096-token budget, compared with 0.5380 for budgeted evidence coverage and 0.1920 for relevance top-k. On a LongMemEval-derived mixed stress suite, TCMC reaches 0.6603, compared with 0.4744 for budgeted evidence coverage and 0.1218 for relevance top-k. On LoCoMo-QA500, a temporal entity-event graph extension improves temporal accuracy from 0.2967 to 0.6923, while multi-hop accuracy remains unchanged. This boundary is important: the method improves memory compilation, but relation-level conversational inference remains a distinct readout challenge.

Our contributions are:

1. We formulate long-horizon assistant memory as **task-conditioned evidence compilation under token budget**, rather than generic top-k retrieval.
2. We introduce TCMC, a training-free inference-time framework with a task router, budgeted selector, evidence compiler, and task-specific readout operators.
3. We construct a LongMemEval-derived mixed stress suite that amplifies conflict updates, multi-session aggregation, distractors, and budget pressure.
4. We provide controlled ablations showing that evidence coverage, task-conditioned compilation, and conservative routing each contribute to final accuracy.
5. We analyze LoCoMo as an external generalization setting, showing strong temporal gains and a clear unresolved multi-hop boundary.

## 2. Problem Setup

For each query `q`, the system has a memory bank:

```text
M = {m_1, ..., m_n}
```

Each memory item contains text, time, session/source information, and a token cost:

```text
m_i = (text_i, time_i, session_i, source_i, cost_i, meta_i)
```

Given a token budget `B`, the system must construct an evidence context `E` such that:

```text
cost(E) <= B
```

and a frozen reader model produces:

```text
y_hat = f(q, E)
```

The ideal objective is:

```text
maximize   P(y_hat is correct | q, M, E)
subject to cost(E) <= B
```

Relevance retrieval approximates this objective by selecting memories with high similarity to `q`. TCMC instead treats `E` as a task-conditioned evidence object. The evidence object may be a chronological table, a versioned fact table, a cross-session aggregation chain, a preference profile, or an event-time graph, depending on the query.

## 3. Method

TCMC decomposes memory use into four modules:

```text
Input: query q, memory bank M, token budget B

1. Task router:
   z = r(q, M)

2. Budgeted selector:
   S_z = s_z(q, M, B)

3. Evidence compiler:
   E_z = c_z(q, S_z)

4. Readout/operator:
   y_hat = o_z(q, E_z)
```

### 3.1 Budgeted Evidence Coverage

The base selector scores each candidate memory by relevance, marginal query coverage, and redundancy:

```text
score(m | S, q)
  = relevance(m, q)
  + marginal_coverage(m | S, q)
  - redundancy(m, S)
```

Memories are selected greedily under the token budget:

```text
S = greedy argmax score(m | S, q) / cost(m)
```

This improves over relevance top-k by rewarding coverage of distinct query facets and penalizing redundant evidence.

### 3.2 Task-Conditioned Evidence Schemas

TCMC compiles selected memories into task-specific schemas:

| Schema | Use case | Readout |
| --- | --- | --- |
| budgeted evidence | default fallback | LLM reader |
| personal fact table | ordinary personal facts | LLM reader |
| versioned evidence table | stale/current updates | latest-value readout |
| multi-session evidence chain | aggregation across sessions | count/sum/duration/list operators |
| preference profile | user preferences | preference reader |
| temporal duration readout | relative time and duration | temporal operator |
| entity-event graph | LoCoMo temporal generalization | temporal graph reader |

The key design rule is conservative routing: specialist schemas should be applied only when the query and memory bank provide evidence that the specialist operation is needed. This prevents regressions from applying a strong but mismatched compiler globally.

### 3.3 Non-Oracle Router

The deployable router uses query patterns and memory conditions, not gold labels. Count, sum, duration, and list-select questions route to multi-session operators. Explicit stale/current update patterns route to versioned evidence. Preference questions route to profile composition. LoCoMo temporal questions route to an entity-event graph only when a temporal confidence gate fires. All other questions fall back to budgeted evidence coverage or personal fact evidence.

### 3.4 Temporal Entity-Event Graph

For LoCoMo temporal generalization, TCMC builds lightweight event nodes from dialogue memories:

```text
v_j = (
  source_session,
  time,
  date,
  speaker,
  event_type,
  evidence_text,
  score
)
```

The graph route is enabled only for high-confidence temporal questions. The temporal reader distinguishes session date from event date and normalizes relative expressions such as "last week", "yesterday", "last year", and duration phrases.

## 4. Related Work

### Long-Context Utilization

Long-context LLMs can accept increasingly large input windows, but larger windows do not guarantee reliable use of evidence. Prior work on long-context utilization, including `Lost in the Middle`, shows that models can underuse information even when the answer evidence is present in the prompt. TCMC is complementary to this line of work: instead of modifying the reader to use arbitrary long contexts more uniformly, it reduces reader burden by compiling selected memories into task-conditioned evidence structures.

### Long-Horizon Memory Benchmarks

General long-context benchmarks such as LongBench evaluate broad long-context understanding, while LongMemEval and LoCoMo more directly target persistent assistant memory. LongMemEval evaluates long-term interactive memory across knowledge updates, multi-session reasoning, temporal reasoning, and abstention. LoCoMo evaluates very long-term conversational memory with QA, event summarization, and multimodal dialogue generation. We use LongMemEval as the main controlled assistant-memory benchmark and LoCoMo as an external conversational-memory generalization setting.

### Retrieval, Compression, and External Memory

Long-context inference methods such as RetrievalAttention, ReAttention, and Activation Beacon reduce the computational cost of long contexts through retrieval, sparse attention, or compression. Model-side memory systems such as MemoryLLM and episodic-memory architectures explore persistent or updatable internal memory. TCMC operates at a different layer: it is a non-parametric, inference-time memory compiler that decides which external memories should become evidence and how that evidence should be structured for a frozen reader.

### Retrieval-Augmented Generation

Standard RAG retrieves documents or memories by relevance to the query. This is a useful baseline, but assistant memory often requires operations that relevance alone does not capture. A memory may be relevant but stale, redundant, or insufficient; another may be lexically weak but necessary for aggregation or temporal anchoring. TCMC therefore reframes memory use as task-conditioned evidence compilation under budget.

## 5. Experimental Setup

### 4.1 Datasets

**LongMemEval-S500.** We use a 500-sample subset of LongMemEval-S to evaluate long-horizon assistant memory across knowledge updates, multi-session reasoning, temporal reasoning, abstention, preference, and user-state queries.

**LongMemEval Mixed-Stress.** We construct a 156-sample mixed stress suite from LongMemEval-S500. The suite amplifies conflict updates, multi-session aggregation, distractor/redundancy pressure, and token-budget pressure while preserving the original answer semantics.

**LoCoMo-QA500.** We use a 500-sample LoCoMo QA subset as an external conversational-memory generalization benchmark. We report single-hop, temporal, multi-hop, and open-domain slices separately.

### 4.2 Baselines and Variants

We compare:

- `relevance_topk`: naive relevance retrieval under the same token budget;
- `routed_bec`: budgeted evidence coverage with routed composition;
- `compiler_v1` and `compiler_v2`: ablation variants of task-conditioned compilation;
- `TCMC_nonoracle_v4`: deployable LongMemEval and mixed-stress TCMC router;
- `TCMC_oracle_adaptive` / `oracle_like`: development upper bounds;
- `TCMC_temporal_entity_event_graph_gate_v2`: deployable LoCoMo temporal graph extension.

### 4.3 Metrics

We report semantic judge accuracy, per-type accuracy, rendered memory tokens, estimated input tokens, pairwise wins/losses, and paired bootstrap confidence intervals where available. The current judge is `deepseek-v4-flash`.

## 6. Results

### 5.1 Main Results

On LongMemEval-S500, `TCMC_nonoracle_v4` reaches 0.6240 at the 4096-token budget, compared with 0.5380 for `routed_bec` and 0.1920 for `relevance_topk`. It is close to the oracle-like upper bound of 0.6300.

On LongMemEval-Mixed-Stress, the gain is larger: `TCMC_nonoracle_v4` reaches 0.6603, compared with 0.4744 for `routed_bec` and 0.1218 for `relevance_topk`. The non-oracle router matches the oracle-like policy on this suite.

| Dataset | relevance_topk | routed_bec | TCMC_nonoracle_v4 | Oracle-like |
| --- | ---: | ---: | ---: | ---: |
| LongMemEval-S500 | 0.1920 | 0.5380 | 0.6240 | 0.6300 |
| LongMemEval-Mixed-Stress | 0.1218 | 0.4744 | 0.6603 | 0.6603 |

### 5.2 Accuracy Under Token Budgets

TCMC improves over both relevance top-k and budgeted evidence coverage from 1024 to 8192 tokens.

| Dataset | Budget | relevance_topk | routed_bec | TCMC_nonoracle_v4 |
| --- | ---: | ---: | ---: | ---: |
| LongMemEval-S500 | 1024 | 0.1160 | 0.2420 | 0.3380 |
| LongMemEval-S500 | 2048 | 0.1520 | 0.4320 | 0.5240 |
| LongMemEval-S500 | 4096 | 0.1920 | 0.5380 | 0.6240 |
| LongMemEval-S500 | 8192 | 0.3060 | 0.5340 | 0.6140 |
| LongMemEval-Mixed-Stress | 1024 | 0.0897 | 0.2308 | 0.4103 |
| LongMemEval-Mixed-Stress | 2048 | 0.0962 | 0.4038 | 0.5321 |
| LongMemEval-Mixed-Stress | 4096 | 0.1218 | 0.4744 | 0.6603 |
| LongMemEval-Mixed-Stress | 8192 | 0.2564 | 0.4872 | 0.6603 |

These curves show that simply increasing retrieval depth does not close the gap, especially under stress conditions.

### 5.3 Component Ablation

The ablation shows that each stage matters. On S500, TCMC improves over unconditional `compiler_v2` by +0.0920 with 95% CI [+0.0640, +0.1220], showing that routing is not a cosmetic layer. On mixed stress, task-conditioned compiler v1 improves over routed BEC by +0.1090 with 95% CI [+0.0641, +0.1603], and slot/table operators improve over versioned update by +0.0513 with 95% CI [+0.0192, +0.0897].

| Dataset | Component | Accuracy |
| --- | --- | ---: |
| LongMemEval-S500 | relevance selection | 0.1920 |
| LongMemEval-S500 | budgeted evidence coverage | 0.5380 |
| LongMemEval-S500 | task-conditioned compiler | 0.5680 |
| LongMemEval-S500 | unconditional compiler_v2 | 0.5320 |
| LongMemEval-S500 | non-oracle router v4 | 0.6240 |
| LongMemEval-Mixed-Stress | relevance selection | 0.1218 |
| LongMemEval-Mixed-Stress | budgeted evidence coverage | 0.4744 |
| LongMemEval-Mixed-Stress | task-conditioned compiler_v1 | 0.5833 |
| LongMemEval-Mixed-Stress | plus versioned update | 0.5962 |
| LongMemEval-Mixed-Stress | plus slot operators | 0.6474 |
| LongMemEval-Mixed-Stress | non-oracle router v4 | 0.6603 |

The key mechanism is that specialist compilers are useful but not universally safe. Applying them unconditionally can hurt ordinary knowledge-update queries; conservative routing recovers these errors while preserving specialist gains.

### 5.4 LoCoMo Generalization

On LoCoMo-QA500, TCMC's temporal graph extension improves overall accuracy from 0.4300 to 0.5040, driven by temporal reasoning:

| Method | Overall | Single-hop | Temporal | Multi-hop | Open-domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed_bec | 0.4300 | 0.3333 | 0.2967 | 0.4091 | 0.7350 |
| TCMC temporal router | 0.4480 | 0.3467 | 0.3846 | 0.4091 | 0.7350 |
| entity-event graph gate v1 | 0.4740 | 0.3333 | 0.5604 | 0.4091 | 0.7250 |
| temporal graph gate v2 | 0.5040 | 0.3467 | 0.6923 | 0.4091 | 0.7350 |

This supports targeted generalization to temporal assistant memory. It does not support a claim that TCMC solves LoCoMo multi-hop reasoning.

### 5.5 Evaluation Reliability

Because our main metric uses an API-based semantic judge, we validate judge reliability with a human-verified audit on a stratified 100-example subset. The subset covers TCMC-only correct, baseline-only correct, both-correct, and both-wrong cases across LongMemEval-S500 and mixed stress. The API judge agrees with the audit labels on 99/100 TCMC predictions and 99/100 baseline predictions.

This audit is not intended as a replacement for full human evaluation. Its purpose is to check whether judge noise plausibly explains the observed method gains. The high agreement suggests that judge noise is unlikely to be the main source of the reported improvements.

## 7. Analysis

### 6.1 Why Routing Matters

The S500 ablation shows that stronger compilers are not automatically better. `compiler_v2` improves some multi-session and temporal cases but hurts ordinary knowledge-update queries. `TCMC_nonoracle_v4` recovers by routing only the relevant subset to specialist schemas. This supports the paper's central claim: memory systems need task-conditioned evidence construction, not a single universal retrieval or compilation strategy.

### 6.2 Stress Suite Interpretation

The mixed stress suite amplifies cases where relevance retrieval is brittle: stale updates, aggregation across sessions, distractor evidence, and budget pressure. The large gap between TCMC and relevance top-k under this suite suggests that long-horizon memory failures are often caused by task-mismatched evidence rather than lack of context length alone.

### 6.3 Multi-Hop Boundary

LoCoMo multi-hop remains unchanged at 0.4091 across routed BEC, temporal router, graph gate v1, and graph gate v2. Oracle-style schema experiments also did not improve multi-hop beyond 0.4091. This suggests that budgeted memory compilation and relation-level conversational inference are distinct bottlenecks. Multi-hop likely requires relation-aware inferential readout rather than another selector or prompt-formatting tweak.

## 8. Limitations

First, TCMC currently uses heuristic routers rather than learned routing models. Second, the mixed stress suite is diagnostic and derived from LongMemEval; it should not be presented as a replacement benchmark. Third, evaluation currently relies on API-based semantic judging and should be complemented by judge consistency checks or human validation. Fourth, cross-model validation is promising but still limited. Finally, LoCoMo multi-hop remains unsolved, indicating that evidence compilation alone does not solve all long-horizon reasoning.

## 9. Conclusion

This work argues that long-horizon assistant memory should be treated as task-conditioned evidence compilation under budget. TCMC demonstrates that selecting and compiling evidence according to the query's memory operation substantially improves over relevance retrieval and budgeted coverage baselines. The results also reveal a useful boundary: temporal and update-style memory benefit strongly from task-conditioned compilation, while conversational multi-hop reasoning likely requires a separate inferential readout layer. Long-context systems should therefore optimize not only how much memory they retrieve, but how memory is transformed into usable evidence.
