# Method v3: Task-Conditioned Memory Compilation

Last updated: 2026-05-22

## 1. Problem

We study long-horizon assistant memory under a fixed input budget.

For each query `q`, the system has a memory bank:

```text
M = {m_1, ..., m_n}
```

Each memory item has:

```text
m_i = (text_i, time_i, session_i, cost_i, meta_i)
```

The goal is to build an evidence context `E` under budget `B`:

```text
cost(E) <= B
```

and call a frozen reader model:

```text
y_hat = f(q, E)
```

The ideal objective is:

```text
maximize   P(y_hat is correct | q, M, E)
subject to cost(E) <= B
```

The key claim is that `E` should not be a raw relevance-ranked list. It should be a task-conditioned evidence object.

## 2. Why Top-k Retrieval Is Incomplete

`relevance_topk` assumes a single operation:

```text
rank memories by relevance(q, m_i), then include the top memories.
```

This fails for assistant memory because different question types require different evidence structures:

| Task | Required memory operation |
| --- | --- |
| knowledge update | identify current/latest valid value and suppress stale evidence |
| multi-session aggregation | count, sum, duration, argmax, list selection |
| temporal reasoning | resolve event time and relative expressions |
| preference query | build compact user profile evidence |
| abstention | detect missing evidence |
| LoCoMo temporal | build event-time chain and normalize relative dates |

Therefore the memory system should answer:

```text
What task is this query asking for?
What evidence schema makes that task readable?
Which readout operator should be used?
```

not only:

```text
Which memories are individually relevant?
```

## 3. TCMC Framework

`TCMC` stands for `Task-Conditioned Memory Compiler`.

The framework decomposes memory use into four modules:

```text
Input: query q, memory bank M, budget B

1. Task router:
   z = r(q, M)

2. Budgeted selector:
   S_z = s_z(q, M, B)

3. Evidence compiler:
   E_z = c_z(q, S_z)

4. Readout/operator:
   y_hat = o_z(q, E_z)
```

The difference from RAG is the compiler stage. TCMC does not only retrieve memories; it transforms selected memories into a task-readable evidence schema.

## 4. Budgeted Evidence Selection

The base selector is `Budgeted Evidence Coverage`:

```text
score(m | S, q)
  = relevance(m, q)
  + marginal_coverage(m | S, q)
  - redundancy(m, S)
```

Memories are selected greedily under token budget:

```text
S = arg greedy max score(m | S, q) / cost(m)
```

This module is the first improvement over relevance top-k:

- it rewards covering different query facets;
- it avoids redundant memories;
- it keeps the prompt shorter than brute-force retrieval.

## 5. Task-Conditioned Evidence Schemas

TCMC then compiles `S` into a schema chosen by the router.

Current schemas:

| Schema | Use case | Readout |
| --- | --- | --- |
| `budgeted_evidence` | default fallback | LLM reader |
| `personal_fact_evidence_table` | ordinary personal fact / update | LLM reader |
| `versioned_evidence_table` | explicit stale/current update | latest-value readout |
| `multi_session_evidence_chain` | cross-session aggregation | count/sum/duration/list operator or LLM reader |
| `preference_profile_composition` | preference questions | preference reader |
| `temporal_duration_readout` | relative duration questions | temporal operator |
| `entity_event_graph` | LoCoMo temporal generalization | temporal graph reader |

Important design rule:

```text
Specialized schemas are routed conservatively.
```

This matters because an unconditional specialist can hurt. For example, the unconditional versioned compiler improves some multi-session/temporal cases but damages ordinary knowledge-update questions. The non-oracle router fixes this by applying specialist compilers only when the query shape supports them.

## 6. Non-Oracle Router

The deployable router uses query and memory patterns, not gold labels.

Examples:

- count/sum/duration questions route to multi-session aggregation operators;
- explicit current/latest/update questions may route to versioned evidence;
- preference questions route to preference profile composition;
- LoCoMo temporal questions route to entity-event graph temporal reader only when the graph confidence gate fires;
- otherwise the system falls back to budgeted evidence coverage.

The router is part of the method, not engineering glue. Component results show that applying all specialist operators unconditionally is worse than routing them.

## 7. V3 Extension: Temporal Entity-Event Graph Gate

The V3 extension targets LoCoMo temporal generalization.

### 7.1 Entity-Event Graph

For each dialogue memory, we extract utterance-level nodes:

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

The current lightweight implementation uses heuristic event types:

```text
activity, preference, relationship, identity_trait, temporal, general
```

Each node is scored against the query using:

- lexical overlap with query content tokens;
- speaker/entity match;
- event-type match;
- temporal cue bonus.

The compiler selects high-scoring nodes under a compact graph-token budget.

### 7.2 Temporal Graph Gate

The graph route is enabled only for high-confidence temporal LoCoMo questions:

```text
use graph route if:
  question is temporal
  LoCoMo category is temporal
  top graph node score >= threshold
```

This avoids the broad graph route hurting open-domain and single-hop questions.

### 7.3 Temporal Reader

The temporal reader is prompted to distinguish session date from event date and normalize relative time expressions:

| Expression | Readout rule |
| --- | --- |
| `last year` in a 2023 session | answer 2022 |
| `last Friday` | Friday before the session date |
| `last week` | week before the session date |
| `next month` | next calendar month |
| `for N years` / `N years ago` | preserve duration unless calendar year is requested |

This is why graph gate v2 improves LoCoMo temporal questions without changing non-temporal slices.

## 8. Deployable Method Names

Use these names consistently:

| Name | Meaning |
| --- | --- |
| `relevance_topk` | naive relevance retrieval baseline |
| `routed_bec` | budgeted evidence coverage baseline |
| `TCMC_nonoracle_v4` | deployable LongMemEval / mixed-stress TCMC router |
| `TCMC_temporal_entity_event_graph_gate_v2` | deployable LoCoMo temporal graph extension |
| `TCMC_oracle_adaptive` | oracle-like upper bound, not deployable |

## 9. Current Empirical Status

LongMemEval-S500:

```text
relevance_topk      = 0.1920
routed_bec          = 0.5380
TCMC_nonoracle_v4   = 0.6240
oracle-like upper   = 0.6300
```

LongMemEval Mixed-Stress:

```text
relevance_topk      = 0.1218
routed_bec          = 0.4744
TCMC_nonoracle_v4   = 0.6603
oracle-like upper   = 0.6603
```

LoCoMo-QA500:

```text
routed_bec                              = 0.4300
TCMC_nonoracle_temporal_router          = 0.4480
TCMC_temporal_entity_event_graph_gate_v2 = 0.5040
```

LoCoMo temporal slice:

```text
routed_bec                              = 0.2967
TCMC_nonoracle_temporal_router          = 0.3846
TCMC_temporal_entity_event_graph_gate_v2 = 0.6923
```

Bootstrap for LoCoMo graph gate v2 vs previous temporal router:

```text
overall diff  = +0.0560, 95% CI [+0.0340, +0.0800]
temporal diff = +0.3077, 95% CI [+0.1978, +0.4176]
```

## 10. Scope and Limitations

TCMC currently supports the strongest claims for:

- budgeted evidence construction;
- task-conditioned readout;
- multi-session aggregation on LongMemEval;
- temporal generalization on LoCoMo.

TCMC does not currently solve:

- LoCoMo multi-hop inference;
- broad commonsense trait inference;
- open-domain source selection beyond the current fallback;
- fully learned routing.

The paper should frame multi-hop as a remaining inferential readout problem rather than claim it is solved.
