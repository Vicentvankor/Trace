# TRACE Deployed Algorithm Specification

This document is the audit specification for the ICDE TRACE deployed row. It
separates the method-level interface from the current deterministic
instantiation and records the constants needed to reproduce the system.

## Scope

TRACE is evaluated as a query-time evidence-view physical operator:

```
memory store -> candidate access path -> contract policy -> RD evidence selector
             -> contract compiler / rendering -> reader or typed operator
```

The deployed S500/M500/O500/LoCoMo rows do not read benchmark question-type
labels, held-out answers, answer-source ids, or judge outputs at inference time.
Benchmark labels are used for reporting slices and oracle diagnostics only.

## Code Entry Points

| Component | Code |
|---|---|
| Contract policy wrapper | `memory_mvp/src/run_baselines.py::contract_route_v9` |
| Contract policy implementation | `memory_mvp/src/compose_adaptive_task_router.py::classify_contract_policy_v9` |
| Candidate access path | `memory_mvp/retrieval/selectors.py::_trace_rd_candidate_pool` |
| RD score components | `memory_mvp/retrieval/selectors.py::_trace_rd_component_score` |
| RD evidence selector | `memory_mvp/retrieval/selectors.py::select_trace_rate_distortion_code_token_budget` |
| Rendering | `prompt.template::format_composed_memories` |
| Temporal typed readout | `memory_mvp/src/run_temporal_comparator.py` |
| Assistant-span readout | `memory_mvp/src/run_assistant_span_operator.py` |
| Typed aggregation policy | `memory_mvp/src/apply_multi_session_typed_aggregation_policy.py` |
| View policy diagnostic | `memory_mvp/src/compose_trace_rate_distortion_view_policy.py` |

## Contract Policy

`classify_contract_policy_v9` maps a query to a memory-operation primitive, not
to a benchmark label. It uses only the normalized question text and follows this
guard order:

1. `single-session-preference`: constraint extraction. Triggers on recommendation,
   advice, decision, complement, and "what should I" patterns.
2. `assistant-recall`: prior assistant-act recovery. Triggers on previous
   conversation, "you mentioned/recommended/provided/told me", reminder, and
   follow-up patterns.
3. `multi-session`: evidence aggregation before temporal grounding. Triggers on
   total, combined, average, difference, percentage, "how much did I spend",
   "how many did/have I ..." and comparable-list patterns, except elapsed-time
   temporal questions.
4. `temporal-reasoning`: temporal grounding. Triggers on elapsed-time,
   first/last/earlier/later, before/after, order, and relative-time patterns.
5. `knowledge-update`: state resolution. Triggers on current, currently, most
   recent, new/newest, changed, switched, moved, or completed/finished state
   patterns.
6. `multi-session`: fallback aggregation. Triggers on across, both, totals,
   seasonal/month windows, maxima/minima over past windows, and aggregate
   questions not classified as state resolution.
7. `knowledge-update`: entity-property lookup. Triggers on personal/user
   property questions involving I/my/me, "did I", "have I", "am I", and
   personal slot lookups.
8. `default`: generic evidence contract.

Exact regular expressions are in
`compose_adaptive_task_router.py::classify_contract_policy_v9`.

## Candidate Access Path

The no-index deployed access path scans the memory bank and constructs a
deduplicated candidate pool:

- generic ranked path: top 48 by cheap query/contract score;
- recency path: top 10 most recent records;
- temporal route: add top 16 date/event-anchor records;
- assistant route: add top 16 assistant-role records;
- final cap before RD scoring: at most 64 records, then sorted and reduced to
  top 40 by contract gain, lexical relevance, and time inside the RD selector.

The system benchmark can pass an explicit `candidate_pool` to the RD selector to
separate access-path time from selection time. The deployed default computes the
pool internally.

## Contract Facets and Slot Predicates

The deployed selector uses deterministic facets as slot-coverage predicates:

| Contract | Facets / slot predicates |
|---|---|
| `assistant-recall` | overlap between assistant-query tokens and assistant spans; answer-value patterns inside assistant turns |
| `single-session-preference` | preference-expanded query tokens and explicit preference cues |
| `multi-session` | comparable source features, useful aggregation rows, source id coverage |
| `temporal-reasoning` | parsed temporal event slots, event-token overlap, date anchors, event verbs |
| `knowledge-update` / `default` | personal-fact query tokens, value-bearing mentions, explicit stale alternatives |

Canonical values and rendered fields are produced by the corresponding
composition modes in `prompt.template`:

- `personal_fact_evidence_table`
- `preference_profile_composition`
- `multi_session_evidence_chain`
- `temporal_fact_snippet_table`
- `assistant_recall_evidence_table`
- `chronological`

## Rate-Distortion Score

For candidate memory `m` and selected set `S`, rate is the estimated rendered
evidence cost:

```
rate(m | S) = compact_render_cost(m, q, route)
```

The deployed expected distortion-reduction proxy is:

```
EDR(m | S) =
  1.15 * normalized_contract_gain
+ 0.75 * query_information_gain
+ 1.05 * slot_coverage_gain
+        source_diversity_gain
+        recency_gain
+        temporal_operator_gain
+        aggregation_operator_gain
- 0.45 * redundancy_risk
- 0.85 * conflict_staleness_risk
```

Utility is:

```
utility(m | S) = EDR(m | S) / rate(m | S)^0.35
```

Selection uses two phases:

1. support-floor phase: choose positive-EDR records until the route-specific
   support floor is reached;
2. greedy phase: choose records by utility while utility is at least `0.015`
   and rendered rate remains within budget.

## Route-Specific Constants

| Route | Support floor | Max selected |
|---|---:|---:|
| `knowledge-update` | 3 | 8 |
| `single-session-preference` | 2 | 6 |
| `assistant-recall` | 2 | 10 |
| `multi-session` | 5 | 14 |
| `temporal-reasoning` | 3 | 12 |
| `default` | 2 | 8 |

Additional route-dependent gains:

- recency gain is `0.15 * recency` for `knowledge-update` and
  `single-session-preference`, otherwise `0.03 * recency`;
- temporal operator gain is active only for `temporal-reasoning`:
  `0.35 * date_anchor + 0.20 * event_verb + 0.10 * min(1, facet_count/3)`;
- aggregation operator gain is active only for `multi-session`:
  `0.10 * min(1, new_facet_count/4)`.

## Suppression and Missing Evidence

Suppression is implemented through explicit stale/conflict and redundancy risk:

- `conflict_staleness_risk`: versioned stale penalties for `knowledge-update`
  and `default`, plus explicit old-version record penalty `0.7` unless the query
  is historical;
- `redundancy_risk`: maximum Jaccard overlap with already selected evidence;
- missing evidence is exposed by low/empty covered slot sets in the rendered
  contract view and by fallback to reader/abstention when typed operators cannot
  ground required slots.

## Typed Operators and Specialized Codewords

Typed operators are separable decoder/readout modules, not benchmark-label
oracles.

| Operator / codeword | Trigger condition | Output flag |
|---|---|---|
| Temporal comparator | temporal relation is supported and required slot dates are grounded; rejects same-fact duration, indistinguishable pair/order | `comparator_used` |
| Assistant-span readout | route is assistant recall, candidate memory exists, branch score >= 3.0, branch override is accepted | `assistant_span_operator_used` |
| Typed aggregation policy | candidate aggregation readout improves supported typed aggregation over base row | `typed_aggregation_policy_used` |
| Relation-path codeword | LoCoMo relation/path code has selected relation evidence and policy chooses it | `relation_codeword_used` |
| Set-distortion gate | LoCoMo set-distortion estimator changes fallback prediction under guard profile | `set_distortion_estimator_used` |

The codeword classifier used for reporting is
`memory_mvp/src/build_icde_system_metrics.py::codeword`.

## View Policy Diagnostic

The view-policy diagnostic scores candidate physical views by:

```
score(view) = compatibility_gain(route, profile)
            - risk_weight * abstention_risk
            - rate_weight * log(1 + rendered_rate)
```

Defaults:

- `rate_weight = 0.035`
- `risk_weight = 0.9`

Compatibility table is in
`memory_mvp/src/compose_trace_rate_distortion_view_policy.py::COMPATIBILITY`.

The final paper reports the RD-codebook row as the deployed evidence-code
instantiation and uses view-policy diagnostics to explain separable physical
view boundaries.
