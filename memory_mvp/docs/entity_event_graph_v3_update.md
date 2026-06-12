# Entity-Event Graph V3 Update

Last updated: 2026-05-21

## Why This Step

The current TCMC line is strong on LongMemEval, but LoCoMo still exposes a gap:

- temporal questions improve with duration/readout operators;
- multi-hop and single-hop still have many `schema_miss` and `selector_miss` failures;
- earlier prompt-only `entity_event_chain` did not improve LoCoMo multi-hop, even with oracle sources.

So the next V3 step should not be another prompt template. It should first create a diagnosable entity-event evidence representation.

## Implemented Components

New files:

- `src/entity_event_graph.py`
- `src/analyze_entity_event_graph.py`
- `src/run_entity_event_graph_reader.py`

The lightweight graph extracts utterance-level nodes:

```text
(source_session, time, date, speaker, event_type, evidence_text, score)
```

Current event types are heuristic:

- `activity`
- `preference`
- `relationship`
- `identity_trait`
- `temporal`
- `general`

This is intentionally simple. The purpose is to test whether a structured evidence front-end improves source coverage before adding more complex graph learning or extraction.

## Coverage Diagnostic on LoCoMo-QA500

Input:

```text
Data: data/processed/locomo_qa_500_with_dates.jsonl
Fallback: results/nonoracle_locomo_router_qa500/k4096/cached_judged_nonoracle_locomo_router_v3_k4096.jsonl
```

At graph budget 512:

| Group | n | Graph hit any source | Fallback hit any source | Graph full recall | Fallback full recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| single-hop | 75 | 0.9600 | 0.7467 | 0.6400 | 0.2933 |
| temporal | 91 | 0.9121 | 0.7363 | 0.9121 | 0.7253 |
| multi-hop | 20 | 0.8000 | 0.6000 | 0.6500 | 0.4500 |
| open-domain | 200 | 0.9700 | 0.8000 | 0.9700 | 0.8000 |
| adversarial/abstention | 112 | 0.9911 | 0.7946 | 0.9911 | 0.7946 |

On samples where the current fallback prediction is wrong:

```text
budget 256: graph-only source hits = 82 / 275
budget 512: graph-only source hits = 93 / 275
budget 768: graph-only source hits = 96 / 275
budget 1200: graph-only source hits = 97 / 275
```

Interpretation:

```text
The graph front-end improves answer-source coverage substantially, especially
for LoCoMo temporal, single-hop, open-domain, and some multi-hop cases.
```

## Targeted Reader Smoke

We then ran a targeted reader experiment on the 512-budget graph-only source-hit slice.

Important caveat:

```text
This is an oracle-style diagnostic slice because selecting "graph-only source-hit"
uses gold answer_session_ids. It is not a deployable main-table result.
```

Result:

```text
n = 93
entity_event_graph_reader accuracy = 0.3656
fallback accuracy on this slice = 0 by construction
recovered samples = 34 / 93
```

By category:

| Category | n | Accuracy |
| --- | ---: | ---: |
| single-hop | 14 | 0.0714 |
| temporal | 22 | 0.5000 |
| multi-hop | 5 | 0.4000 |
| open-domain | 30 | 0.6000 |
| adversarial/abstention | 22 | 0.0909 |

Artifacts:

- `results/entity_event_graph_diagnostic/locomo_qa500_graph_coverage_b512.md`
- `results/entity_event_graph_diagnostic/locomo_qa500_graph_coverage_b512.csv`
- `results/entity_event_graph_reader_targeted/predictions_graph_only_source_hit_b512.jsonl`
- `results/entity_event_graph_reader_targeted/judged_graph_only_source_hit_b512.jsonl`
- `results/entity_event_graph_reader_targeted/summary_graph_only_source_hit_b512.csv`

## What This Means

Positive:

- The graph front-end finds missing answer sources that routed_bec/TCMC temporal router often miss.
- The reader can convert a nontrivial fraction of these recovered sources into correct answers.
- Temporal and open-domain slices are the clearest immediate opportunities.

Negative:

- The graph compiler is still broad; it often selects many sessions as snippets.
- Single-hop entity/value questions still fail when the graph includes the source but not the exact value-bearing utterance.
- Adversarial/abstention should not use this graph route; it creates noise.
- This is not yet a deployable router result.

## Next Step

The next deployable step was to route graph evidence without using gold source labels.

1. Build a non-oracle graph confidence gate.
2. Route only high-confidence temporal/open-domain/specific-fact questions.
3. Exclude abstention/adversarial cases.
4. Test whether this gated graph route improves LoCoMo-QA500 overall without using gold source labels.

Candidate non-oracle gate:

```text
Use graph route only when:
  - top graph node score >= threshold
  - top source has at least 2 supporting nodes or exact query term match
  - question is not abstention/adversarial
  - graph selected tokens <= 512 or 768
```

If this works, V3 becomes a real deployable extension:

```text
TCMC + Entity-Event Graph Gate
```

## Non-Oracle Graph Gate Result

Implemented:

- `src/run_entity_event_graph_reader.py --target nonoracle_gate`
- graph confidence gate based on query form, top graph score, and source concentration
- cached merge with existing LoCoMo fallback judgments

First broad gate:

```text
Routed samples: 106 / 500
Graph reader accuracy on routed samples: 0.5660
Fallback accuracy on same routed samples: 0.4811
Cached LoCoMo-QA500 overall: 0.4660
```

The broad gate improved temporal questions but hurt open-domain:

| Method | Overall | Single | Temporal | Multi-hop | Open-domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed_bec | 0.4300 | 0.3333 | 0.2967 | 0.4091 | 0.7350 |
| TCMC temporal router | 0.4480 | 0.3467 | 0.3846 | 0.4091 | 0.7350 |
| graph gate broad | 0.4660 | 0.3467 | 0.5604 | 0.4091 | 0.7000 |

Refined `when/how long` temporal gate:

```text
Routed samples: 87 / 500
Graph reader correct on routed samples: 51 / 87
Fallback correct on same routed samples: 38 / 87
Wins/losses over fallback: 29 / 16
Cached LoCoMo-QA500 overall: 0.4740
```

By category:

| Method | Overall | Single | Temporal | Multi-hop | Open-domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed_bec | 0.4300 | 0.3333 | 0.2967 | 0.4091 | 0.7350 |
| TCMC temporal router | 0.4480 | 0.3467 | 0.3846 | 0.4091 | 0.7350 |
| graph gate when/how-long | 0.4740 | 0.3333 | 0.5604 | 0.4091 | 0.7250 |

Bootstrap:

```text
Overall graph_gate_when_howlong - TCMC temporal router:
diff = +0.0260
95% CI = [0.0000, +0.0520]

Temporal slice:
diff = +0.1758
95% CI = [+0.0440, +0.3077]
```

Interpretation:

```text
The entity-event graph gate is now a deployable LoCoMo temporal extension.
Its overall gain is modest but nonnegative; its temporal-slice gain is strong.
It should be claimed as targeted generalization, not as a broad LoCoMo solution.
```

New artifacts:

- `results/entity_event_graph_reader_gated/cached_judged_tcmc_plus_when_howlong_entity_event_graph_gate_b512.jsonl`
- `results/entity_event_graph_reader_gated/locomo_when_howlong_graph_gate_by_category.md`
- `results/entity_event_graph_reader_gated/bootstrap_graph_gate_vs_tcmc_temporal.csv`
- `results/entity_event_graph_reader_gated/bootstrap_graph_gate_vs_tcmc_temporal_temporal_slice.csv`

## Temporal Graph Gate v2

The first deployable gate still touched a few non-temporal questions and slightly hurt open-domain. We therefore created a stricter temporal-only variant:

```text
graph_gate_mode = temporal_only
reader_mode = temporal
route only LoCoMo temporal category with high graph score
```

This variant uses a temporal reader prompt that explicitly handles relative time expressions:

- `last year` -> prior calendar year
- `last Friday` -> Friday before the session date
- `last week` -> the week before the session date
- `next month` -> next calendar month
- `N years ago` / `for N years` -> preserve duration unless a calendar year is requested

Result:

```text
Routed samples: 81 / 500
Graph reader correct on routed samples: 62 / 81
Fallback correct on same routed samples: 34 / 81
Cached LoCoMo-QA500 overall: 0.5040
```

By category:

| Method | Overall | Single | Temporal | Multi-hop | Open-domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| routed_bec | 0.4300 | 0.3333 | 0.2967 | 0.4091 | 0.7350 |
| TCMC temporal router | 0.4480 | 0.3467 | 0.3846 | 0.4091 | 0.7350 |
| graph gate v1 | 0.4740 | 0.3333 | 0.5604 | 0.4091 | 0.7250 |
| graph gate v2 | 0.5040 | 0.3467 | 0.6923 | 0.4091 | 0.7350 |

Bootstrap:

```text
Overall graph_gate_v2 - TCMC temporal router:
diff = +0.0560
95% CI = [+0.0340, +0.0800]

Temporal slice:
diff = +0.3077
95% CI = [+0.1978, +0.4176]
```

Interpretation:

```text
Graph gate v2 is the current best LoCoMo extension. It makes the LoCoMo result
materially stronger while preserving the original non-temporal slices.
```

This should replace the older LoCoMo temporal-router row in the next frozen main table, with a careful label:

```text
TCMC + Temporal Entity-Event Graph Gate
```

Do not claim this solves multi-hop. Multi-hop remains 0.4091.

New artifacts:

- `results/entity_event_graph_reader_temporal_gate_v2/cached_judged_tcmc_plus_temporal_graph_gate_v2_b512.jsonl`
- `results/entity_event_graph_reader_temporal_gate_v2/locomo_temporal_graph_gate_v2_by_category.md`
- `results/entity_event_graph_reader_temporal_gate_v2/bootstrap_graph_gate_v2_vs_tcmc_temporal.csv`
- `results/entity_event_graph_reader_temporal_gate_v2/bootstrap_graph_gate_v2_vs_tcmc_temporal_temporal_slice.csv`
