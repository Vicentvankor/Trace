# Multi-Hop Bottleneck Conclusion

Last updated: 2026-05-22, Asia/Shanghai

## Summary

The current TCMC line improves LongMemEval and LoCoMo temporal memory, but it does not yet solve LoCoMo multi-hop reasoning.

The strongest LoCoMo deployable variant, `TCMC_temporal_entity_event_graph_gate_v2`, reaches:

| Slice | Accuracy |
| --- | ---: |
| Overall | 0.5040 |
| Temporal | 0.6923 |
| Multi-hop | 0.4091 |
| Open-domain | 0.7350 |

The key observation is that multi-hop remains unchanged at 0.4091 across all recent variants:

| Method | Multi-hop Accuracy |
| --- | ---: |
| `routed_bec` | 0.4091 |
| `tcmc_temporal` | 0.4091 |
| `graph_gate_v1` | 0.4091 |
| `graph_gate_v2` | 0.4091 |

This is a useful negative result: the current improvements are real, but they are concentrated in temporal and task-conditioned evidence construction, not in general conversational multi-hop inference.

## Why This Matters

For the long-term paper goal, this prevents overclaiming.

The current evidence supports the claim:

> Task-conditioned memory compilation improves long-horizon assistant memory under budget, especially when the task requires temporal normalization, versioned updates, or structured evidence presentation.

The current evidence does not support the stronger claim:

> The method solves multi-hop conversational reasoning.

This distinction is important for ICML / ICLR / NeurIPS positioning. A strong paper can include a clear limitation if the main claim is precise and the ablation evidence is clean.

## Diagnostic Evidence

Earlier LoCoMo both-wrong analysis on 500 samples found 276 samples where the current routed system and its comparison target were both wrong.

Overall bottleneck taxonomy on these both-wrong samples:

| Bottleneck | Count | Rate |
| --- | ---: | ---: |
| `reader_miss` | 97 | 0.3514 |
| `selector_miss` | 79 | 0.2862 |
| `operator_miss` | 58 | 0.2101 |
| `schema_miss` | 33 | 0.1196 |
| `operator_or_schema_miss` | 8 | 0.0290 |
| `unknown_evidence_miss` | 1 | 0.0036 |

For LoCoMo multi-hop specifically, the both-wrong errors were:

| Bottleneck | Count | Rate |
| --- | ---: | ---: |
| `operator_or_schema_miss` | 5 | 0.3846 |
| `selector_miss` | 4 | 0.3077 |
| `schema_miss` | 3 | 0.2308 |
| `unknown_evidence_miss` | 1 | 0.0769 |

This pattern differs from temporal errors. Temporal errors were dominated by `operator_miss`, which is why the temporal graph gate could make a large improvement. Multi-hop errors are more mixed and require relation composition, not just better date handling or better source selection.

## Oracle-Schema Check

The stronger evidence is that LoCoMo multi-hop did not improve even when we tried more structured schemas and oracle-style source access.

Observed multi-hop results:

| Variant | Routing / Evidence | Multi-hop Accuracy |
| --- | --- | ---: |
| `multi_session_chain_v2` on LongMemEval-S500 | non-oracle fallback | 0.6316 |
| `entity_event_chain` on LoCoMo-QA500 | non-oracle fallback | 0.4091 |
| `entity_event_chain` on LoCoMo-QA500 | oracle sources | 0.4091 |
| `hop_graph` on LoCoMo-QA500 | oracle sources | 0.4091 |
| `inference_chain` on LoCoMo-QA500 | oracle sources | 0.4091 |

Interpretation:

1. LoCoMo multi-hop is not primarily blocked by source retrieval alone.
2. Adding more structured evidence text is not sufficient.
3. The missing component is likely an inferential readout module that can compose relations, resolve subjective implications, and align answer style with the benchmark judge.

## Method Implication

Current TCMC should be framed as:

```text
task router -> budgeted evidence selection -> task-conditioned evidence compiler -> reader
```

The current compiler is strong for:

- versioned / updated facts;
- temporal and duration questions;
- preference and profile composition;
- structured single-answer extraction under budget.

The current compiler is weak for:

- multi-hop relational reasoning;
- subjective or counterfactual questions;
- questions that require inferring a latent trait from several dialogue events;
- answer styles where the gold answer is not directly stated as a span.

## Paper Positioning

For the main paper, the correct positioning is:

- Main claim: TCMC improves memory selection and evidence construction under budget.
- Strongest evidence: LongMemEval-S500, mixed stress, cross-model validation, LoCoMo temporal slice.
- Limitation: LoCoMo multi-hop remains unsolved.
- Future method direction: add a relation-aware inferential readout module.

Do not report LoCoMo multi-hop as a success case. Report it as a stress test that exposes the boundary between memory compilation and reasoning.

## Next Method Direction

If we decide to attack multi-hop later, the next version should not be another top-k selector or prompt formatting tweak. It should add an explicit multi-hop reasoning layer:

1. Build a typed relation graph:
   - `person -> event`
   - `person -> preference`
   - `event -> time`
   - `event -> consequence`
   - `event -> emotion / stance`
   - `person -> goal / trait`
2. Decompose the question into required hops:
   - entity hop;
   - event hop;
   - temporal hop;
   - attribute / trait hop;
   - answer synthesis hop.
3. Verify each hop before final answer generation.
4. Add a small evaluator for hop-level evidence completeness, separate from final answer accuracy.

This would be a V4 extension. It is not required before freezing the current TCMC v3 story.
