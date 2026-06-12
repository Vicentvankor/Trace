# Multi-Hop Decision Memo

Last updated: 2026-05-22, Asia/Shanghai

## Decision

Do not make LoCoMo multi-hop the next short-term optimization target.

For the current paper draft, freeze LoCoMo multi-hop as a limitation and focus the main contribution on:

```text
task-conditioned evidence compilation under budget
```

## Reason

The current evidence shows that TCMC improves temporal memory but does not improve LoCoMo multi-hop.

Observed LoCoMo multi-hop accuracy:

| Variant | Multi-hop Accuracy |
| --- | ---: |
| `routed_bec` | 0.4091 |
| `tcmc_temporal` | 0.4091 |
| `graph_gate_v1` | 0.4091 |
| `graph_gate_v2` | 0.4091 |

Even oracle-style schema experiments did not move multi-hop beyond 0.4091:

| Variant | Evidence Setting | Multi-hop Accuracy |
| --- | --- | ---: |
| `entity_event_chain` | oracle sources | 0.4091 |
| `hop_graph` | oracle sources | 0.4091 |
| `inference_chain` | oracle sources | 0.4091 |

This means the bottleneck is not just memory selection or source recall.

## Interpretation

LoCoMo multi-hop likely requires a different module:

```text
relation-aware inferential readout
```

The current TCMC modules can:

- select evidence under budget;
- suppress stale or task-mismatched evidence;
- compile temporal evidence;
- compile versioned update evidence;
- compile multi-session aggregation evidence.

They cannot yet reliably:

- compose latent relations across events;
- infer unstated traits or preferences;
- answer subjective or counterfactual questions;
- verify each reasoning hop before synthesis.

## Short-Term Plan

For the current main paper route:

1. Keep LoCoMo temporal as targeted external validation.
2. Report LoCoMo multi-hop as a boundary case.
3. Do not spend more API budget on prompt-only multi-hop variants.
4. Use the multi-hop failure result to motivate future relation-aware readout.
5. Spend short-term effort on paper writing, final tables, figures, and stress protocol cleanup.

## Long-Term Plan If We Attack Multi-Hop

If multi-hop becomes a future extension, it should be a new module rather than another selector tweak.

Proposed V4 module:

```text
Relation-Aware Inferential Readout
```

Components:

1. Typed relation graph:
   - person-event;
   - person-preference;
   - event-time;
   - event-cause;
   - event-emotion;
   - event-consequence;
   - person-trait.
2. Query decomposition:
   - identify required entities;
   - identify target relation;
   - identify required evidence hops;
   - identify answer type.
3. Hop verifier:
   - verify each intermediate claim;
   - reject unsupported hops;
   - expose missing-hop errors before final answer.
4. Answer synthesis:
   - compose verified hops;
   - align answer style with benchmark gold answer.

## Paper Positioning

Use this sentence in the limitation section:

```text
LoCoMo multi-hop remains unchanged across our TCMC variants, suggesting that
budgeted evidence compilation and relation-level conversational inference are
distinct bottlenecks.
```

Use this sentence in future work:

```text
Future work should integrate TCMC with relation-aware inferential readout, where
compiled evidence is converted into verified reasoning hops before answer
synthesis.
```

## Final Recommendation

For high-score main-conference submission, the best route is not to chase LoCoMo multi-hop immediately.

The stronger route is:

1. make the TCMC claim precise;
2. show strong LongMemEval and stress-suite evidence;
3. show targeted LoCoMo temporal generalization;
4. explicitly identify multi-hop as a separate unresolved readout bottleneck.

This is a cleaner and more defensible paper than a broad but weak claim that tries to solve every long-horizon memory ability at once.
