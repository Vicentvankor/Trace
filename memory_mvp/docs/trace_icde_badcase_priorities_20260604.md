# TRACE ICDE Badcase Priorities

This note summarizes the no-API diagnostic pass over the current final ICDE
TRACE artifacts.  It uses only judged frozen artifacts and dataset
`answer_session_ids`; it does not make new model calls.

Artifacts analyzed:

- S500 full500 TRACE RD-codebook:
  `results/trace_rd_physical_clean_full500_20260603/s500_full500_fresh_codebook_v12_ku_ms_temp/judged_trace_rd_physical_codebook_v12_ku_ms_temp.jsonl`
- M500 TRACE RD-codebook:
  `results/trace_rd_physical_clean_full500_20260603/m500_fresh_codebook_v12_ku_ms_temp/judged_trace_rd_physical_codebook_v12_ku_ms_temp.jsonl`
- O500 oracle-source TRACE RD-codebook:
  `results/trace_rd_physical_clean_full500_20260603/o500_temporal_v4_datefix/judged_temporal_event_operator_top4.jsonl`
- LoCoMo-QA500 v13.1:
  `results/trace_rd_physical_clean_full500_20260603/locomo_v13_1_set_distortion_event_safe/judged_locomo_v13_1_set_distortion_event_safe.jsonl`

Generated diagnostics live under:

`results/trace_rd_physical_clean_full500_20260603/icde_badcase_diagnostics/`

## Main Finding

TRACE's remaining errors are not one bottleneck.  They separate into:

1. **Access-path/source recall failures.** The evidence code cannot recover if
   the candidate set never includes the answer source.
2. **Representation/readout distortion.** The answer source is present, but the
   transmitted code or decoder chooses the wrong value, over-abstains, loses
   aggregation structure, or misgrounds time.

This supports the ICDE framing: TRACE should be presented as a query-time
evidence-view operator sitting above access paths, not as a replacement for all
indexing and storage layers.

## Error Mass by Dataset

| Dataset | Accuracy | Total errors | Source miss | Readout/code distortion with at least partial source |
| --- | ---: | ---: | ---: | ---: |
| S500 | 0.684 | 158 | 40 | 118 |
| M500 | 0.576 | 212 | 97 | 115 |
| O500 | 0.714 | 143 | 0 | 143 |
| LoCoMo-QA500 | 0.614 | 193 | 43 | 150 |

Interpretation:

- **S500:** most errors are still representation/readout errors after some
  support is present; source recall is a secondary but nontrivial bottleneck.
- **M500:** source miss becomes the largest single bottleneck because the memory
  pool is much larger; this is where an external access path or candidate-union
  layer matters most.
- **O500:** source selection is solved by construction, so all remaining errors
  are physical representation/readout failures.  This is the cleanest evidence
  that long context/source recall alone is insufficient.
- **LoCoMo:** the dominant problem is not source recall; it is semantic,
  role/polarity, list/set, and latent-relation readout over mostly present
  sources.

## Weakest Physical Codewords

### S500

- `temporal_anchor_code`: 61 examples, 0.262 accuracy, mean source recall 0.315.
- `constraint_code`: 28 examples, 0.464 accuracy, mean source recall 0.679.
- `set_aggregation_code`: 94 examples, 0.628 accuracy, mean source recall 0.870.

S500 optimization target:

1. improve temporal source discovery and pair completion;
2. reduce over-abstention in state/entity code;
3. add stronger typed aggregation readout for set/count/list questions.

### M500

- `temporal_anchor_code`: 62 examples, 0.194 accuracy, mean source recall 0.224.
- `constraint_code`: 28 examples, 0.214 accuracy, mean source recall 0.321.
- `set_aggregation_operator`: 21 examples, 0.286 accuracy, mean source recall 0.340.
- `set_aggregation_code`: 91 examples, 0.495 accuracy, mean source recall 0.692.

M500 optimization target:

1. add an access-path candidate union for large memory pools: lexical + dense +
   entity/date/numeric anchors before TRACE's rate-distortion selector;
2. make preference/constraint retrieval less dependent on local lexical overlap;
3. use source-diversity and temporal-anchor priors when the memory pool is large.

### O500

- `temporal_anchor_code`: 67 examples, 0.537 accuracy, mean source recall 0.998.
- `set_aggregation_code`: 94 examples, 0.553 accuracy, mean source recall 0.991.
- `state_or_entity_code`: 172 examples, 0.756 accuracy, mean source recall 1.000.

O500 optimization target:

1. source recall is no longer the bottleneck;
2. fix temporal/date readout failures such as wrong weekday time, wrong event
   order, and elapsed-time zeroing;
3. move aggregation/list/count cases from reader-only code to typed row
   operators whenever rows are fully grounded.

### LoCoMo

- `entity_property_code`: 39 examples, 0.487 accuracy, mean source recall 0.962.
- `raw_or_default_code`: 300 examples, 0.560 accuracy, mean source recall 0.819.
- `relation_path_code`: 20 examples, 0.600 accuracy, source recall 1.000.

LoCoMo optimization target:

1. reduce `raw_or_default_code` share by adding more physical codewords rather
   than letting the reader infer from raw graph context;
2. add role/polarity/entailment codewords for questions such as community
   membership, counterfactual counseling, and relationship status;
3. make set/list answers exact: preserve required list members, avoid adding
   topically related but unsupported values, and distinguish object titles from
   descriptions.

## Next Method Iteration

The next TRACE version should not be described as another prompt variant.  It
should be a stricter physical optimizer:

1. **Candidate-union access path.**
   Build a candidate pool from lexical, dense, entity, date, numeric, and
   source-diversity signals.  TRACE then optimizes the evidence code over this
   pool.  This directly targets M500 source miss while preserving the method
   boundary: access path first, evidence-view materialization second.

2. **Temporal event-date validator.**
   Add a deterministic validator before temporal readout:
   - require two distinct grounded events for elapsed/order queries;
   - reject zero-day/month outputs when both events have distinct dates;
   - preserve relative anchors such as "week before DATE" instead of collapsing
     them to a month;
   - choose the event-date table over low-rate entity code when a temporal
     modifier is present.

3. **Typed aggregation/list operator.**
   Use typed row operators when all comparable rows are grounded:
   - count/sum/duration/argmax for numeric rows;
   - exact set/list output for list questions;
   - duplicate suppression by entity/value/source id;
   - abstain only when required rows are missing, not when the set is merely
     scattered.

4. **Role-polarity relation codeword for LoCoMo.**
   Add relation slots for subject, object, relation type, polarity, evidence
   sentence, and inference status.  This targets LoCoMo errors where the model
   confuses allyship with membership, support with identity, or "single" with
   "single parent".

5. **Over-abstention guard.**
   When the selected source set has full answer-source coverage and the compiled
   slots contain a value-bearing phrase, penalize `INSUFFICIENT` unless the
   missing-evidence field explicitly names the missing variable.  This targets
   S500/O500/LoCoMo over-abstention failures with source-full evidence.

## Paper Implication

The diagnostics strengthen the ICDE story:

- TRACE is not just a reader prompt: the same source set can fail under the
  wrong physical representation.
- Source recall and evidence coding are separate layers.  M500 shows the
  access-path bottleneck; O500 shows the physical representation/readout
  bottleneck after source recall is removed.
- The next system should report both access-path recall and codeword-level
  distortion, which is a database-style evaluation rather than only an NLP QA
  accuracy table.
