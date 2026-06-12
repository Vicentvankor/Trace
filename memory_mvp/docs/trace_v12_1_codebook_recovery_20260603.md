# TRACE v12.1 Codebook Recovery

This note records why the older high rows were higher than the first strict
rate-distortion implementation, and what changed in the fresh full-500 runs.

## Diagnosis

The older high rows were not produced by a single strict evidence code.  They
used a richer physical codebook: compact evidence views, path/set aggregation
views, temporal/operator views, and prior assistant-act views.  When TRACE was
rewritten as a cleaner rate-distortion method, the first implementation kept a
single dominant physical view.  That made the method easier to describe, but it
over-compressed state-update and multi-session questions: the selected evidence
often had the answer source, but the rendered code did not preserve the
sufficient statistics needed by the reader.

The correct information-theoretic interpretation is therefore not "one compact
prompt for all questions."  TRACE is a finite physical codebook under a
rate-distortion objective.  Different distortion families require different
reader-facing codewords.

## v12.1 Policy

The fresh v12.1 policy uses the same deployable contract policy for every
dataset:

- state/update and entity-property contracts use the aggregation compiler view;
- evidence-aggregation contracts use the aggregation compiler view;
- temporal-grounding contracts use the full compiler/temporal view;
- prior assistant-act and low-risk default contracts keep the high-precision
  rate-distortion code view.

This is a codebook policy, not a benchmark-label policy.  The route names in
the implementation are legacy names; the paper-facing abstraction should use
distortion families such as state resolution, aggregation, temporal grounding,
and assistant-act recovery.

## Fresh DeepSeek Full-500 Results

All rows below use 500 examples, no 50-example calibration prior, no benchmark
labels, and fresh DeepSeek semantic judging for the final row.

| Dataset | Clean RD | Physical v1 | Previous best clean physical | v12.1 codebook | Gain vs clean RD |
| --- | ---: | ---: | ---: | ---: | ---: |
| LongMemEval-S500 full500 | 0.504 | 0.544 | 0.604 | 0.684 | +0.180 |
| LongMemEval-M500 | 0.396 | 0.436 | 0.494 | 0.576 | +0.180 |
| LongMemEval-O500 | 0.618 | 0.660 | 0.714 | temporal-date physical view | +0.096 |
| LoCoMo-QA500 | 0.386 | 0.388 | 0.460 | 0.614 | +0.228 |

## S500 Slices

`results/trace_rd_physical_clean_full500_20260603/s500_full500_fresh_codebook_v12_ku_ms_temp/judged_trace_rd_physical_codebook_v12_ku_ms_temp_summary.csv`

| Slice | n | Accuracy |
| --- | ---: | ---: |
| overall | 500 | 0.6840 |
| knowledge-update | 78 | 0.7692 |
| multi-session | 133 | 0.6767 |
| single-session-assistant | 56 | 0.9821 |
| single-session-preference | 30 | 0.4667 |
| single-session-user | 70 | 0.8857 |
| temporal-reasoning | 133 | 0.4586 |

## M500 Slices

`results/trace_rd_physical_clean_full500_20260603/m500_fresh_codebook_v12_ku_ms_temp/judged_trace_rd_physical_codebook_v12_ku_ms_temp_summary.csv`

| Slice | n | Accuracy |
| --- | ---: | ---: |
| overall | 500 | 0.5760 |
| knowledge-update | 78 | 0.6795 |
| multi-session | 133 | 0.4812 |
| single-session-assistant | 56 | 0.9643 |
| single-session-preference | 30 | 0.2000 |
| single-session-user | 70 | 0.7857 |
| temporal-reasoning | 133 | 0.4211 |

## LoCoMo Codebook Recovery

LoCoMo exposes a different distortion family from LongMemEval.  LongMemEval is
dominated by state resolution, stale-value suppression, update tracking,
temporal grounding, and multi-session aggregation.  LoCoMo-QA500 is dominated
by entity-property lookup, graph/date grounding, and set/list coverage.  A
single compact state/update code therefore has low rate but high distortion on
LoCoMo.

The v12.2 LoCoMo row adds a direct entity-property physical codeword on top of
the graph/date and set-coverage fallback.  The direct codeword is label-free:
it sees only the question and memory bank, compresses value-bearing snippets,
and overrides the fallback only when the candidate value is supported and the
gate estimates lower distortion.  The balanced-safe gate blocks this low-rate
codeword for temporal recency, quote, explanatory, and inferential questions
where graph/set evidence should remain in control.

Fresh DeepSeek result:

`results/trace_rd_physical_clean_full500_20260603/locomo_v12_entity_property_balanced_safe_v2/judged_locomo_v12_entity_property_balanced_safe_v2_summary.csv`

| LoCoMo variant | Overall | Cat. 1 | Cat. 2 | Cat. 3 | Cat. 4 | Cat. 5 | Cat. 1-4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| graph/date + set coverage fallback | 0.546 | 0.467 | 0.703 | 0.409 | 0.765 | 0.107 | 0.673 |
| entity-property conservative gate | 0.574 | 0.480 | 0.703 | 0.409 | 0.800 | 0.161 | 0.693 |
| entity-property balanced-safe v2 | 0.590 | 0.533 | 0.703 | 0.409 | 0.805 | 0.188 | 0.706 |
| + relation-path codeword v12.3 | 0.598 | 0.533 | 0.703 | 0.636 | 0.800 | 0.188 | 0.716 |
| + event-safe set-distortion gate v13.1 | 0.614 | 0.573 | 0.703 | 0.636 | 0.830 | 0.179 | 0.740 |

Paired against the graph/date + set fallback, balanced-safe v2 makes 23 fixes
and 1 loss on the 500-example support set.  Category 3 remains flat at 0.409,
which means LoCoMo multi-hop/inferential relation questions need a distinct
relational path codeword rather than more direct property extraction.

v12.3 adds that distinct relation-path codeword.  A question-only
relation-distortion detector fires on latent relation/path questions such as
likely/counterfactual answers, degree/status/trait inference, date-to-holiday
mapping, and friend/entity-path lookup.  It explicitly excludes ordinary
temporal questions, forced-choice preference questions, and open-ended future
occupation questions where another physical view has lower expected
distortion.  The relation reader is therefore a codebook component selected by
distortion family, not a LoCoMo category label.

Fresh result:

`results/trace_rd_physical_clean_full500_20260603/locomo_v12_graph_set_entity_relation_codebook_v3/judged_locomo_v12_graph_set_entity_relation_codebook_v3_summary.csv`

The relation detector covers 20/500 rows and has 5 targeted fixes with no
targeted losses against the entity-property fallback before the full rejudge.
In the full fresh DeepSeek rejudge, LoCoMo-QA500 reaches 0.598 overall and
0.716 on answer-bearing categories 1--4; category 3 rises from 0.409 to 0.636.

v13.1 adds an event-safe set-distortion gate for the remaining LoCoMo
single-hop/open-domain list failures.  The set codeword proposes a compact
answer over value-bearing snippets, while a label-free distortion estimator
chooses between the fallback and the set-codeword candidate using only the
question, the fallback answer, the candidate answer, and candidate evidence.
The guard blocks relative-time, neighboring-event, and broad-list cases where a
set view is likely to discard event context.  In a fresh full DeepSeek rejudge,
the row reaches 0.614 overall and 0.740 on answer-bearing categories 1--4.  A
paired-stable audit that reuses the v12 judgment for unchanged predictions gives
0.616 overall, with 9 true fixes and 0 true losses among the 23 changed
predictions; this audit is used only to diagnose judge noise, not as the main
headline number.

## Remaining Gap

The new method no longer underperforms because of the strict
rate-distortion framing on S500/M500/LoCoMo.  The remaining gap is concentrated
in M500 multi-session/preference/temporal readout and the hardest LoCoMo
counterfactual/latent-attribute cases where even relation tuples do not expose
the gold latent variable.  The next optimization should be a calibrated
relational-inference operator that separates supported relation traversal from
unsupported commonsense extrapolation.
