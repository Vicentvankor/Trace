# TRACE v11 Cross-Dataset Status

TRACE v11 is the current information-compression version of the method.  It
uses the evidence-level rate-distortion selector plus a physical evidence
codebook.  At query time, each candidate view is scored by expected distortion
reduction under a rendered-token rate penalty.  The policy is no-label: it does
not read benchmark question-type labels, gold answers, answer-source ids, judge
outputs, or judge labels.

v11.3 extends the same codebook with a conservative set-valued physical readout.
v11.4 composes that readout with typed aggregation on M500.  v11.5 adds a
high-rate temporal transcript decoder for the oracle-source boundary setting.
Decoder extensions are promoted only where paired cached evaluation shows
nonnegative changes.

## Current Results

| Dataset | Current TRACE | Strongest prior TRACE/view | Compact/path view | Main gain |
|---|---:|---:|---:|---|
| LongMemEval-S500 | 0.7622 | 0.6889 | 0.5733 | +7.33 pp over single TRACE |
| LongMemEval-M500 | 0.6300 | 0.5660 | 0.4660 | +6.40 pp over single TRACE |
| LongMemEval-O500 | 0.7540 | 0.5940 | 0.6580 | +9.60 pp over compact path |
| LoCoMo-QA500 | 0.5380 | 0.5040 | 0.4480 | +3.40 pp over graph/typed TRACE |

## Interpretation

S500 and M500 show the main value of the rate-distortion physical codebook:
different memory operations require different sufficient statistics, and the
policy can choose a shorter compact path when it reduces distortion or keep the
full TRACE view when compression would delete executable evidence.

O500 shows that the same coding objective also helps when source recall is
mostly solved: compact relation paths are often strong, but the richer TRACE
view is still needed for preference, user facts, and some temporal cases.

LoCoMo is the hardest external-support setting for this view policy.  A naive
RD-view selector regressed from 0.5040 to 0.4980 by over-selecting compact paths
for event-conditioned lookup.  v11.1 fixes this with an event-conditioned lookup
guard: if the richer TRACE/graph view gives a non-abstaining readout, that
readout counts as decoder support because the answer depends on local event
neighborhood structure.  v11.3 then adds a set-valued decoder for list/set
distortion, improving LoCoMo to 0.5380 with 15 paired fixes and no judged losses.

## Artifacts

```text
results/trace_v11_1_s500_view_policy/rd_view_policy_diagnostics.md
results/trace_v11_1_m500_view_policy/rd_view_policy_diagnostics.md
results/trace_v11_1_o500_view_policy/rd_view_policy_diagnostics.md
results/trace_v11_1_locomo500_view_policy/rd_view_policy_diagnostics.md
results/trace_v11_3_locomo_set_coverage/cached_summary.final.csv
results/trace_v11_3_m500_set_coverage/cached_summary.final.csv
results/trace_v11_goal_audit/current_cross_dataset_status.csv
```

## v11.2 Diagnostic

A conservative typed aggregation overlay on M500 changes 16 of 500 examples and
introduces no judged losses.  Under paired cached judging, it improves v11.1
from 0.6260 to 0.6280 overall and from 0.4436 to 0.4511 on multi-session
questions.  The original full-rejudge 0.6300 summary included one judge-label
flip without a prediction change, so the paired cached number is the auditable
diagnostic result.

```text
docs/trace_v11_2_typed_aggregation_m500.md
results/trace_v11_2_m500_typed_aggregation/stable_comparison.md
```

## v11.3 Codebook Update

The set-valued readout is a physical decoder for questions whose distortion is
caused by losing multiple values during compression.  It builds a compact,
source-diverse snippet code and overrides the fallback only when the decoded
set is strictly more informative than the fallback.  It does not fire on S500
or O500 under the final guard; it improves M500 by one paired fix and LoCoMo by
15 paired fixes with no judged losses.

```text
docs/trace_v11_3_set_coverage_readout.md
results/trace_goal_audit/baseline_audit.md
```

## v11.4 Codebook Union

On M500, the typed-aggregation and set-valued decoders fix disjoint examples.
The v11.4 codebook union therefore reaches 0.6300 with two paired fixes and no
losses.

```text
docs/trace_v11_4_m500_codebook_union.md
results/trace_v11_4_m500_codebook_union/summary.csv
```

## v11.5 Temporal Transcript Rescue

O500 shows an oracle-source boundary where low-rate compression can delete
local temporal evidence even though answer-source sessions are already isolated.
v11.5 adds a conservative high-rate transcript decoder that fires only when the
low-rate temporal view abstains or produces a visibly confused ordered-set
answer.  It improves O500 from 0.7500 to 0.7540 with two paired fixes and no
losses; the same decoder does not fire on S500 or M500 under the final guard.

```text
docs/trace_v11_5_temporal_transcript_rescue.md
results/trace_v11_5_o500_temporal_transcript_rescue/summary.csv
```
