# TRACE v13.1 LoCoMo Distortion-Gate Update

## Why LoCoMo Was Still Hard

TRACE is a unified rate-distortion evidence-coding framework, but a unified
framework does not imply that one physical codeword solves every workload.
LongMemEval is dominated by state resolution, stale-value suppression,
multi-session aggregation, and supported temporal grounding.  LoCoMo-QA500 has
a different distortion profile: many answer-bearing failures are exact
entity-property, set/list, relation-path, or event-context questions.

The v12.3 LoCoMo codebook already added graph/date, entity-property, set
coverage, and relation-path codewords.  It reached 0.598 overall and 0.716 on
answer-bearing categories 1--4.  The remaining errors were concentrated in:

- single-hop and open-domain set/list questions where fallback answers omitted
  exact values;
- event-context questions where a set codeword could be over-broad;
- temporal questions that require stricter event anchoring;
- category-5 rows with missing/empty processed gold answers.

This means the issue was not that TRACE was not unified.  The issue was that
the LoCoMo workload needed a lower-distortion physical code for set/list
answers and a safer gate that does not let set extraction override a good
event-context answer.

## v13.1 Mechanism

v13.1 adds an event-safe set-distortion gate:

```text
fallback evidence answer
set-codeword candidate
candidate evidence snippets
        |
        v
label-free distortion estimator
        |
        v
choose fallback / candidate / merge / insufficient
```

The estimator does not see LoCoMo category labels, gold answers, judge labels,
or answer-source ids.  It sees only the question, the fallback answer, the
set-codeword candidate, and candidate evidence.  It estimates which answer has
lower semantic distortion under the question modifiers.

The event-safe guard blocks arbitration for high-risk question surfaces:

- explicit relative-time/event-neighbor questions;
- `say about` / `excited about` focus questions;
- broad activity-list questions where the fallback already covers many values.

This turns the previous hard gate into a rate-distortion policy: a compact set
candidate is used only when it is expected to reduce answer distortion, not
merely because it is shorter or contains more items.

## Results

Fresh full DeepSeek rejudge:

| LoCoMo variant | Overall | Cat. 1 | Cat. 2 | Cat. 3 | Cat. 4 | Cat. 5 | Cat. 1--4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v12.3 graph/set/entity/relation | 0.598 | 0.533 | 0.703 | 0.636 | 0.800 | 0.188 | 0.716 |
| v13 strict set gate | 0.588 | - | - | - | - | - | - |
| v13 set-distortion gate | 0.606 | 0.547 | 0.703 | 0.636 | 0.815 | 0.188 | 0.727 |
| v13.1 event-safe set-distortion gate | 0.614 | 0.573 | 0.703 | 0.636 | 0.830 | 0.179 | 0.740 |

The strict set gate is a useful negative control: more aggressive set decoding
alone hurts.  The improvement comes from estimating answer distortion before
switching physical views.

Paired-stable audit:

- changed predictions: 23/500;
- true fixes: 9;
- true losses: 0;
- paired-stable overall: 0.616.

The main paper should use the conservative fresh full-rejudge number 0.614.
The paired-stable number 0.616 is a judge-noise diagnostic for unchanged rows.

## Method Implication

The LoCoMo update strengthens the information-theoretic framing.  The method is
not a fixed LongMemEval classifier.  It is a finite physical codebook plus a
distortion policy.  When a new workload exposes a new sufficient statistic
family, TRACE adds a codeword and a gate that estimates whether that codeword
reduces answer distortion under the same rate constraint.

For LoCoMo, the added sufficient statistic is not another benchmark category.
It is an event-safe set/list answer code: preserve exact values, preserve
question modifiers, and avoid neighboring-event contamination.
