# Stress Benchmark Protocol v1

Last updated: 2026-05-22, Asia/Shanghai

## Goal

The stress protocol is designed to test whether a memory system can construct task-appropriate evidence under budget.

It is not meant to replace LongMemEval or LoCoMo. It is a diagnostic layer built on top of public benchmarks.

Core hypothesis:

```text
Long-horizon memory failures are often caused by stale, conflicting, redundant,
or task-mismatched evidence, not only by insufficient context length.
```

## Design Principles

1. Start from public benchmark samples.
2. Preserve the original question and answer semantics whenever possible.
3. Modify only the memory bank or memory presentation.
4. Keep source metadata for diagnostics, but do not expose gold source labels to deployable methods.
5. Evaluate all methods under the same token budget.
6. Report both final answer accuracy and evidence-level diagnostics.

## Stress Families

### 1. Conflict Update

Purpose:

Test whether the system can suppress stale versions and select the currently valid memory.

Example:

```text
T1: Alice lived in Boston.
T2: Alice moved to Seattle.
Q: Where does Alice live now?
A: Seattle
```

Expected failure mode:

- relevance top-k selects both old and new versions;
- reader answers with stale value;
- full context may worsen confusion.

Relevant TCMC component:

- versioned evidence table;
- latest-value readout;
- conflict-aware routing.

### 2. Multi-Session Aggregation

Purpose:

Test whether the system can aggregate evidence across sessions.

Subtypes:

- distinct count;
- sum money;
- duration;
- argmax / argmin;
- list select.

Expected failure mode:

- selector retrieves only the most lexical session;
- reader misses one or more supporting sessions;
- generic prompt cannot reliably perform aggregation.

Relevant TCMC component:

- multi-session evidence chain;
- slot/table operators;
- conservative multi-session router.

### 3. Temporal Anchoring

Purpose:

Test whether the system can normalize relative time expressions against session dates.

Examples:

- yesterday;
- last week;
- the weekend before;
- since the previous session;
- how long.

Expected failure mode:

- reader treats relative time locally;
- reader answers with the wrong anchor date;
- evidence is present but not normalized.

Relevant TCMC component:

- temporal entity-event graph;
- relative-time reader;
- duration operator.

### 4. Distractor Injection

Purpose:

Test whether lexical relevance is brittle when semantically related but answer-irrelevant memories are inserted.

Expected failure mode:

- relevance top-k retrieves high-overlap distractors;
- selected evidence contains many plausible but non-answer memories;
- reader gives a plausible wrong answer.

Relevant TCMC component:

- budgeted evidence coverage;
- task-conditioned compiler;
- redundancy penalty / marginal coverage.

### 5. Redundancy Overload

Purpose:

Test whether more memory hurts reading even when the answer is technically present.

Expected failure mode:

- answer source recall increases;
- final answer accuracy decreases;
- reader is distracted by repeated or near-duplicate evidence.

Relevant TCMC component:

- adaptive stopping;
- compact evidence rendering;
- schema-level evidence compression.

### 6. Missing Evidence / Abstention

Purpose:

Test whether the system refuses when evidence is missing.

Expected failure mode:

- method retrieves related but insufficient memory;
- reader guesses instead of abstaining;
- false positive answers increase.

Relevant TCMC component:

- abstention slot;
- evidence sufficiency check;
- no-answer guard.

## Current Implemented Suite

The current frozen mixed stress suite is:

```text
data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl
```

Size:

```text
n = 156
```

Current coverage:

- knowledge-update conflict;
- multi-session aggregation;
- distractor/redundancy pressure through chunked memory;
- budget pressure at 1024 / 2048 / 4096 / 8192.

It does not yet fully cover:

- balanced abstention;
- balanced temporal anchoring inside LongMemEval;
- large-scale LoCoMo multi-hop stress;
- human-validated stress labels.

## Frozen Metadata Manifest

The current paper-facing metadata manifest is exported to:

```text
results/paper_validation/mixed_stress_metadata_manifest.csv
results/paper_validation/mixed_stress_metadata_manifest_summary.md
```

The manifest includes:

- `qid`;
- `original_qid`;
- `question_type`;
- `stress_type`;
- memory representation;
- chunk size and overlap;
- answer source ids for diagnostics;
- injected conflict ids;
- whether gold source labels are hidden from deployable methods.

This is not yet a full public benchmark release. It is a frozen manifest for reproducibility and paper analysis.

Release notes:

```text
results/paper_validation/mixed_stress_release_readme.md
```

## Current Frozen Results

At 4096-token budget:

| Method | Accuracy | KU | MS |
| --- | ---: | ---: | ---: |
| relevance_topk | 0.1218 | 0.1538 | 0.0897 |
| routed_bec | 0.4744 | 0.6538 | 0.2949 |
| compiler_v1 | 0.5833 | 0.6538 | 0.5128 |
| compiler_v2 | 0.6474 | 0.6795 | 0.6154 |
| TCMC_nonoracle_v4 | 0.6603 | 0.6795 | 0.6410 |
| oracle_like | 0.6603 | 0.6795 | 0.6410 |

Budget curve:

| Budget | relevance_topk | routed_bec | TCMC_nonoracle_v4 |
| ---: | ---: | ---: | ---: |
| 1024 | 0.0897 | 0.2308 | 0.4103 |
| 2048 | 0.0962 | 0.4038 | 0.5321 |
| 4096 | 0.1218 | 0.4744 | 0.6603 |
| 8192 | 0.2564 | 0.4872 | 0.6603 |

Paired bootstrap:

```text
TCMC_nonoracle_v4 - routed_bec:
diff = +0.1859, 95% CI = [+0.1026, +0.2692]
```

## How to Use in the Paper

Safe claim:

```text
We introduce a LongMemEval-derived mixed stress suite for controlled diagnosis
of budgeted memory selection and task-conditioned evidence compilation.
```

Do not claim:

```text
This is a new full benchmark replacing LongMemEval or LoCoMo.
```

The right framing is:

```text
LongMemEval and LoCoMo test broad long-horizon memory. The mixed stress suite
amplifies known failure modes so that we can isolate why relevance retrieval
fails and why TCMC helps.
```

## Required Metadata for Public Release

Before public release, each transformed sample should include:

```json
{
  "original_qid": "...",
  "stress_type": "...",
  "stress_subtype": "...",
  "transformation": "...",
  "answer_source_ids": ["..."],
  "distractor_source_ids": ["..."],
  "uses_gold_source_for_construction": true,
  "gold_source_hidden_from_method": true
}
```

## Next Steps Before Main-Conference Submission

1. Balance each stress family to at least 50-100 samples where possible.
2. Add human or secondary-model validation for stress labels.
3. Release construction scripts with deterministic seeds.
4. Report per-stress-family results, not only mixed aggregate.
5. Add evidence recall and selected-distractor-rate alongside answer accuracy.
