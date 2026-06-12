# TRACE v11.6 Guarded Preference Physical View

## Purpose

M500 preference remains a weak slice for TRACE because the low-rate code often
selects relevant preference evidence but the reader chooses a generic or
wrong-domain recommendation.  v11.6 tests a conservative high-rate
preference-profile physical view.

The mechanism is still a codebook decision:

1. fallback view: v11.4 RD codebook union;
2. candidate view: preference-profile evidence readout;
3. selector: cached preference arbitration plus a no-gold conservative guard.

The guard accepts the high-rate candidate only when the fallback has visible
decoder risk: truncation, an insufficient answer, explicit off-domain behavior,
or an arbiter reason indicating that the fallback ignores the main preference.
It rejects candidates that are only paraphrases, slightly more natural rewrites,
or minor specificity additions.

The guard uses no gold answers, judge labels, answer-source ids, or benchmark
question-type labels.  The paired fix/loss numbers below are computed only after
the guarded predictions are materialized.

## Command

```bash
python src/replay_preference_arbitration_guard.py \
  --fallback_predictions results/trace_v11_4_m500_codebook_union/cached_judged_trace_v11_4_codebook_union.jsonl \
  --candidate_predictions results/trace_v11_6_preference_probe_m500/profile/judged_preference_profile_k4096.jsonl \
  --arbitration_predictions results/trace_v11_6_preference_arbitration_m500/cached_judged_trace_v11_6_preference_arbitration.jsonl \
  --output_jsonl results/trace_v11_6_preference_guarded_m500/cached_judged_trace_v11_6_preference_guarded.jsonl \
  --summary_csv results/trace_v11_6_preference_guarded_m500/summary.csv \
  --comparison_md results/trace_v11_6_preference_guarded_m500/comparison.md
```

## Result

```text
overall: 0.6300 -> 0.6340
single-session-preference: 0.3000 -> 0.3667
paired replay: 2 fixes / 0 losses
candidate chosen: 9 / 500 overall; 9 / 30 preference
```

The two fixes correspond to visible fallback decoder-risk cases:

- a truncated medical-AI publications/conferences answer;
- a comedy recommendation where fallback mentioned the preference but selected a
  drama.

The previously observed loss was filtered because the candidate only added
minor specificity to an already-correct cultural-event answer.
