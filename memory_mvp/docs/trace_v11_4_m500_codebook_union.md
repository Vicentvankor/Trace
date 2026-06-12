# TRACE v11.4 M500 Codebook Union

TRACE v11.4 composes two conservative physical decoders in the same
rate-distortion codebook on LongMemEval-M500:

1. typed aggregation for multi-session questions whose compiled evidence exposes
   an executable aggregation slot; and
2. set-valued readout for questions whose compression distortion is losing
   multiple values.

The composition is paired-cached: unchanged rows reuse the v11.1 cached judge,
and only rows whose prediction changes through a decoder are allowed to replace
the base row.  This avoids counting full-rejudge noise as method improvement.

## Result

| System | Overall | Multi-session | Temporal | Avg. ctx. | Fixes | Losses |
|---|---:|---:|---:|---:|---:|---:|
| TRACE v11.1 RD-view | 0.6260 | 0.4436 | 0.5038 | 785 | -- | -- |
| TRACE v11.3 set-valued readout | 0.6280 | 0.4436 | 0.5113 | 794 | 1 | 0 |
| TRACE v11.4 codebook union | 0.6300 | 0.4511 | 0.5113 | 789 | 2 | 0 |

The two paired fixes are disjoint:

- `gpt4_5501fe77`: typed aggregation changes `INSUFFICIENT` to `TikTok`.
- `gpt4_68e94288`: set-valued readout changes `INSUFFICIENT` to `#PlankChallenge`.

## Judge-Noise Correction

The original v11.2 full rejudge summary reported 0.6300.  One apparent win
(`eeda8a6d_abs`) had the same prediction (`6`) in both base and v11.2; only the
judge label changed.  The paired-cached correction therefore reports v11.2 as
0.6280 and reserves the 0.6300 row for v11.4, where both wins are actual
prediction changes.

## Artifacts

```text
results/trace_v11_2_m500_typed_aggregation_paired_cached/summary.csv
results/trace_v11_4_m500_codebook_union/summary.csv
results/trace_v11_4_m500_codebook_union/cached_judged_trace_v11_4_codebook_union.jsonl
```

The goal audit includes v11.4:

```bash
python src/build_trace_goal_baseline_audit.py
```
