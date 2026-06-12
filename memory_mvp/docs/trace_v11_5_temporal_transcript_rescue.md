# TRACE v11.5 Temporal Transcript Rescue

TRACE v11.5 adds a conservative high-rate temporal transcript decoder to the
rate-distortion physical codebook.  It targets a boundary exposed by the O500
oracle-source diagnostic: when answer-source sessions are already isolated,
aggressive compression can remove local temporal evidence that a raw transcript
reader would still use.

## Decoder Policy

The decoder is label-free and does not inspect gold answers, answer-source ids,
or judge outputs.  It starts from a low-rate TRACE row and a high-rate transcript
candidate.  The transcript candidate is selected only when:

1. the question is temporal;
2. the transcript candidate is a compact, non-abstaining answer; and
3. either the selected low-rate view is compact and abstained, or the richer
   TRACE view produced a visibly confused ordered-set answer while the
   transcript answer covers all ordered entities in the question.

This preserves TRACE's missing-evidence behavior.  If the richer TRACE view
abstains cleanly, the transcript answer is not allowed to overwrite it.

## Results

All rows below are paired-cached compositions.  Unchanged rows reuse the
fallback judgment; changed rows reuse the existing judged transcript candidate.

| Dataset | Base TRACE | v11.5 | Delta | Transcript rescues | Fixes | Losses |
|---|---:|---:|---:|---:|---:|---:|
| LongMemEval-S500 | 0.7622 | 0.7622 | +0.0000 | 0 | 0 | 0 |
| LongMemEval-M500 | 0.6300 | 0.6300 | +0.0000 | 0 | 0 | 0 |
| LongMemEval-O500 | 0.7500 | 0.7540 | +0.0040 | 4 | 2 | 0 |

O500 temporal improves from 0.4737 to 0.4887.  The two paired fixes are:

- `d01c6aa8`: compact view abstains; transcript recovers age `27`.
- `gpt4_7ca326fa`: ordered-set decoder confusion; transcript recovers the
  ordered graduation list for Emma, Rachel, and Alex.

## Commands

```bash
python src/apply_temporal_transcript_rescue.py \
  --fallback_predictions results/trace_v11_1_o500_view_policy/rd_view_policy_cached_judged.jsonl \
  --transcript_predictions results/longmemeval_o500_20260525/judge/judged_raw8192.jsonl \
  --output_jsonl results/trace_v11_5_o500_temporal_transcript_rescue/cached_judged_trace_v11_5_temporal_transcript_rescue.jsonl \
  --summary_csv results/trace_v11_5_o500_temporal_transcript_rescue/summary.csv \
  --comparison_md results/trace_v11_5_o500_temporal_transcript_rescue/comparison.md
```

S500 and M500 safety checks use the same script with their corresponding
fallback and transcript artifacts:

```text
results/trace_v11_5_s500_temporal_transcript_rescue/summary.csv
results/trace_v11_5_m500_temporal_transcript_rescue/summary.csv
```

## Interpretation

This is not a general preference for raw context.  It is a high-rate physical
view used only when low-rate temporal compression has clear decoder risk.
The result supports the broader TRACE claim: a rate-distortion memory system
should choose among physical evidence views, including occasionally spending
more rate when the compact code is likely to increase answer distortion.
