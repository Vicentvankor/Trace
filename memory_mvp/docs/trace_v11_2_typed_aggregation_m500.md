# TRACE v11.2 Typed Aggregation Diagnostic on M500

This diagnostic tests whether the rate-distortion physical-view method should
be extended with a typed aggregation decoder for multi-session numeric
questions.  The overlay is conservative: it starts from the v11.1 clean
rate-distortion view-policy predictions and only replaces the answer when a
typed multi-session operator can fire without labels, gold answers,
answer-source ids, or judge outputs.

## Command

```bash
python src/run_multi_session_operator_router.py \
  --data data/processed/longmemeval_m_500.jsonl \
  --fallback_predictions results/trace_v11_1_m500_view_policy/rd_view_policy_clean_predictions.jsonl \
  --output_jsonl results/trace_v11_2_m500_typed_aggregation/predictions_trace_v11_2_typed_aggregation_k4096.jsonl \
  --budget 4096 \
  --operators count duration argmax list_select \
  --max_workers 32 \
  --model deepseek-v4-flash \
  --max_output_tokens 320 \
  --request_retries 5 \
  --request_retry_base 1.0 \
  --safety_policy conservative
```

The router fired on 16 of 500 examples:

```text
operator_used=16 total=500 by_operator={'count': 14, 'list_select': 1, 'argmax': 1}
```

## Result

| System | Overall | Multi-session | Ctx. |
|---|---:|---:|---:|
| TRACE v11.1 RD-view | 0.6260 | 0.4436 | 785 |
| TRACE v11.2 + typed aggregation overlay (paired cached) | 0.6280 | 0.4511 | 785 |

The overlay fixes one v11.1 error and introduces no new judged losses in the
paired cached comparison.  The full-rejudge summary initially reported 0.6300,
but one apparent win had the same prediction in both systems and was only a
judge-label flip.  The paired cached number is therefore the auditable result.
The gain is real but small, so this is not promoted alone as a new main method.
It is useful as evidence that some remaining M500 multi-session errors are
physical-decoder errors rather than source-recall errors.

## Interpretation

The main ICDE method should remain TRACE v11.1: an explicit rate-distortion
evidence code plus a physical evidence-view codebook.  Typed aggregation is a
candidate future decoder in that codebook.  The diagnostic supports the method
story without turning the main paper into another list of benchmark-specific
patches.

Artifacts:

```text
results/trace_v11_2_m500_typed_aggregation/predictions_trace_v11_2_typed_aggregation_k4096.jsonl
results/trace_v11_2_m500_typed_aggregation/judged_trace_v11_2_typed_aggregation_k4096.jsonl
results/trace_v11_2_m500_typed_aggregation_paired_cached/summary.csv
results/trace_v11_2_m500_typed_aggregation/stable_comparison.md
```
