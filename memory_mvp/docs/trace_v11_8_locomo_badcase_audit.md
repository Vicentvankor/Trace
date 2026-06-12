# TRACE v11.8 LoCoMo Badcase Audit

## Purpose

After promoting M500 v11.7, the remaining cross-dataset bottleneck is LoCoMo:
category 3 multi-hop remains at 0.4091 and category 5 has very low reported
accuracy.  This audit checks whether those are actionable TRACE compression
failures or evaluation/readout boundaries.

## Commands

```bash
python src/analyze_locomo_judged.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --entry trace_v11_3=results/trace_v11_3_locomo_set_coverage/cached_judged_trace_v11_3_set_coverage_k4096.final.jsonl \
  v10_graph=results/trace_v10_locomo500/judged_trace_v10_locomo_graph_typed_readout_k4096.jsonl \
  routed=results/locomo_qa500_with_dates_baselines_k4096_judge/judged_locomo_qa500_with_dates_baselines_k4096_routed_bec_k4096.jsonl \
  --output_csv results/analysis/locomo_v11_3_category_overlap.csv \
  --output_md results/analysis/locomo_v11_3_category_overlap.md

python src/run_schema_chain_reader.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --fallback_predictions results/trace_v11_3_locomo_set_coverage/cached_judged_trace_v11_3_set_coverage_k4096.final.jsonl \
  --output_jsonl results/trace_v11_8_locomo_inference_probe/predictions_locomo_inference_chain_category3.jsonl \
  --schema locomo_inference_chain \
  --target locomo_multi_hop \
  --selection fallback \
  --budget 4096 \
  --max_workers 16 \
  --request_retries 2 \
  --request_retry_base 0.5 \
  --model deepseek-v4-flash \
  --max_output_tokens 96

python src/judge_predictions.py \
  --data data/processed/locomo_qa_500_with_dates.jsonl \
  --predictions results/trace_v11_8_locomo_inference_probe/predictions_locomo_inference_chain_category3.jsonl \
  --output_jsonl results/trace_v11_8_locomo_inference_probe/judged_locomo_inference_chain_category3.jsonl \
  --summary_csv results/trace_v11_8_locomo_inference_probe/judged_locomo_inference_chain_category3_summary.csv \
  --model deepseek-v4-flash \
  --max_workers 16 \
  --request_retries 2 \
  --request_retry_base 0.5 \
  --max_output_tokens 80 \
  --overwrite

python src/audit_locomo_answer_quality.py \
  --processed data/processed/locomo_qa_500_with_dates.jsonl \
  --original_json data/benchmarks/locomo/data/locomo10.json \
  --output_csv results/trace_v11_8_locomo_inference_probe/locomo_answer_quality.csv \
  --output_md results/trace_v11_8_locomo_inference_probe/locomo_answer_quality.md
```

## Findings

LoCoMo v11.3 remains strongest overall among the tracked LoCoMo surfaces:

```text
TRACE v11.3 overall: 0.5380
v10 graph/typed:     0.5040
routed BEC:          0.4300
```

The gains are not in multi-hop:

```text
category 3 multi-hop:
TRACE v11.3:     0.4091
v10 graph/typed: 0.4091
routed BEC:      0.4091
```

The v11.8 inferential readout probe also does not move category 3:

```text
locomo_inference_chain category 3: 0.4091
paired against v11.3: fixes=0, losses=0, both_correct=9, both_wrong=13
```

This is a clean negative result: changing only the inferential reader prompt over
the same compiled evidence does not reduce distortion.  The remaining failures
need a true relation-aware typed graph/codeword, not another prompt surface.

Category 5 is an evaluation-quality boundary for this processed support set:

```text
category 5 rows: 112
empty answers: 110
empty answers also None in original LoCoMo JSON: 110
empty answers with nonempty original answer: 0
```

Therefore category 5 should not drive method iteration or paper claims unless a
separate answer reconstruction protocol is defined.  It is still included in the
reported LoCoMo-QA500 overall for transparency, but the method discussion should
focus on categories 1--4 and explicitly flag category 5 as answerless in this
support subset.

The answer-bearing subset preserves the TRACE advantage:

```text
category 1--4 accuracy:
TRACE v11.3:     0.6701
v10 graph/typed: 0.6314
routed BEC:      0.5361

non-empty-answer accuracy:
TRACE v11.3:     0.6692
v10 graph/typed: 0.6308
routed BEC:      0.5359
```

This confirms that the answerless category-5 rows are not the source of the
LoCoMo gain; they primarily depress all systems and make category-5 slice
accuracy uninterpretable without a separate annotation protocol.

## Method Implication

The next aligned method step is not more retrieval or more prompt engineering.
It is a new relation-aware physical code:

```text
entity/event mentions -> typed relation tuples -> verified hop chain -> answer
```

The rate--distortion score should assign rate to relation rows, reward new-hop
coverage and endpoint support, penalize unsupported latent traits, and select the
relation codeword only when the ordinary TRACE view has a visible multi-hop
distortion mode.

Follow-up v11.9 implements this relation-codeword encoder and validates the
encoder side with selection-only diagnostics.  On LoCoMo category 3
answer-source-bearing rows, the relation code raises answer-source hit from
0.6000 to 1.0000 and full source cover from 0.4500 to 0.9000 while reducing the
reader-facing token proxy from 3882.3 to 1053.5.  Across answer-bearing
categories 1--4, the rate-coverage sweep selects a high-recall point that
raises answer-source hit from 0.8472 to 1.0000 and full source cover from
0.7617 to 0.9922 while reducing the token proxy from 2860.1 to 1167.3.  The
reader/judge accuracy run still needs a network-enabled API environment; local
sandboxed generation calls are intentionally marked as `__ERROR__` instead of
falling back to older predictions.
