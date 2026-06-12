# TRACE RD Optimizer Sensitivity

This note records the no-API optimizer sensitivity diagnostic used for the ICDE
TRACE paper.  It addresses the concern that the rate--distortion layer may be
only a framing device with brittle hand-tuned constants.

## Protocol

- Workloads: LongMemEval-S500, LongMemEval-M500, and LongMemEval-O500.
- Sample: 60 evenly spaced examples per workload, selected deterministically
  from each 500-example file.
- Budget: 4096 reader-facing evidence-code tokens.
- Contract policy: fixed deployed no-label policy.
- Reader / judge: none.  This is a CPU-only optimizer diagnostic.
- Metric: answer-source availability proxies, not semantic answer accuracy.
- Perturbations: one optimizer constant at a time around the deployed physical
  cost model.

Command:

```bash
python3 memory_mvp/src/run_trace_rd_sensitivity.py \
  --output_dir memory_mvp/results/trace_rd_sensitivity_20260604 \
  --limit 60 \
  --variant_set compact \
  --datasets \
    S500=memory_mvp/data/processed/longmemeval_s_500.jsonl \
    M500=memory_mvp/data/processed/longmemeval_m_500.jsonl \
    O500=memory_mvp/data/processed/longmemeval_o_500.jsonl
```

## Summary

| Workload | N | Variants | Deployed recall | Recall range | Rate range | Most sensitive knobs |
|---|---:|---:|---:|---:|---:|---|
| S500 | 60 | 11 | 0.7094 | 0.6631--0.7275 | 3408--3519 | support floor, high risk penalty |
| M500 | 60 | 11 | 0.4708 | 0.4250--0.4708 | 3388--3502 | support floor, high risk penalty |
| O500 | 60 | 11 | 0.9958 | 0.9875--0.9958 | 1385--1393 | support floor, high risk penalty |

## Interpretation

The deployed constants are not optimized by semantic judge feedback in this
diagnostic.  The contract policy, dataset, budget, and candidate access path are
held fixed; only the physical cost constants are perturbed.

The main result is stability.  Rate exponent, utility cutoff, candidate-pool
cap, and moderate coverage-weight changes leave mean answer-source recall
unchanged or nearly unchanged on the three workloads.  The two sensitive knobs
are also interpretable:

- Lowering the support floor hurts source recall on S500 and M500.  This
  validates the support floor as a completeness constraint for multi-row
  contracts, not an arbitrary constant.
- Raising redundancy/staleness risk can reduce full-source coverage.  This
  identifies a real optimizer trade-off: aggressive risk suppression shortens
  codes but can hide useful competing evidence.

Thus the rate--distortion layer is best understood as a calibrated physical
cost model.  The paper does not claim to solve the exact expected-distortion
optimization problem; it contributes an auditable optimizer interface whose
constants expose the rate, information, coverage, support, and risk trade-offs
that a learned optimizer could later replace.

## Artifacts

- Summary CSV:
  `memory_mvp/results/trace_rd_sensitivity_20260604/trace_rd_sensitivity_summary.csv`
- Per-query detail CSV:
  `memory_mvp/results/trace_rd_sensitivity_20260604/trace_rd_sensitivity_details.csv`
- Markdown table:
  `memory_mvp/results/trace_rd_sensitivity_20260604/trace_rd_sensitivity.md`
