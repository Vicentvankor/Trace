# TRACE ICDE Access-Path Recall Diagnostic

This diagnostic separates the access-path problem from the evidence-code/readout
problem. It does not call a reader or semantic judge. For each dataset, it asks
whether candidate access paths can cover the gold answer-source sessions before
TRACE compiles a bounded evidence view.

Artifacts:

- Script: `memory_mvp/src/evaluate_candidate_union_access_path.py`
- Output directory: `memory_mvp/results/trace_rd_physical_clean_full500_20260603/access_path_recall_diagnostics/`
- Datasets: LongMemEval-S500, LongMemEval-M500, LongMemEval-O500, LoCoMo-QA500
- Feature extraction: no API calls; BM25, TF-IDF, lexical/entity/date/recency/role cues over 1200 leading characters per memory record. Raw token accounting still uses dataset token metadata.

## Main Result

| Dataset | Current TRACE selected recall | TRACE selected raw tokens | Union@16 recall | Union@16 raw tokens | Union@32 recall | Union@32 raw tokens | Union@64 recall | Union@64 raw tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S500 | 0.7605 | 9,891 | 0.8703 | 30,168 | 0.9555 | 58,446 | 1.0000 | 78,920 |
| M500 | 0.5947 | 9,410 | 0.7017 | 30,747 | 0.7584 | 59,443 | 0.7949 | 118,253 |
| O500 | 0.9975 | 4,232 | 1.0000 | 4,261 | 1.0000 | 4,261 | 1.0000 | 4,261 |
| LoCoMo-QA500 | 0.8535 | 6,252 | 0.8437 | 9,991 | 0.9960 | 15,102 | 0.9960 | 15,102 |

## Interpretation

The evidence-code story should be split into two physical operators:

1. Access path: produce a candidate source set with high answer-source recall.
2. Evidence code: compress the candidate set into a reader-facing evidence view under a rate budget.

S500 and LoCoMo are mostly representation-compression problems after a modest
candidate-union access path: by 32 candidates, source recall is 0.9555 on S500
and 0.9960 on LoCoMo. O500 is a pure representation/readout diagnostic because
answer-source coverage is already essentially saturated.

M500 is different. Current TRACE selected sources have only 0.5947 mean
answer-source recall. Candidate union improves this to 0.7584 at 32 candidates
and 0.7949 at 64 candidates, but even the much larger candidate pool does not
recover all source sessions. This means the remaining M500 gap is not just
reader-facing evidence compression; it is also a hard access-path problem in a
large noisy memory pool.

## Method Implication

For the ICDE version, TRACE should be described as an evidence-view physical
operator above explicit access paths, not as a monolithic prompt recipe:

```
memory store -> multi-signal candidate access path -> rate-distortion evidence code -> typed/readout decoder
```

This is stronger and more database-native than saying that TRACE is a routing
prompt. It also explains the dataset pattern:

- O500: access path is solved; remaining errors are physical representation or decoder distortion.
- S500: candidate union can cover sources, so bounded evidence coding and typed readout drive the gain.
- LoCoMo: candidate union can cover sources, but relation/path and role-polarity readout remain important.
- M500: access-path recall is the first bottleneck; future gains require dense/entity/date/source-diverse union before the evidence code.

## Next Optimization Target

The next method iteration should not blindly add more reader-side schema. The
highest expected gain is a two-stage RD physical plan:

1. Use candidate-union access paths to form a high-recall source pool.
2. Apply TRACE's rate-distortion codebook to compress that pool into compact
   support, suppression, missing-evidence, event-date, and aggregation views.

This keeps the method information-theoretic: the access path raises source
information available to the encoder, and the codebook minimizes reader
distortion under a reader-facing rate constraint.
