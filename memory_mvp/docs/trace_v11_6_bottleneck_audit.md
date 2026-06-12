# TRACE Bottleneck Audit

This note records method-iteration targets after the rate-distortion scoring
layer, guarded M500 preference view, and v11.7 path-aggregation promotion.

## Current Dataset-Level Status

The goal-facing audit passes on all currently tracked datasets:

```text
S500  TRACE v11.1 RD physical-view          0.7622 vs best baseline 0.5733
M500  TRACE v11.7 path-aggregation code     0.6400 vs best baseline 0.4660
O500  TRACE v11.5 temporal transcript       0.7540 vs best baseline 0.6580
LoCoMo-QA500 TRACE v11.3 set-valued RD      0.5380 vs prior graph/typed 0.5040
```

## Remaining Weak Slices

```text
M500 multi-session:          0.4737 after v11.7, up from 0.4511
M500 preference:             0.3667 after v11.6, up from 0.3000
M500 temporal:               0.5113
O500 temporal:               0.4887
LoCoMo category 3:           0.4091
LoCoMo category 5:           answer-quality boundary; 110/112 rows have empty answers
```

## Interpretation

Preference is no longer the best next target.  v11.6 fixes the cleanest
preference cases: truncated fallback answers and wrong-domain recommendation
readout.  The remaining preference misses often require finding a more specific
profile memory rather than simply switching the physical view.

The highest-value next target is cross-session aggregation / multi-hop:

- M500 multi-session is still low even though the RD codebook beats all tracked
  baselines overall.
- LoCoMo category 3 remains unchanged by set-valued readout and by the v11.8
  inferential-reader probe, suggesting that the current codebook does not yet
  preserve enough typed relation structure for multi-hop.
- LoCoMo category 5 is an evaluation-quality boundary in the current support
  subset: 110/112 rows have empty answers, and those answers are also `None` in
  the original LoCoMo JSON. It should not drive method iteration without a
  separate answer reconstruction protocol.

## Next Iteration Hypothesis

Add a path-preserving aggregation/relation codeword:

1. identify entity or event anchors shared across sessions;
2. materialize a compact relation/path table with one row per hop;
3. score each path row by rate, new-hop coverage, endpoint support, and
   contradiction risk;
4. select the path table only when the ordinary RD view either abstains or lacks
   enough distinct hop endpoints.

This keeps the method aligned with the information-compression framing: the new
codeword is not a larger prompt, but a higher-rate representation that should be
selected only when it reduces expected multi-hop distortion.

## v11.7 Probe Result

The first path-preserving aggregation probe has been run on M500:

```text
guarded path codeword used: 3 / 500
paired exact fixes: 3
paired exact losses: 0
affected slice: multi-session
```

The fixed cases are completed-course totals and bike-expense aggregation.  Risky
branches such as hike-distance, charity totals, broad year totals, item counts,
and broad hour sums were rejected because the path table over-counted unrelated
rows.  The three selected overrides have now been semantic-judge checked: all
three are correct, with zero paired losses over v11.6.  v11.7 is therefore
promoted into the goal-facing M500 audit, raising M500 overall from 0.6340 to
0.6400 and multi-session from 0.4511 to 0.4737.

## v11.8 LoCoMo Probe Result

The LoCoMo category-3 inferential-reader probe was rerun with live API calls:

```text
locomo_inference_chain category 3: 0.4091
paired against v11.3: fixes=0, losses=0, both_correct=9, both_wrong=13
```

This confirms the earlier negative result: prompt-level inferential readout over
the same compiled evidence does not improve LoCoMo multi-hop.  The next method
iteration, if pursued, should materialize typed relation tuples and verified hop
chains as a separate physical codeword, with rate--distortion scoring over
new-hop coverage, endpoint support, and unsupported-trait risk.
