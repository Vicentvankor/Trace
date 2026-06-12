# Temporal v8 Iteration (2026-05-25)

## Goal

Temporal was the weakest remaining LongMemEval slice. The v8 target was to test whether the bottleneck is source retrieval, reader-facing temporal representation, or date arithmetic/readout.

## Changes

- Added source dates to `MemoryItem` so temporal selectors/renderers can use memory metadata dates.
- Replaced the v8 temporal branch with temporal pair/anchor selection:
  - pair completion for elapsed-time and first/most-recent comparisons;
  - source-date anchor retrieval for "days/weeks/months ago", "last Saturday", and similar queries;
  - remaining budget filled by temporal/date/overlap bridge evidence.
- Added `temporal_pair_completion_table`, which maps queried events to direct evidence rows with source date, evidence date, source id, and snippet.
- Expanded the deterministic comparator:
  - relative days/weeks/months ago;
  - which-first / which-recent;
  - small-set ordering;
  - broader before/since/when slot parsing.
- Fixed `run_baselines.py --summary_csv` so full output paths are not accidentally nested under `output_dir`.

## Main Results

| Split | Method | n | Temporal judge accuracy |
| --- | ---: | ---: | ---: |
| S500 temporal | old routed BEC | 120 | 0.1667 |
| S500 temporal | v8 reader only | 120 | 0.2333 |
| S500 temporal | v8 + deterministic temporal operator | 120 | 0.4583 |
| M500 temporal | old v3 | 133 | 0.1203 |
| M500 temporal | v8 reader only | 133 | 0.1353 |
| M500 temporal | PRISM-adapted | 133 | 0.2782 |
| M500 temporal | v8 + deterministic temporal operator | 133 | 0.4211 |

## Full-Result Integration

The temporal operator was merged back into the full judged S500 and M500 artifacts by replacing only temporal-query rows with the judged operator predictions.
This checks whether the temporal fix improves the deployed main result rather than only a temporal subset.

| Split | Method | n | Overall | Temporal | Avg ctx tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| S500 held-out | RC-TCMC reader-only | 450 | 0.6111 | 0.2917 | 1484.7 |
| S500 held-out | RC-TCMC + temporal operator | 450 | 0.6556 | 0.4583 | 1533.7 |
| S500 held-out | PRISM-adapted | 450 | 0.5733 | 0.3667 | 207.6 |
| M500 diagnostic | RC-TCMC reader-only | 500 | 0.3980 | 0.1203 | 1488.1 |
| M500 diagnostic | RC-TCMC + temporal operator | 500 | 0.4780 | 0.4211 | 1482.2 |
| M500 diagnostic | PRISM-adapted | 500 | 0.4660 | 0.2782 | 221.4 |

Integrated artifacts:

- `results/rc_tcmc_v8_temporal_20260525/full_s500_merged/judged_rc_tcmc_v8_temporal_operator_full_s500.jsonl`
- `results/rc_tcmc_v8_temporal_20260525/full_s500_merged/main_table.csv`
- `results/rc_tcmc_v8_temporal_20260525/full_m500_merged/judged_rc_tcmc_v8_temporal_operator_full_m500.jsonl`
- `results/rc_tcmc_v8_temporal_20260525/full_m500_merged/main_table.csv`

Pairwise bootstrap after integration:

- S500 versus PRISM: +0.0822 overall, 95% CI [0.0289, 0.1356].
- M500 versus raw 8192: +0.3120 overall, 95% CI [0.2660, 0.3580].
- M500 versus LLM compiler: +0.3200 overall, 95% CI [0.2720, 0.3660].
- M500 versus PRISM: +0.0120 overall, 95% CI [-0.0360, 0.0600]; temporal +0.1429, 95% CI [0.0376, 0.2481].

## Selector Diagnosis

Source recall improved before the deterministic operator:

| Split | Old any-source recall | v8 any-source recall | Old all-source recall | v8 all-source recall |
| --- | ---: | ---: | ---: | ---: |
| S500 temporal | 0.7000 | 0.8333 | 0.1083 | 0.2750 |
| M500 temporal | 0.5188 | 0.6541 | 0.1278 | 0.1504 |

Reader-only accuracy did not rise much despite better source recall. This confirms that temporal is not only a retrieval problem: the reader still makes date arithmetic and event-date mapping mistakes.

## Operator Coverage

| Split | Supported by comparator | Comparator used | Total |
| --- | ---: | ---: | ---: |
| S500 temporal | 85 | 76 | 120 |
| M500 temporal | 97 | 86 | 133 |

Accuracy by relation after the revised operator:

| Split | Relation | n | Accuracy |
| --- | --- | ---: | ---: |
| S500 | duration_days | 18 | 0.5556 |
| S500 | relative_days_ago | 10 | 0.6000 |
| S500 | relative_weeks_ago | 5 | 1.0000 |
| S500 | which_first | 31 | 0.5484 |
| S500 | unsupported | 35 | 0.2000 |
| M500 | duration_days | 25 | 0.6000 |
| M500 | relative_days_ago | 11 | 0.5455 |
| M500 | relative_months_ago | 5 | 0.8000 |
| M500 | relative_weeks_ago | 5 | 0.8000 |
| M500 | which_first | 33 | 0.5455 |
| M500 | unsupported | 36 | 0.0833 |

## Remaining Temporal Bottlenecks

- Unsupported temporal lookup remains weak: "What did I do two weeks ago?", "Who did I meet last Tuesday?", "Which kitchen appliance did I buy 10 days ago?" These need a temporal-anchor event lookup operator, not only date arithmetic.
- Open-set ordering is still weak: "order of six museums", "order of sports events", "airlines from earliest to latest" require enumerating a set of event candidates before sorting.
- Some duration errors come from wrong fact-date mapping even when the comparator fires, e.g. selecting a nearby but wrong fact with a date.
- Some questions are duration aggregation rather than elapsed time, e.g. total weeks spent reading/listening, and need a duration-sum operator.

## Recommendation

Merge the deterministic temporal operator into the temporal branch as `RC-TCMC temporal-v8 operator`. In the paper, report reader-only v8 as an ablation and operator-v8 as the main temporal fix. The honest claim is that temporal improves when evidence compilation is paired with deterministic date readout; unresolved cases are open-set temporal lookup and duration aggregation.
