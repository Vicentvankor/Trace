# Main-Conference Recovery Plan

Last updated: 2026-05-24

Goal: move the current RC-TCMC paper from a plausible 5/10 borderline submission to a defensible 7/10 main-conference submission.

## Diagnosis

The paper's strongest assets are the memory-compilation framing, the same-selection rendering control, the budget curve, and the reader-calibration regression.

The main reviewer risks are:

1. The method can be read as prompt engineering plus heuristic routing.
2. Relevance top-k is not a sufficient baseline suite.
3. The 50-example calibration split may look unstable.
4. Semantic judge accuracy needs stronger trust evidence.
5. Preference, temporal, and LoCoMo multi-hop failures need a sharper boundary analysis.
6. Any route that uses benchmark `question_type` metadata must be disclosed or replaced by a true non-oracle router.

## Priority 0: Non-Oracle Route Audit

Before adding more experiments, audit which reported results use benchmark task labels.

Required output:

- A table with every paper-facing method, its script, its data file, and whether it uses `question_type`.
- A replacement or justification for each route that reads benchmark metadata.
- A paper statement distinguishing:
  - task labels used only for analysis,
  - route signals available at inference time,
  - oracle/adaptive upper bounds.

Suggested checks:

```bash
rg -n "question_type|meta.get\\(\"question_type\"|meta\\]\\[\"question_type\"" src scripts
```

Acceptance criterion: the deployable RC-TCMC row must not depend on hidden labels unless the paper explicitly reports it as label-assisted. If label-assisted routes remain, rename the method and add a true heuristic router row.

Status 2026-05-24:

- Added `heuristic_routed_bec` to `src/run_baselines.py`.
- This method uses heuristic route inference from query and memory text, not benchmark `question_type`, and records `heuristic_route_label` / `heuristic_route_reason` in prediction rows.
- Mock smoke passed on `data/processed/longmemeval_s_50.jsonl`.
- Heldout450 DeepSeek-Chat run plus DeepSeek-v4-Flash judge completed under `results/nonoracle_route_audit_20260524/heuristic_routed_bec_deepseek_chat/`.
- Result: `heuristic_routed_bec` reaches 0.3800 semantic judge accuracy, versus 0.1978 for relevance top-k and 0.6333 for the current RC-TCMC heldout row.
- Interpretation: no-label routing is useful but insufficient. Route prediction and label-free candidate compiler construction are now the main deployability gaps.
- Step-1 extension: direct heldout450 comparison at 4096 token with judge is done.
  - `routed_bec` judge: 0.5267
  - `heuristic_routed_bec` judge: 0.3778
  - `relevance_topk` judge: 0.1933
- Focused improvement for items 1 and 3 is now done.
  - Added deployable `heuristic_routed_bec_v3_merged`.
  - Result: `0.5200`, compared with label-assisted `routed_bec` at `0.5267`.
  - The no-label gap is now `-0.0067`, down from `-0.1489`.
  - Artifacts:

```text
docs/nonoracle_v3_improvement_20260524.md
results/nonoracle_improvement_20260524/nonoracle_v3_main_table.md
results/nonoracle_improvement_20260524/v3_merged_vs_label_assisted_pairwise.md
```

## Priority 1: Strong Baselines

Add a baseline table that answers the reviewer's strongest objection: compiled evidence must beat stronger raw-context and compaction baselines, not only naive relevance top-k.

Minimum baseline suite:

| Baseline | Purpose | Existing entry point |
| --- | --- | --- |
| `recency_topk` | Controls for latest-memory bias | `src/run_baselines.py` |
| `stale_filtered_relevance` | Stronger raw retrieval with update filtering | `src/run_baselines.py` |
| `adaptive_stale_filtered_relevance` | Adaptive relevance under token budget | `src/run_baselines.py` |
| `full_context` or larger raw budget | Tests long-context claim directly | `src/run_baselines.py` |
| same IDs + stronger raw prompt | Tests whether raw prompt wording explains the gain | `src/run_fixed_selection_rendering.py` |
| summarization / compaction | Tests compact raw summaries against compiled evidence | new script or extension |
| LLM reranker | Tests whether better selection alone closes the gap | new script or extension |

First experiment to run:

```bash
python src/run_baselines.py \
  --data data/processed/longmemeval_s500_heldout450_seed42.jsonl \
  --methods recency_topk stale_filtered_relevance adaptive_stale_filtered_relevance \
  --budgets 4096 8192 \
  --budget_mode token \
  --composition_mode chronological \
  --prompt_mode strict_answer \
  --output_dir results/reviewer_strong_baselines_20260524 \
  --model deepseek-chat \
  --max_workers 16
```

Then judge with `src/judge_predictions.py` and summarize with `src/build_main_results_table.py`.

Acceptance criterion: RC-TCMC should remain ahead of the strongest non-compiled raw-context baseline at the same budget, and ideally ahead of 8192-token raw baselines at 2048 or 4096 tokens.

Status 2026-05-24:

- Completed DeepSeek-Chat generation and DeepSeek-v4-Flash judging on heldout450 for:
  - `recency_topk` at 4096/8192 tokens;
  - `stale_filtered_relevance` at 4096/8192 tokens;
  - `adaptive_stale_filtered_relevance` at 4096/8192 tokens.
- Strong-baseline table:

```text
results/reviewer_strong_baselines_20260524/strong_baseline_table.md
```

Main result:

| Method | Budget | Overall | Avg rendered tokens |
| --- | ---: | ---: | ---: |
| `recency_topk` | 4096 | 0.1178 | 4004.10 |
| `recency_topk` | 8192 | 0.1400 | 8096.80 |
| `stale_filtered_relevance` | 4096 | 0.1956 | 3925.88 |
| `stale_filtered_relevance` | 8192 | 0.3022 | 7996.87 |
| `adaptive_stale_filtered_relevance` | 4096 | 0.1956 | 3916.63 |
| `adaptive_stale_filtered_relevance` | 8192 | 0.3044 | 7989.81 |
| `heuristic_routed_bec` | 4096 | 0.3778 | 1914.05 |
| `routed_bec` | 4096 | 0.5267 | 1482.89 |

Interpretation:

- The strongest raw-context baseline in this run is `adaptive_stale_filtered_relevance@8192` at `0.3044`.
- It remains below true no-label `heuristic_routed_bec@4096` (`0.3778`) and well below compiled `routed_bec@4096` (`0.5267`).
- This directly addresses the reviewer objection that the gain may come only from a weak relevance top-k baseline.

## Priority 2: Same-Selection Strong Raw Prompt

This is the highest-value control because it protects the central representation claim.

Required variants with fixed memory IDs:

1. Raw chronological list + current strict prompt.
2. Raw chronological list + stronger instruction: resolve latest updates, deduplicate, ignore stale/distractors, abstain only when missing.
3. Compiled evidence rendering.

Acceptance criterion: compiled evidence should beat the stronger raw prompt, or the paper should narrow the claim to "compiled representation plus explicit evidence contract" rather than prompt-independent representation.

Status 2026-05-24:

- Completed on heldout450 with DeepSeek-Chat reader and DeepSeek-v4-Flash semantic judge.
- Same relevance-selected IDs: raw baseline prompt `0.1889`, raw strict prompt `0.1956`.
- Same routed_bec-selected IDs: raw chronological strict `0.4733`, compiled evidence `0.5267`.
- Compiled rendering reduces average rendered memory tokens from `9268.32` to `1482.89` under the routed-ID control.
- Conclusion: stronger raw prompt does not close the representation gap. Keep this as a main-paper control.

Artifacts:

```text
results/step1_non_oracle/summary/same_selection_prompt_table.md
results/step1_non_oracle/summary/same_selection_routed_compiled_vs_raw.md
```

## Priority 3: Calibration Robustness

Run repeated calibration splits and calibration-size sensitivity.

Required grid:

- seeds: `13, 21, 42, 87, 101`
- calibration sizes: `10, 25, 50, 100`
- readers: Qwen3.5-Flash and DeepSeek-Chat if budget allows; otherwise DeepSeek-Chat first.

Existing entry point:

```bash
python src/calibrate_reader_policy.py \
  --data data/processed/longmemeval_s_500.jsonl \
  --variant no_versioned:PATH_TO_JUDGED_NO_VERSIONED \
  --variant versioned:PATH_TO_JUDGED_VERSIONED \
  --output_dir results/calibration_robustness_20260524/seed42_size50 \
  --calibration_size 50 \
  --seed 42 \
  --select_group overall \
  --tolerance 0.0
```

Acceptance criterion: selected policy and held-out accuracy should be stable enough to report mean/std. If selection flips, report it honestly and frame calibration as conservative risk control, not a guaranteed optimizer.

Status 2026-05-24:

- Added `scripts/run_calibration_robustness_grid.py`.
- Ran 5 seeds x 4 calibration sizes (`10,25,50,100`) for two grids.

Grid A, heldout450 Step-1 candidates:

```text
results/calibration_robustness_20260524/heldout450_step1_grid/grid_summary.md
results/calibration_robustness_20260524/heldout450_step1_grid_select_ku/grid_summary.md
```

Variants: `relevance`, `routed_bec`, `heuristic_routed_bec`.

Result:

| Select group | Calibration sizes | Selection stability | Heldout overall mean/std |
| --- | --- | --- | --- |
| overall | 10/25/50/100 | `routed_bec` selected in 20/20 runs | roughly 0.52 mean, <=0.0075 std by size |
| knowledge-update | 10/25/50/100 | `routed_bec` selected in 20/20 runs | roughly 0.52 mean, <=0.0075 std by size |

Grid B, full S500 paper-facing variants:

```text
results/calibration_robustness_20260524/s500_variant_grid/grid_summary.md
```

Variants: `relevance`, `routed_bec`, `compiler_v2`, `current_best`, `nonoracle_v4`.

Result:

| Calibration size | Selected variants | Heldout mean | Heldout std |
| ---: | --- | ---: | ---: |
| 10 | `nonoracle_v4`: 3, `routed_bec`: 2 | 0.5894 | 0.0452 |
| 25 | `nonoracle_v4`: 5 | 0.6257 | 0.0064 |
| 50 | `nonoracle_v4`: 5 | 0.6253 | 0.0087 |
| 100 | `nonoracle_v4`: 5 | 0.6260 | 0.0146 |

Interpretation:

- Calibration is unstable at size 10 when variants are close or the sample is too small.
- From size 25 onward, selection is stable in the full S500 grid.
- Because `nonoracle_v4` still has the route-audit caveat, use Grid B as stability evidence for the existing paper-facing artifact, not as final deployability proof.
- Grid A is the cleaner robustness evidence for the Step-1 candidates.

## Priority 4: Evaluation Trust

Upgrade the judge audit.

Minimum viable upgrade:

- 200-300 examples stratified by pairwise outcome:
  - RC-TCMC correct / baseline wrong,
  - baseline correct / RC-TCMC wrong,
  - both correct,
  - both wrong.
- Blind human labels or at least model labels with human adjudication.
- Publish judge prompt and adjudication rules.
- Add multi-judge agreement if API budget permits.

Existing useful entry point:

```bash
python scripts/build_judge_validation_sample.py
```

Acceptance criterion: the main trend should remain after removing judge-disagreement cases or adjudicating them manually.

Status 2026-05-24:

- Extended `scripts/build_judge_validation_sample.py` with generic `--pair NAME=TCMC_JSONL,BASELINE_JSONL` support.
- Exported a 250-example stratified validation sample for the main reviewer-facing comparison:

```text
results/evaluation_trust_20260524/heldout450_routed_bec_vs_adaptive_stale8192_validation_sample_250.csv
results/evaluation_trust_20260524/heldout450_routed_bec_vs_adaptive_stale8192_validation_sample_250.md
```

Sample composition:

| Outcome group | Count |
| --- | ---: |
| RC-TCMC only correct | 72 |
| raw baseline only correct | 12 |
| both wrong | 90 |
| both correct | 76 |

- Added a second semantic judge using `qwen3.5-flash` for both systems.
- Cross-judge artifacts:

```text
results/evaluation_trust_20260524/cross_judge_main_table.md
results/evaluation_trust_20260524/cross_judge_agreement.md
```

Main cross-judge result:

| Method | DeepSeek-v4 judge | Qwen judge | Agreement |
| --- | ---: | ---: | ---: |
| `routed_bec@4096` | 0.5267 | 0.5067 | 0.9533 |
| `adaptive_stale_filtered_relevance@8192` | 0.3044 | 0.2911 | 0.9778 |

Interpretation:

- The RC-TCMC advantage remains under a second judge: `+0.2223` with DeepSeek-v4 and `+0.2156` with Qwen.
- The next missing piece is actual human annotation of the exported 250-row CSV.

model-assisted audit update:

- Added `scripts/build_model_assisted_audit_from_cross_judge.py`.
- Filled a preliminary model-assisted audit file:

```text
results/evaluation_trust_20260524/heldout450_routed_bec_vs_adaptive_stale8192_model_assisted_audit_250.csv
results/evaluation_trust_20260524/heldout450_routed_bec_vs_adaptive_stale8192_model_assisted_audit_250_summary.md
```

Important: this is still not true human validation. It is a model-assisted triage pass that should be manually reviewed before paper use.

Audit result on the stratified 250-example sample:

| Metric | Value |
| --- | ---: |
| TCMC judge-audit agreement | 245/250 = 0.980 |
| Raw-baseline judge-audit agreement | 245/250 = 0.980 |
| TCMC audit accuracy | 145/250 = 0.580 |
| Raw-baseline audit accuracy | 87/250 = 0.348 |

The audit preserves the main trend on the stratified validation sample, with TCMC ahead by `+0.232`.

## Priority 5: Failure Analysis

Add a compact failure table in the main paper or appendix.

Required slices:

- Preference failures, especially Qwen3.5-Flash.
- Temporal failures after RC-TCMC.
- LoCoMo multi-hop unchanged cases.
- Cases where relevance top-k beats RC-TCMC.
- Router misses versus selector misses versus schema misses versus reader misses.

Acceptance criterion: failures should support a boundary claim:

> RC-TCMC improves evidence construction for updates, aggregation, and user-memory questions, but preference recommendation, temporal normalization, and conversational multi-hop require stronger readout or relation inference.

Status 2026-05-24:

- Added `scripts/build_pairwise_outcome_table.py`.
- Generated pairwise outcome and case files:

```text
results/failure_analysis_20260524/pairwise_outcome_table.md
results/failure_analysis_20260524/pairwise_routed_bec_vs_adaptive_stale8192.md
results/failure_analysis_20260524/temporal_pairwise_routed_bec_vs_adaptive_stale8192.md
results/failure_analysis_20260524/preference_pairwise_routed_bec_vs_adaptive_stale8192.md
```

Pairwise summary against the strongest raw 8192-token baseline:

| Slice | n | RC-TCMC | Raw 8192 | Delta | RC-only | Raw-only | Both wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overall | 450 | 0.5267 | 0.3044 | +0.2222 | 112 | 12 | 201 |
| knowledge-update | 70 | 0.8286 | 0.4714 | +0.3571 | 26 | 1 | 11 |
| multi-session | 120 | 0.3917 | 0.1667 | +0.2250 | 32 | 5 | 68 |
| single-session-user | 63 | 0.8889 | 0.3810 | +0.5079 | 33 | 1 | 6 |
| temporal-reasoning | 120 | 0.2250 | 0.1250 | +0.1000 | 16 | 4 | 89 |
| single-session-preference | 27 | 0.1481 | 0.0000 | +0.1481 | 4 | 0 | 23 |

Interpretation:

- The strongest empirical story is update/user-memory evidence construction.
- Multi-session improves but still has many both-wrong cases.
- Temporal and preference should be framed as open failure modes, not solved categories.

Focused improvement update:

- Preference is no longer a zero-gain slice for the deployable no-label row.
- `heuristic_routed_bec_v3_merged` reaches `0.3333` on preference, versus old no-label `0.0000` and label-assisted `0.1481`.
- Temporal improves only modestly: old no-label `0.2000`, v3 no-label `0.2167`, label-assisted `0.2250`.
- Conclusion: preference can now be described as improved by recommendation-oriented readout, while temporal should remain an explicit limitation.

## Paper Edits Already Started

- `paper/main.tex` now includes Algorithm 1 for RC-TCMC inference.
- `paper/main.tex` now includes an operation-specific evidence-contract table.
- The method section now states concrete selector features: lexical relevance, slot coverage, timestamp/session coverage, stale indicators, source diversity, and redundancy.

## Next Concrete Step

Use `heuristic_routed_bec_v3_merged` as the deployable no-label row in the next paper table, with a note that the merged artifact replaces only the temporal subset because non-temporal v3 is identical to v2. The remaining technical priority is temporal reasoning, not route deployability.
