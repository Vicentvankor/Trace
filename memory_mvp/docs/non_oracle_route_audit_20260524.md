# Non-Oracle Route Audit

Last updated: 2026-05-24

Purpose: identify whether paper-facing "deployable" RC-TCMC results are fully non-oracle or whether any component reads benchmark-provided `question_type` metadata.

## Preliminary Finding

The paper-facing claim needs tightening before more API budget is spent.

There is a true heuristic adaptive router implementation in `src/compose_adaptive_task_router.py`:

- `--route_mode heuristic`
- `--route_mode heuristic_v4`
- these modes call `classify_heuristic()` / `classify_heuristic_v4()` and explicitly avoid benchmark `question_type` for the final adaptive source decision.

However, several upstream selector/composition/operator components used to build the candidate sources do read `sample.meta["question_type"]`.
This means a final file can have `adaptive_route_mode=heuristic_v4` while still inheriting candidate predictions whose base construction used benchmark task metadata.

## Evidence From Current Artifacts

### Main non-oracle S500 artifact

Path:

```text
results/nonoracle_adaptive_router_s500/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl
```

Observed fields:

```text
method = TCMC_nonoracle_router_v4
adaptive_route_mode = heuristic_v4
adaptive_route_label = knowledge-update
adaptive_route_reason = update/progress evidence pattern
adaptive_question_type = single-session-user
adaptive_routes = {"multi-session": "compiler_v2"}
```

This supports that the final adaptive routing decision is heuristic, not direct `question_type`.

But the same row also includes:

```text
composition_mode = routed_bec
effective_composition_mode = personal_fact_evidence_table
base_method = routed_compiler_pref_v2
question_type = single-session-user
```

`routed_bec` in `src/run_baselines.py` currently branches on `sample.meta["question_type"]` for selection and composition.

### Oracle adaptive S500 artifact

Path:

```text
results/adaptive_task_router_s500/k4096/cached_judged_adaptive_task_router_k4096.jsonl
```

Observed fields:

```text
method = adaptive_task_router_v1ku_v2ms
adaptive_question_type = single-session-user
adaptive_routes = {"knowledge-update": "compiler_v1", "multi-session": "compiler_v2"}
```

The corresponding composer has an `oracle` mode that directly uses benchmark `question_type`.
This artifact should remain an oracle/adaptive upper bound unless its construction command proves otherwise.

## Code Paths That Read `question_type`

Important paper-facing paths:

| File | Use | Risk |
| --- | --- | --- |
| `src/run_baselines.py` | `routed_bec` selection/composition branches by `question_type` | high for deployable claims |
| `src/run_routed_compiler.py` | builds compiler pipeline from routed base and filtered subsets | medium/high; inspect source commands |
| `src/run_count_claim_operator.py` | gates count operator to `multi-session` | medium |
| `src/run_multi_session_*_operator.py` | gates multi-session operators to `multi-session` | medium |
| `src/run_*_slot_operator.py` | gates slot/table operators to `multi-session` | medium |
| `src/run_relative_time_normalization_operator.py` | gates temporal handling by `temporal-reasoning` / LoCoMo | medium |
| `src/compose_adaptive_task_router.py` | supports both oracle and heuristic modes | low if `heuristic_v4`; high if default `oracle` |

Analysis-only paths also read `question_type`, but that is acceptable:

- `src/bootstrap_ci.py`
- `src/build_main_results_table.py`
- `src/judge_predictions.py`
- `scripts/build_*_table.py`
- diagnostic extract/analyze scripts

## Required Fix Before Paper Freeze

The paper should not describe a method as "non-oracle" unless all inference-time route decisions are available without hidden benchmark labels.

There are three acceptable options:

1. **Strict deployable route:** replace every `question_type` gate in the paper-facing RC-TCMC row with heuristic or LLM-predicted route signals.
2. **Transparent label-assisted route:** rename the current row as `TCMC_label_assisted` and report it as an analysis/upper-bound style method, not deployable.
3. **Two-row reporting:** keep the current row for continuity, but add a true non-oracle row and make the difference explicit.

Recommended route:

- Use option 3 short term.
- If the true non-oracle row is close, promote it.
- If it drops substantially, keep the claim focused on evidence compilation and report route prediction as a separate open systems problem.

## Implemented Candidate: `heuristic_routed_bec`

Added on 2026-05-24:

```text
src/run_baselines.py --methods heuristic_routed_bec --composition_mode heuristic_routed_bec
```

This candidate uses `classify_heuristic_v4()` from `src/compose_adaptive_task_router.py` to infer a route from the query and memory text:

- `knowledge-update` -> personal fact evidence selector/rendering
- `multi-session` -> multi-session chain selector/rendering
- `temporal-reasoning` -> stale-filtered coverage selector and temporal snippet rendering
- default -> relevance token-budget selection and chronological rendering

It writes the following audit fields in each prediction row:

```text
heuristic_route_label
heuristic_route_reason
effective_composition_mode
```

Local validation:

```bash
python -m py_compile src/run_baselines.py src/compose_adaptive_task_router.py

python src/run_baselines.py \
  --data data/processed/longmemeval_s_50.jsonl \
  --methods heuristic_routed_bec \
  --budgets 4096 \
  --budget_mode token \
  --composition_mode heuristic_routed_bec \
  --prompt_mode strict_answer \
  --output_dir /private/tmp/heuristic_routed_bec_smoke \
  --mock \
  --no_progress
```

The mock smoke completed and produced:

```text
[done] method=heuristic_routed_bec budget=4096 acc=0.8200 f1=0.8200
```

Heldout DeepSeek-Chat run completed:

```text
predictions: results/nonoracle_route_audit_20260524/heuristic_routed_bec_deepseek_chat/predictions_heuristic_routed_bec_k4096.jsonl
judged:      results/nonoracle_route_audit_20260524/heuristic_routed_bec_deepseek_chat/judged_heuristic_routed_bec_k4096.jsonl
summary:     results/nonoracle_route_audit_20260524/heuristic_routed_bec_deepseek_chat/judged_heuristic_routed_bec_k4096_summary.csv
```

Semantic judge result:

| Method | Overall | KU | MS | Assistant | Preference | User | Temporal | Avg rendered tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| relevance top-k | 0.1978 | 0.1429 | 0.1250 | 0.9000 | 0.0000 | 0.1587 | 0.0750 | 3999.56 |
| `heuristic_routed_bec` | 0.3800 | 0.6143 | 0.3000 | 0.6800 | 0.0000 | 0.5238 | 0.2083 | 1987.72 |
| current RC-TCMC heldout row | 0.6333 | 0.8286 | 0.6583 | 0.8800 | 0.3333 | 0.8889 | 0.3250 | 1557.05 |

Route distribution for `heuristic_routed_bec`:

| Route | n | Accuracy |
| --- | ---: | ---: |
| default | 125 | 0.2960 |
| knowledge-update | 141 | 0.5957 |
| multi-session | 93 | 0.3226 |
| temporal-reasoning | 91 | 0.2198 |

Interpretation:

- The no-label heuristic route is a meaningful improvement over relevance top-k.
- It is still far below the current RC-TCMC heldout row.
- This confirms that route prediction and label-free candidate construction are now the main deployability gaps.
- The current high RC-TCMC row should not be sold as the only deployable row until this gap is closed or the label-assisted pieces are explicitly disclosed.

Route-confusion highlights:

- Knowledge-update works when routed correctly: 38 examples routed to `knowledge-update` reach 0.8947 accuracy, but 18 fall to `default` with only 0.1667 accuracy.
- Single-session-user also benefits from personal-fact routing: `knowledge-update` route reaches 0.8462, while `default` reaches 0.1935.
- Multi-session remains weak even when detected: correctly routed multi-session examples reach only 0.3067, so label-free routing alone will not recover the current compiler row.
- Temporal remains weak: temporal examples routed to `temporal-reasoning` reach only 0.1429, indicating the current label-free temporal selector/rendering is not enough.
- Preference is still unsolved: all 27 preference heldout examples are judged wrong.

Next technical target:

1. Improve route recall for personal-fact/update/user questions without sending assistant/preference questions into the same route.
2. Build label-free multi-session and temporal specialist candidate compilers, not just a label-free final router.
3. Add a preference route/readout only if a calibration split shows reader-specific improvement.

## Reviewer-Facing Strong Baseline Update

Added on 2026-05-24:

```text
results/reviewer_strong_baselines_20260524/strong_baseline_table.md
```

Heldout450 DeepSeek-Chat + DeepSeek-v4-Flash judge:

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

- A stronger raw 8192-token baseline helps, especially for knowledge-update and user-memory slices.
- It still does not close the gap to compiled evidence.
- The deployability gap remains route/candidate construction, not raw-context prompting alone.

## Evaluation-Trust Update

Added on 2026-05-24:

```text
results/evaluation_trust_20260524/heldout450_routed_bec_vs_adaptive_stale8192_validation_sample_250.csv
results/evaluation_trust_20260524/cross_judge_main_table.md
results/evaluation_trust_20260524/cross_judge_agreement.md
```

Second judge result with `qwen3.5-flash`:

| Method | DeepSeek-v4 judge | Qwen judge | Agreement |
| --- | ---: | ---: | ---: |
| `routed_bec@4096` | 0.5267 | 0.5067 | 0.9533 |
| `adaptive_stale_filtered_relevance@8192` | 0.3044 | 0.2911 | 0.9778 |

The direction of the main claim is stable under the second judge.
The remaining task is manual annotation of the exported 250-row sample.

model-assisted pre-annotation added:

```text
results/evaluation_trust_20260524/heldout450_routed_bec_vs_adaptive_stale8192_model_assisted_audit_250.csv
results/evaluation_trust_20260524/heldout450_routed_bec_vs_adaptive_stale8192_model_assisted_audit_250_summary.md
```

Summary on the stratified 250-example sample:

| Metric | Value |
| --- | ---: |
| TCMC judge-audit agreement | 245/250 = 0.980 |
| Raw-baseline judge-audit agreement | 245/250 = 0.980 |
| TCMC audit accuracy | 145/250 = 0.580 |
| Raw-baseline audit accuracy | 87/250 = 0.348 |

This should be treated as a triage audit until a human reviews the override rows.

## V3 Deployable No-Label Row

Added on 2026-05-24 after focusing on the non-oracle gap and temporal/preference weak slices:

```text
docs/nonoracle_v3_improvement_20260524.md
results/nonoracle_improvement_20260524/nonoracle_v3_main_table.md
results/nonoracle_improvement_20260524/heuristic_routed_bec_v3_merged/judged_heuristic_routed_bec_v3_merged_k4096.jsonl
```

Main heldout450 result:

| Method | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old no-label `heuristic_routed_bec` | 0.3778 | 0.6143 | 0.3000 | 0.6800 | 0.0000 | 0.5238 | 0.2000 |
| new no-label `heuristic_routed_bec_v3_merged` | 0.5200 | 0.8000 | 0.3667 | 0.9000 | 0.3333 | 0.8571 | 0.2167 |
| label-assisted `routed_bec` | 0.5267 | 0.8286 | 0.3917 | 0.9000 | 0.1481 | 0.8889 | 0.2250 |

Pairwise against label-assisted:

```text
results/nonoracle_improvement_20260524/v3_merged_vs_label_assisted_pairwise.md
```

Overall delta is now only `-0.0067`, with 14 v3-only wins and 17 label-assisted-only wins.

Interpretation:

- The deployability gap is largely closed for heldout450.
- Preference improves because v3 routes recommendation/advice questions to a preference route with recommendation-oriented readout.
- Temporal remains a boundary: v3 is close to label-assisted on temporal, but both are low in absolute accuracy.

## Concrete Next Commands

Static scan:

```bash
rg -n "question_type|meta.get\\(\"question_type\"|meta\\]\\[\"question_type\"" src scripts
```

Check final artifact route fields:

```bash
python src/build_main_results_table.py \
  --entry nonoracle=results/nonoracle_adaptive_router_s500/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl \
  --output_csv /private/tmp/nonoracle_check.csv \
  --output_md /private/tmp/nonoracle_check.md
```

Manual artifact probe:

```bash
head -1 results/nonoracle_adaptive_router_s500/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl
head -5 results/nonoracle_adaptive_router_s500/k4096/summary.csv
```

Run the new true-route candidate on heldout:

```bash
python src/run_baselines.py \
  --data data/processed/longmemeval_s500_heldout450_seed42.jsonl \
  --methods heuristic_routed_bec \
  --budgets 4096 \
  --budget_mode token \
  --composition_mode heuristic_routed_bec \
  --prompt_mode strict_answer \
  --output_dir results/nonoracle_route_audit_20260524/heuristic_routed_bec_deepseek_chat \
  --model deepseek-chat \
  --max_workers 16
```

Then judge:

```bash
python src/judge_predictions.py \
  --predictions results/nonoracle_route_audit_20260524/heuristic_routed_bec_deepseek_chat/predictions_heuristic_routed_bec_k4096.jsonl \
  --data data/processed/longmemeval_s500_heldout450_seed42.jsonl \
  --output_jsonl results/nonoracle_route_audit_20260524/heuristic_routed_bec_deepseek_chat/judged_heuristic_routed_bec_k4096.jsonl \
  --summary_csv results/nonoracle_route_audit_20260524/heuristic_routed_bec_deepseek_chat/judged_heuristic_routed_bec_k4096_summary.csv \
  --model deepseek-v4-flash \
  --thinking disabled \
  --max_output_tokens 80 \
  --max_workers 16
```

## Paper Wording Until Fixed

Safe wording:

> RC-TCMC separates evidence compilation from route selection. We report an oracle/adaptive routing upper bound and a heuristic adaptive router, and we audit which candidate compilers use benchmark task metadata. The final deployable claim is restricted to rows whose routing signals are available at inference time.

Avoid for now:

> The current full RC-TCMC pipeline is fully non-oracle.

## Bottom Line

The final adaptive router file appears to use heuristic route selection, but candidate compiler sources and routed evidence construction still include `question_type`-based gates. This is not fatal, but it must be made explicit or replaced before claiming a high-confidence deployable method in a main-conference submission.

## Step-1 Execution Summary (2026-05-24)

Additional heldout450 comparison was run for `budget=4096` token with judge audit:

- `relevance_topk`
- `routed_bec`
- `heuristic_routed_bec`

| Method | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| relevance_topk | 0.1933 | 0.1429 | 0.1167 | 0.8800 | 0.0000 | 0.1587 | 0.0750 |
| routed_bec | 0.5267 | 0.8286 | 0.3917 | 0.9000 | 0.1481 | 0.8889 | 0.2250 |
| heuristic_routed_bec | 0.3778 | 0.6143 | 0.3000 | 0.6800 | 0.0000 | 0.5238 | 0.2000 |

Heuristic route confusion (gold question type × route label) shows misrouting pressure in single-session and temporal buckets, and weak specialization for multi-session/temporal even when detected.

- `knowledge-update -> knowledge-update`: 38, `knowledge-update -> default`: 18
- `multi-session -> multi-session`: 75, `multi-session -> knowledge-update`: 19
- `temporal -> temporal-reasoning`: 63, `temporal -> default`: 24

Full conflict matrix is available in the local command history output and `results/step1_non_oracle/heuristic_routed_bec/` artifacts.

## Step-2 Same-Selection Strong-Prompt Control (2026-05-24)

Purpose: separate reader-facing representation from memory selection and from prompt wording.

Artifacts:

```text
results/step1_non_oracle/summary/same_selection_prompt_table.md
results/step1_non_oracle/summary/same_selection_routed_compiled_vs_raw.md
```

Main results:

| Condition | Selected IDs | Rendering / prompt | Overall | Avg rendered tokens |
| --- | --- | --- | ---: | ---: |
| relevance raw baseline prompt | relevance top-k | chronological + baseline prompt | 0.1889 | 3925.88 |
| relevance raw strict prompt | relevance top-k | chronological + strict prompt | 0.1956 | 3925.88 |
| routed IDs raw strict | routed_bec | chronological + strict prompt | 0.4733 | 9268.32 |
| routed IDs compiled | routed_bec | compiled evidence object | 0.5267 | 1482.89 |

Key readout:

- Strengthening the raw prompt alone barely changes relevance-selected raw context: `0.1889 -> 0.1956`.
- With exactly the same `routed_bec` selected memory IDs, compiled rendering improves over raw chronological strict rendering: `0.4733 -> 0.5267`.
- The compiled rendering also reduces rendered memory tokens from `9268.32` to `1482.89`.
- The representation gain is concentrated in knowledge-update (`+0.1143`), multi-session (`+0.0667`), and temporal (`+0.0583`) slices; preference and single-session-user are unchanged in this control.

Interpretation:

The Step-2 evidence supports the central representation claim: RC-TCMC gains are not explained by a stronger answer prompt alone. Selection still matters, but fixed-ID rendering shows that compiling the same memories into task-conditioned evidence changes reader behavior and context cost.

## Step-3 Calibration Robustness Snapshot (2026-05-24)

Artifacts:

```text
results/calibration_robustness_20260524/heldout450_step1_grid/grid_summary.md
results/calibration_robustness_20260524/heldout450_step1_grid_select_ku/grid_summary.md
results/calibration_robustness_20260524/s500_variant_grid/grid_summary.md
scripts/run_calibration_robustness_grid.py
```

Heldout450 Step-1 grid:

- Variants: `relevance`, `routed_bec`, `heuristic_routed_bec`.
- Seeds: `13,21,42,87,101`.
- Calibration sizes: `10,25,50,100`.
- With `select_group=overall`, `routed_bec` is selected in `20/20` runs.
- With `select_group=knowledge-update`, `routed_bec` is also selected in `20/20` runs.
- Heldout accuracy is stable around `0.52`, with per-size standard deviation no larger than `0.0075`.

Full S500 paper-facing variant grid:

- Variants: `relevance`, `routed_bec`, `compiler_v2`, `current_best`, `nonoracle_v4`.
- At calibration size `10`, selection flips between `nonoracle_v4` and `routed_bec`.
- From calibration size `25` onward, `nonoracle_v4` is selected in all runs.
- This grid supports calibration stability for the current paper-facing artifact, but the `nonoracle_v4` route-audit caveat still applies.

Bottom line:

Calibration-size sensitivity should be reported honestly. Size `10` is too small for robust route/policy selection; size `25+` is stable in the tested grids.
