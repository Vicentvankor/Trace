# Reproducibility Details for Deployable TRACE

This note records the exact deployable router, route-to-compiler mapping,
prompt surfaces, and decoding parameters used by the paper-facing no-label
TRACE row, the query-conditioned compaction baseline added on 2026-05-24,
the LLM evidence-compiler baseline added on 2026-05-25, the fixed-selection
field ablations, the LLM reranker baseline, and the LongMemEval-M500
larger-memory support evaluation. The later typed temporal-readout integration used in
the current paper is recorded in `docs/v8_temporal_iteration_20260525.md`; it
keeps the no-label routing/evidence-contract setup but replaces supported
temporal reader-only rows with a deterministic event-date operator.

## Scope

- Primary S500 held-out dataset: `data/processed/longmemeval_s500_heldout450_seed13.jsonl`.
- Larger-memory support dataset: `data/processed/longmemeval_m_500.jsonl`.
- Reader-only deployable row: `results/rc_tcmc_iteration_20260525/nonoracle_adaptive_v4_seed13/judged_nonoracle_adaptive_v4_k4096_seed13.jsonl`.
- Final typed temporal-readout S500 row: `results/rc_tcmc_v8_temporal_20260525/full_s500_merged/judged_rc_tcmc_v8_temporal_operator_full_s500.jsonl`.
- Query compaction baseline: `results/compaction_baseline_20260524/query_compaction_judge/judged_query_compaction_k8192.jsonl`.
- LLM evidence-compiler baseline: `results/structured_evidence_baseline_20260525/judge/judged_structured_evidence_compiler_k8192.jsonl`.
- Operation-aware LLM compiler baseline: `results/operation_aware_llm_compiler_v2_20260525/judge/judged_operation_aware_llm_compiler_k8192.jsonl`.
- LLM reranker baseline: `results/llm_reranker_baseline_20260525/judge/judged_llm_reranker_k8192.jsonl`.
- Fixed-selection field ablation table: `results/field_ablation_20260525/field_ablation_table.csv`.
- Strict fixed-selection representation controls: `results/strict_same_selection_controls_v4_20260526/judge/summary_equal_token_extractive.csv`, `results/strict_same_selection_controls_v4_20260526/judge/summary_no_canonical_raw_quotes.csv`, and `results/strict_same_selection_controls_v4_20260526/judge/summary_randomized_field_names.csv`.
- External selected IDs plus TRACE rendering: `results/backend_selected_trace_rendering_20260526/judge/summary_mem0_selected_trace_render_k8192.csv` and `results/backend_selected_trace_rendering_20260526/judge/summary_magma_selected_trace_render_k8192.csv`.
- Typed temporal operator controls over selected evidence: `results/typed_operator_controls_20260526/selected_evidence_operator_control_table.csv`.
- Completed 250-example human-verified audit after model-assisted prelabeling: `results/evaluation_trust_20260524/heldout450_routed_bec_vs_adaptive_stale8192_model_assisted_audit_250.csv`.
- Double-blind two-annotator packets for independent follow-up annotation: `results/evaluation_trust_20260526/double_blind/trace_vs_magma_annotator_1.csv`, `results/evaluation_trust_20260526/double_blind/trace_vs_magma_annotator_2.csv`, `results/evaluation_trust_20260526/double_blind/trace_vs_raw8192_annotator_1.csv`, `results/evaluation_trust_20260526/double_blind/trace_vs_raw8192_annotator_2.csv`, `results/evaluation_trust_20260526/double_blind/trace_vs_operation_aware_llm_annotator_1.csv`, and `results/evaluation_trust_20260526/double_blind/trace_vs_operation_aware_llm_annotator_2.csv`.
- LongMemEval-M500 reader-only diagnostic table: `results/longmemeval_m500_20260525/m500_main_results_table.csv`.
- LongMemEval-M500 final typed temporal-readout table: `results/rc_tcmc_v8_temporal_20260525/full_m500_merged/main_table.csv`.
- Semantic judge: `src/judge_predictions.py`.
- Router source: `src/compose_adaptive_task_router.py::classify_heuristic_v5`.
- Runtime selector/readout source: `src/run_baselines.py`.

The router uses no LongMemEval question-type labels, answer-source ids, held-out
answers, or judge outputs. The current deployable implementation is deterministic and
query-driven; the memory bank is available to the pipeline, but the guard rules
below use the normalized question string only.

## Development / Evaluation Hygiene

- The paper-facing deployable row is a no-label inference artifact: each example
  receives only the question, memory bank, token budget, and calibrated reader
  policy.
- LongMemEval question-type labels, answer-source ids, reference answers, held-out
  answers, and judge decisions are not read by the router, selector, compiler, or
  reader at inference time.
- S500 is the primary controlled held-out protocol. The paper therefore reports
  label-assisted rows only as analysis upper bounds and uses repeated resplits,
  cross-judge checks, a second reader, M500, Mixed Stress, O500, and LoCoMo
  support checks to test whether the main trend survives outside a single
  artifact.
- Every reported number is tied to a saved prediction JSONL and judge JSONL/CSV,
  so later edits to prompts or route guards do not silently change paper numbers.
- The structured LLM evidence-compiler baseline added on 2026-05-25 tests whether
  the gain is explained by asking the same reader model to produce a generic
  support / stale / missing evidence table over the same 8192-token evidence.
- The operation-aware LLM compiler baseline added on 2026-05-25 strengthens that
  test by asking the same reader model to infer the operation and fill
  operation-specific support, suppression, missing-evidence, temporal/order, and
  numeric-computation fields before answering.
- The LLM reranker baseline added on 2026-05-25 tests whether the gain is
  explained by adding an LLM retrieve-rerank-read step while preserving raw
  memory rendering.
- Fixed-selection evidence-field ablations reuse the selected memory IDs from
  the no-label TRACE run and change only the reader-facing fields/readout.
  These ablations test the compiled representation without changing source
  memory IDs.
- The stricter fixed-selection controls added on 2026-05-26 reuse the current
  reader-only TRACE selected memory IDs and test token-capped extractive
  snippets, raw quotes without canonicalized values, and randomized field names.
- External-selector rendering diagnostics added on 2026-05-26 reuse Mem0 and
  MAGMA selected memory IDs, then replace the raw bundle with TRACE rendering.
  These diagnostics test modularity of the transmitted evidence code without
  changing the backend selector.
- The completed 250-example audit is human-verified after model-assisted
  prelabeling; it is used as a judge-reliability audit rather than as a
  double-annotator human study.
- The double-blind audit packets added on 2026-05-26 hide method names, judge
  labels, and judge reasons from the annotator-facing CSVs. Each comparison has
  two independently shuffled annotator files. After annotation,
  `scripts/summarize_double_blind_annotations.py` computes raw agreement,
  Cohen's kappa, Krippendorff's alpha, and disagreement cases.
- The LongMemEval-M500 evaluation is treated as a larger-memory support check,
  not as a replacement for the frozen S500 held-out protocol. It contains 500
  examples and 475 memory items per query on average.

## Exact Deployable Route Guard Order

Input question is normalized by lowercasing and collapsing whitespace. The first
matched guard returns the route.

### 1. Preference / recommendation route

Return `single-session-preference` with reason
`preference/recommendation request pattern` if any pattern matches:

```text
\bcan you (?:suggest|recommend)\b
\bany (?:suggestions|recommendations|tips|advice|ideas)\b
\bdo you have any (?:suggestions|recommendations|tips|advice|ideas)\b
\bwhat should i\b
\bwhat do you think\b
\bwhich one to choose\b
\btrying to decide\b
\bwould complement my\b
\bwhat to (?:serve|buy|choose|look for|watch|bake)\b
\bdo you think it (?:might|would|could)\b
\bcould there be a reason\b
```

### 2. Assistant-recall guard

Return `default` with reason `assistant-recall question pattern` if any pattern
matches:

```text
\bprevious (?:conversation|chat|discussion|game)\b
\bour previous\b
\bfollow up on our previous\b
\blooking back at our previous\b
\bgoing (?:back|through) our previous\b
\bcan you remind me\b
\bi remember you (?:told|mentioned|provided|suggested|recommended)\b
\byou (?:mentioned|recommended|suggested|provided|told me|made)\b
```

### 3. Multi-session aggregation route

Return `multi-session` with reason `aggregation question pattern` if a
high-precision or strong aggregate pattern matches and no temporal-count pattern
matches.

High-precision multi-session patterns:

```text
\bhow many days did i spend\b
\bhow much did i spend on\b
\bhow many .* do i attend in a typical week\b
\bhow many points do i need\b
\bhow many .* subscriptions do i currently have\b
\bhow many .* do i currently (?:have|own)\b
\bhow many .* (?:have i led|am i currently leading|have i led or am currently leading)\b
\bhow many musical instruments do i currently own\b
\bwhich .* did i gain the most\b
\bwhich .* (?:most|highest|largest|lowest|least) .* over the past\b
```

Strong aggregate patterns:

```text
\bhow much total\b
\btotal (?:number|money|amount|cost|distance|hours|days|weeks|months|years|pieces|people|episodes|expenses|spent)\b
\bin total\b
\bcombined\b
\bdifferent (?:types|kinds|doctors|restaurants|places|items|projects|events|museums|cuisines|services|galleries)\b
\bacross\b
\bboth\b
\baverage\b
\bdifference\b
\bcompared to\b
\bpercentage\b
\bhow much more\b
\ball (?:the )?(?:items|projects|trips|events|movies|plants|recipes|expenses|charity events|workshops)\b
\b(?:two|three|four|five) .*(?:destinations|events|trips|orders|stores|films|movies|weekends|months)\b
```

Temporal-count veto patterns:

```text
\bhow many (?:days|weeks|months|years) (?:passed|ago|since|between)\b
\bwhich .* happened\b
\border from first to last\b
```

### 4. Temporal route

Return `temporal-reasoning` with reason `temporal question pattern` if any
pattern matches:

```text
\bhow many (?:days|weeks|months|years) (?:passed|ago|since|between)\b
\bhow many (?:days|weeks|months|years) (?:had passed|did it take)\b
\bwhich .* happened (?:first|last|earlier|later)\b
\bwho did i meet first\b
\bwhich .* did i .* first\b
\border of .* events\b
\border from first to last\b
\bfrom first to last\b
\bbefore\b
\bafter\b
\ba week ago\b
\btwo weeks ago\b
\bthree weeks ago\b
\bfour weeks ago\b
\ba month ago\b
\blast (?:week|month|year|friday|monday|tuesday|wednesday|thursday|saturday|sunday)\b
```

### 5. Knowledge-update / user-fact route

Return `knowledge-update` with reason `personal fact/update query pattern` if a
personal-fact or update pattern matches.

Personal-fact patterns:

```text
^(?:what|where|when|who)\b.*\b(?:i|my|me)\b
^how (?:many|much|long|often)\b.*\b(?:i|my|me)\b
\bdo i (?:have|currently|still|need|own|use|see)\b
\bdid i\b
\bhave i\b
\bam i\b
\bwhere do i\b
\bwhat type of .* did i\b
\bwhat is (?:the name of )?my\b
\bwhat was (?:the name of )?my\b
```

Update patterns:

```text
\bnow\b
\bcurrently\b
\bcurrent\b
\bmost recent\b
\bnew(?:est)?\b
\bsince i started\b
\bsince i began\b
\bhave i completed\b
\bhave i finished\b
\bchanged\b
\bswitch(?:ed)? to\b
\bmoved to\b
```

### 6. Weak aggregation fallback

Return `multi-session` with reason `weak aggregate question pattern` if any
pattern matches:

```text
\bhow many .* (?:last|past|recent|this year|this month|this week)\b
\bwhich .* (?:most|higher|larger|more|older)\b
```

### 7. Default route

If no guard matches, return `default` with reason `no specialized route
pattern`.

## Route-to-selector and Route-to-readout Mapping

For the paper-facing 4096-token deployable row:

| Route | Selector | Compiler / composition mode | Prompt mode |
| --- | --- | --- | --- |
| `knowledge-update` | `select_personal_fact_evidence_token_budget` | `personal_fact_evidence_table` | `strict_answer` |
| `single-session-preference` | `select_preference_session_evidence_adaptive_token_budget` | `preference_profile_composition` | `preference_recommendation_answer` |
| `multi-session` | `select_multi_session_chain_evidence_token_budget` | `multi_session_evidence_chain` | `strict_answer` |
| `temporal-reasoning` | `select_stale_filtered_coverage_token_budget` | `temporal_fact_snippet_table` | `strict_answer` |
| `default` | `select_relevance_token_budget` | `chronological` | `strict_answer` |

Selector defaults:

```text
budget = 4096 memory tokens
alpha = 1.0
beta = 0.2
gamma = 0.8
adaptive_threshold = 0.05
```

The frozen `heuristic_routed_bec_v3_merged` artifact uses the same deployable router for
all examples. Non-temporal examples are inherited from the v2 frozen run because
v2 and v3 share the same non-temporal selector/readout mapping; temporal examples
are replaced with the v3 temporal selector/readout artifact.

## Prompt Surfaces

### Strict answer prompt

```text
You are given a set of past memories and a question.
Answer the question using the memories.
Only answer "INSUFFICIENT" when there is truly no evidence in the memories.
If there is partial or indirect evidence, provide the best supported short answer.
Do not be conservative when evidence exists.

[Memories]
{selected_memories}

[Question]
{question}

Answer with a short final answer only.
```

### Preference recommendation prompt

```text
You are given a compact memory profile and a current question about the user's preferences.
Use the memories to answer the current question, not just to describe the user's profile.

Rules:
1. If the question asks for suggestions, tips, what to serve, what to buy, or what to choose, give a concrete personalized recommendation.
2. Ground the recommendation in the user's remembered preferences, constraints, resources, devices, ingredients, brands, or prior plans.
3. Do not output only a generic preference profile.
4. Only answer "INSUFFICIENT" when there is truly no relevant evidence.

[Memories]
{selected_memories}

[Question]
{question}

Answer with a short personalized recommendation only.
```

### Query compaction prompt

```text
You are compressing retrieved long-term assistant memories for a downstream answer reader.

Question:
{question}

Retrieved memories:
{memories}

Create a compact evidence summary for answering the question.

Rules:
- Use only information explicitly supported by the retrieved memories.
- Preserve concrete values, dates, time anchors, units, names, and source ids when useful.
- If memories contain conflicting old and new values, state which value is newer and which value is stale.
- If the question requires counting, comparison, duration, or aggregation, list the relevant rows before any conclusion.
- If the retrieved memories do not contain enough evidence, say which required evidence is missing.
- Do not add generic advice or outside knowledge.

Return only the compact evidence summary, not a final answer.
```

### Query compaction answer prompt

```text
You are given a compact evidence summary derived from past memories and a question.
Answer the question using only the evidence summary.
Only answer "INSUFFICIENT" when the summary states that required evidence is missing or contains no support.

[Compact Evidence Summary]
{summary}

[Question]
{question}

Answer with a short final answer only.
```

### LLM evidence compiler prompt

```text
You are a strong LLM evidence compiler baseline for long-term assistant memory.

Question:
{question}

Retrieved memories:
{memories}

Use only the retrieved memories. Build a compact structured evidence object and answer the question.

Return exactly these sections:
[SUPPORT]
- List only memories that directly support the answer. Include concrete values, dates, units, names, and source ids when useful.

[STALE_OR_CONFLICTING]
- List older, superseded, conflicting, duplicate, or topical-but-non-answering memories. If none, write "none".

[MISSING]
- State any required evidence that is missing. If enough evidence is present, write "none".

[REASONING]
- One concise sentence explaining how the support determines the answer.

FINAL_ANSWER: <short final answer or INSUFFICIENT>

Do not use outside knowledge. Do not answer from stale or conflicting memories unless the support resolves the conflict.
```

### Operation-aware LLM compiler prompt

The operation-aware compiler uses the same 8192-token adaptive stale-filtered
evidence as the generic LLM evidence compiler, but asks the same model to first
choose one of the memory operations and then fill operation-specific fields:
required slots, support, suppression, missing evidence, and temporal or numeric
tool-like computation. The prompt also instructs the model not to choose
`insufficient-evidence` merely because evidence is noisy or incomplete.

Artifact paths:

```text
predictions = results/operation_aware_llm_compiler_v2_20260525/pred/predictions_operation_aware_llm_compiler_k8192.jsonl
judged = results/operation_aware_llm_compiler_v2_20260525/judge/judged_operation_aware_llm_compiler_k8192.jsonl
main table = results/operation_aware_llm_compiler_v2_20260525/main_table.csv
```

### Semantic judge prompt

```text
You are evaluating an answer to a LongMemEval question.

Question type: {question_type}
Question: {question}
Gold answer: {gold}
Predicted answer: {prediction}

Decide whether the predicted answer should be counted as correct.

Guidelines:
- Judge semantic correctness, not exact wording.
- Ignore articles, punctuation, capitalization, and harmless extra words.
- For numeric duration answers, accept equivalent short forms and off-by-one inclusive counting variants if the gold answer explicitly allows them.
- For knowledge-update questions, count correct if the updated/current answer is present, even if extra stale context is mentioned.
- If the prediction says INSUFFICIENT but the gold answer is not INSUFFICIENT, mark incorrect.
- If the gold answer is INSUFFICIENT, mark correct only when the prediction clearly refuses or says insufficient information.

Return JSON only:
{"label": "correct" or "incorrect", "reason": "short reason"}
```

## Decoding and Execution Parameters

Paper-facing no-label TRACE generation:

```text
model = deepseek-chat
temperature = 0.0
max_output_tokens = 32
budget_mode = token
budget = 4096
request_retries = 4 for original frozen rows unless noted by run artifact
request_retry_base = 0.8 for original frozen rows unless noted by run artifact
```

Query compaction baseline generation:

```text
model = deepseek-chat
selector = select_adaptive_stale_filtered_relevance_token_budget
budget_mode = token
budget = 8192
summary temperature = 0.0
summary max_tokens = 700
answer temperature = 0.0
answer max_output_tokens = 64
request_retries = 5
request_retry_base = 1.0
```

LLM evidence-compiler baseline generation:

```text
model = deepseek-chat
selector = select_adaptive_stale_filtered_relevance_token_budget
budget_mode = token
budget = 8192
temperature = 0.0
max_output_tokens = 900
request_retries = 4
request_retry_base = 0.8
```

Operation-aware LLM compiler baseline generation:

```text
model = deepseek-chat
selector = select_adaptive_stale_filtered_relevance_token_budget
budget_mode = token
budget = 8192
temperature = 0.0
max_output_tokens = 1200
request_retries = 5
request_retry_base = 1.0
```

LLM reranker baseline generation:

```text
model = deepseek-chat
candidate selector = select_adaptive_stale_filtered_relevance_token_budget
candidate budget = max(2 * final_budget, final_budget + 2048)
final raw-context budget = 8192
reranker temperature = 0.0
reranker max_tokens = 350
answer temperature = 0.0
answer max_output_tokens = 64
request_retries = 4
request_retry_base = 0.8
```

Semantic judging:

```text
primary judge = deepseek-v4-flash
temperature = 0.0
max_output_tokens = 80
thinking = disabled
request_retries = 5
request_retry_base = 1.0

secondary judge = qwen3.5-flash
temperature = 0.0
max_output_tokens = 80
thinking = disabled
```

## Non-raw LLM Rewriting Results

The non-raw baselines use the same selected 8192-token evidence as the strongest
adaptive stale raw baseline. Query compaction compresses it to an average 110.88
rendered-memory tokens and then answers from that summary. The generic LLM
evidence compiler asks the same reader model to emit support, stale/conflicting
evidence, missing evidence, reasoning, and a final answer in one structured
response. The operation-aware LLM compiler additionally asks the model to infer
the memory operation and fill operation-specific fields before answering.

| Method | Budget | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive stale raw | 8192 | 0.3044 | 0.4714 | 0.1667 | 0.9000 | 0.0000 | 0.3810 | 0.1250 |
| LLM reranker | 8192 | 0.3756 | 0.5429 | 0.2417 | 0.9200 | 0.0741 | 0.4762 | 0.2000 |
| query compaction | 8192 | 0.2756 | 0.4000 | 0.1583 | 0.8600 | 0.0000 | 0.3175 | 0.1167 |
| LLM evidence compiler | 8192 | 0.3289 | 0.4857 | 0.1917 | 0.9200 | 0.0370 | 0.4286 | 0.1417 |
| operation-aware LLM compiler | 8192 | 0.3244 | 0.4857 | 0.1917 | 0.9200 | 0.0370 | 0.4127 | 0.1333 |
| no-label TRACE, reader-only fixed branch | 4096 | 0.5200 | 0.8000 | 0.3667 | 0.9000 | 0.3333 | 0.8571 | 0.2167 |
| final TRACE, typed temporal readout | 4096 | 0.6556 | 0.7571 | 0.6500 | 0.8600 | 0.4074 | 0.8730 | 0.4583 |

Pairwise no-label TRACE versus LLM reranker: TRACE wins 88 examples,
LLM reranker wins 23, both are correct on 146, and both are wrong on 193.

Pairwise no-label TRACE versus query compaction: TRACE wins 123 examples, compaction
wins 13, both are correct on 111, and both are wrong on 203.

Pairwise no-label TRACE versus the LLM evidence compiler: TRACE wins 105 examples,
the LLM evidence compiler wins 19, both are correct on 129, and both are wrong
on 197.

Pairwise final TRACE with typed temporal readout versus the operation-aware
LLM compiler: TRACE wins 167 examples, the operation-aware compiler wins 18,
both are correct on 128, and both are wrong on 137; paired-bootstrap delta is
+0.3311 with 95% CI [0.2800, 0.3822].

## Fixed-selection Evidence-field Ablation

Artifact paths:

```text
script = src/run_evidence_field_ablation.py
source selected IDs = results/nonoracle_improvement_20260524/heuristic_routed_bec_v3_merged/judged_heuristic_routed_bec_v3_merged_k4096.jsonl
table = results/field_ablation_20260525/field_ablation_table.csv
```

All rows reuse the selected memory IDs from the no-label TRACE run and change
only the rendered evidence fields or readout policy.

| Variant | Overall | Delta | KU | MS | Assistant | Preference | User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full compiled object | 0.5200 | +0.0000 | 0.8000 | 0.3667 | 0.9000 | 0.3333 | 0.8571 | 0.2167 |
| support only | 0.4422 | -0.0778 | 0.6857 | 0.3000 | 0.8600 | 0.1111 | 0.8095 | 0.1500 |
| no suppression field | 0.4800 | -0.0400 | 0.7429 | 0.3167 | 0.9000 | 0.2963 | 0.8571 | 0.1583 |
| no missing-evidence field | 0.5089 | -0.0111 | 0.7000 | 0.3917 | 0.9200 | 0.2963 | 0.8571 | 0.2083 |
| no time/order cues | 0.4667 | -0.0533 | 0.6571 | 0.3417 | 0.8600 | 0.2963 | 0.8571 | 0.1500 |
| no reader calibration | 0.4800 | -0.0400 | 0.7429 | 0.3417 | 0.8800 | 0.2222 | 0.8571 | 0.1583 |

Interpretation: support-only rendering is not enough; suppression, ordering, and
reader calibration each contribute measurable accuracy on the fixed selected
IDs. Missing-evidence fields have smaller effect on S500 and should not be
overclaimed as a dominant factor on this benchmark.

## LongMemEval-M500 Larger-memory Diagnostic

Dataset creation:

```bash
python src/prepare_longmemeval.py --input_json data/benchmarks/longmemeval/longmemeval_m_cleaned.json --output_jsonl data/processed/longmemeval_m_500.jsonl --max_samples 0 --sort_by_date
```

Dataset statistics:

```text
n = 500
avg memory items per query = 475.31
max memory items per query = 490
question types = knowledge-update 78, multi-session 133, single-session-assistant 56, single-session-preference 30, single-session-user 70, temporal-reasoning 133
```

Main artifacts:

```text
raw predictions = results/longmemeval_m500_20260525/raw/predictions_adaptive_stale_filtered_relevance_k8192.jsonl
structured predictions = results/longmemeval_m500_20260525/structured/predictions_structured_evidence_compiler_k8192.jsonl
TRACE predictions = results/longmemeval_m500_20260525/rc_tcmc/predictions_heuristic_routed_bec_v3_k4096.jsonl
judged files = results/longmemeval_m500_20260525/judge/
main table = results/longmemeval_m500_20260525/m500_main_results_table.csv
pairwise raw = results/longmemeval_m500_20260525/pairwise_rc_tcmc_vs_raw.csv
pairwise structured = results/longmemeval_m500_20260525/pairwise_rc_tcmc_vs_structured.csv
```

| Method | Budget | Overall | KU | MS | Assistant | Preference | User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive stale raw | 8192 | 0.1660 | 0.0897 | 0.1053 | 0.7500 | 0.0000 | 0.1000 | 0.0977 |
| LLM evidence compiler | 8192 | 0.1580 | 0.0897 | 0.1203 | 0.7143 | 0.0000 | 0.1143 | 0.0602 |
| no-label TRACE | 4096 | 0.3980 | 0.6538 | 0.3083 | 0.5536 | 0.3333 | 0.7143 | 0.1203 |

Pairwise TRACE versus raw: TRACE wins 136 examples, raw wins 20, both are
correct on 63, and both are wrong on 281.

Pairwise TRACE versus the LLM evidence compiler: TRACE wins 137 examples,
the LLM evidence compiler wins 17, both are correct on 62, and both are wrong on
284.
