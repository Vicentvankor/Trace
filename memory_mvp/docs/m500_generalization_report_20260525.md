# LongMemEval-M500 Generalization Report

This report upgrades the M500 diagnostic from a single overall number to a
paired statistical check over the frozen judged artifacts.

Dataset:

- `data/processed/longmemeval_m_500.jsonl`
- 500 examples from the medium-memory split
- 475 memory items per query on average, versus 48 for the S500 processed split

Frozen judged artifacts:

- RC-TCMC no-label: `results/longmemeval_m500_20260525/judge/judged_heuristic_routed_bec_v3_k4096.jsonl`
- Raw 8192: `results/longmemeval_m500_20260525/judge/judged_adaptive_stale_filtered_relevance_k8192.jsonl`
- LLM evidence compiler 8192: `results/longmemeval_m500_20260525/judge/judged_structured_evidence_compiler_k8192.jsonl`

Main result:

- RC-TCMC: 0.3980 overall, 1564 average input tokens
- Raw 8192: 0.1660 overall, 8290 average input tokens
- LLM evidence compiler 8192: 0.1580 overall, 8354 average input tokens

Paired bootstrap:

- RC-TCMC vs raw 8192: +0.2320, 95% CI [0.1860, 0.2760], wins/losses 136/20
- RC-TCMC vs LLM compiler 8192: +0.2400, 95% CI [0.1960, 0.2840], wins/losses 137/17

Boundary:

- RC-TCMC is worse on direct single-session assistant recall: -0.1964 versus raw
  8192 and -0.1607 versus LLM compiler 8192.
- Temporal remains weak: +0.0226 versus raw with CI crossing zero, and +0.0602
  versus LLM compiler with positive CI.
- The robust gains are update, user facts, preference readout, and multi-session
  evidence construction.

Generated reports:

- `results/longmemeval_m500_20260525/pairwise_ci_rc_tcmc_vs_raw.md`
- `results/longmemeval_m500_20260525/pairwise_ci_rc_tcmc_vs_structured.md`
