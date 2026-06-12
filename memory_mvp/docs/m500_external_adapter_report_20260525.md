# LongMemEval-M500 External Adapter Report

Date: 2026-05-25

This note records the larger-memory LongMemEval-M500 same-protocol adapter run. The goal is not to claim official reproduction of Mem0, Mem0g, MAGMA, or PRISM, but to test whether the S500 evidence-construction conclusion survives a substantially larger memory pool with stronger retrieval-heavy adapter surfaces.

## Protocol

- Dataset: `data/processed/longmemeval_m_500.jsonl`
- Examples: 500
- Average memory items per query: about 475
- Reader: DeepSeek-v4-Flash through the local `deepseek-chat` alias
- Judge: DeepSeek-v4-Flash
- Adapter budget: 8192 tokens
- RC-TCMC budget: 4096 tokens
- Adapter script: `src/run_external_memory_baselines.py`
- Judged artifacts: `results/external_memory_adapters_m500_20260525/judge/`

## Main Results

| Method | Overall | Ctx Tok. | Knowledge Update | Multi Session | Single Assistant | Single Preference | Single User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive stale raw | 0.1660 | 8216 | 0.0897 | 0.1053 | 0.7500 | 0.0000 | 0.1000 | 0.0977 |
| LLM evidence compiler | 0.1580 | 91 | 0.0897 | 0.1203 | 0.7143 | 0.0000 | 0.1143 | 0.0602 |
| Mem0-style adapter | 0.4520 | 8199 | 0.7308 | 0.2331 | 0.9821 | 0.1333 | 0.7143 | 0.2180 |
| Mem0g-style adapter | 0.4560 | 8200 | 0.6923 | 0.2331 | 0.9643 | 0.2333 | 0.7429 | 0.2256 |
| MAGMA-style adapter | 0.4560 | 8201 | 0.6923 | 0.2331 | 0.9821 | 0.2667 | 0.7286 | 0.2180 |
| PRISM-adapted | 0.4660 | 221 | 0.6923 | 0.2857 | 0.9286 | 0.1333 | 0.6857 | 0.2782 |
| RC-TCMC no-label | 0.3980 | 1488 | 0.6538 | 0.3083 | 0.5536 | 0.3333 | 0.7143 | 0.1203 |

## Interpretation

M500 changes the conclusion relative to S500. RC-TCMC still beats raw retrieval and generic LLM evidence compilation by large margins, but it does not dominate retrieval-heavy memory-system adapters on the larger memory pool.

The strongest M500 adapter is PRISM-adapted at 0.4660 overall. RC-TCMC trails it by -0.0680 with paired-bootstrap 95% CI [-0.1120, -0.0240]. The gap is concentrated in direct single-session assistant recall and temporal reasoning. RC-TCMC remains stronger on preference readout (+0.2000 against PRISM-adapted, CI [0.0333, 0.3667]) and slightly ahead on multi-session questions (+0.0226, CI crosses zero).

This is the right boundary to state in the paper: RC-TCMC is a reader-facing evidence construction method that improves raw and generic compiled contexts, but larger memory pools still reward retrieval-heavy indexing and direct-recall surfaces.

## Pairwise Files

- `results/external_memory_adapters_m500_20260525/pairwise_ci_rc_tcmc_vs_mem0.md`
- `results/external_memory_adapters_m500_20260525/pairwise_ci_rc_tcmc_vs_mem0g.md`
- `results/external_memory_adapters_m500_20260525/pairwise_ci_rc_tcmc_vs_magma.md`
- `results/external_memory_adapters_m500_20260525/pairwise_ci_rc_tcmc_vs_prism.md`
