# LongMemEval-O500 Oracle-Source Diagnostic

Date: 2026-05-25

This note records the LongMemEval-O500 oracle-source diagnostic. O500 contains only answer-source sessions, so it is not a deployable retrieval benchmark. The purpose is to isolate what happens when source recall is already nearly saturated and the remaining difference is mostly reader-facing surface/readout.

## Protocol

- Dataset: `data/processed/longmemeval_o_500.jsonl`
- Examples: 500
- Reader: DeepSeek-v4-Flash through the local `deepseek-chat` alias
- Judge: DeepSeek-v4-Flash
- Raw/compiler/adapter budget: 8192 tokens
- RC-TCMC budget: 4096 tokens
- Raw/compiler/RC artifacts: `results/longmemeval_o500_20260525/`
- External adapter artifacts: `results/external_memory_adapters_o500_20260525/`

## Main Results

| Method | Overall | Ctx Tok. | Evidence Recall | Knowledge Update | Multi Session | Single Assistant | Single Preference | Single User | Temporal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw 8192 | 0.5980 | 4018 | 0.9781 | 0.7436 | 0.4812 | 0.9643 | 0.3333 | 0.9429 | 0.3534 |
| LLM evidence compiler | 0.5340 | 46 | 0.9781 | 0.7949 | 0.3383 | 0.9821 | 0.2333 | 0.9000 | 0.2632 |
| Mem0-style adapter | 0.5960 | 4025 | 0.9781 | 0.7436 | 0.4737 | 0.9643 | 0.3333 | 0.9429 | 0.3534 |
| Mem0g-style adapter | 0.5960 | 4025 | 0.9781 | 0.7436 | 0.4737 | 0.9643 | 0.3333 | 0.9429 | 0.3534 |
| MAGMA-style adapter | 0.5980 | 4025 | 0.9781 | 0.7436 | 0.4737 | 0.9821 | 0.3333 | 0.9429 | 0.3534 |
| PRISM-adapted | 0.6580 | 169 | 0.9781 | 0.8077 | 0.6541 | 0.9821 | 0.3333 | 0.8857 | 0.3910 |
| RC-TCMC no-label | 0.5940 | 964 | 0.9011 | 0.7564 | 0.4361 | 0.9643 | 0.7333 | 0.9571 | 0.2782 |

## Interpretation

O500 should be written as a boundary diagnostic, not as a main positive result. Raw answer-source prompting and RC-TCMC are statistically tied overall: RC-TCMC versus raw is -0.0040 with paired-bootstrap 95% CI [-0.0440, 0.0380]. This means that once answer-source memories have already been isolated, RC-TCMC does not dominate raw context overall.

PRISM-adapted is strongest overall on O500 at 0.6580. RC-TCMC trails PRISM-adapted by -0.0640 with paired-bootstrap 95% CI [-0.1100, -0.0160]. The gap is concentrated in multi-session readout and temporal reasoning. RC-TCMC remains stronger on preference readout (+0.4000 against PRISM-adapted, CI [0.1667, 0.6333]) and user-memory readout (+0.0714, CI [0.0000, 0.1571]).

This sharpens the paper's boundary claim: RC-TCMC's main value is in noisy long-memory settings where the system must select, suppress, order, and render evidence for a reader. When oracle source selection has already removed most retrieval ambiguity, compact structured readout can be enough, and temporal/multi-session reasoning remains a readout bottleneck.

## Pairwise Files

- `results/longmemeval_o500_20260525/pairwise_rc_vs_raw.md`
- `results/longmemeval_o500_20260525/pairwise_rc_vs_llm_compiler.md`
- `results/external_memory_adapters_o500_20260525/pairwise_rc_vs_prism.md`
