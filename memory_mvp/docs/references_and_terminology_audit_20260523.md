# References and Terminology Audit

Last updated: 2026-05-23

## Citation Coverage

All citation keys used in `paper/main.tex` are present in `paper/references.bib`.
BibTeX runs without unresolved citation warnings.

Used citation groups:

- Long-context utilization: `liu2024lost`
- Long-horizon benchmarks: `bai2024longbench`, `wu2024longmemeval`, `maharana2024locomo`
- Efficient long-context inference/compression: `xiao2024retrievalattention`, `liu2025reattention`, `activationbeacon2025`
- Agent memory / persistent memory: `park2023generativeagents`, `packer2023memgpt`, `wang2024memoryllm`
- RAG and dense retrieval: `guu2020realm`, `lewis2020rag`, `borgeaud2022retro`, `izacard2023atlas`, `karpukhin2020dpr`, `asai2024selfrag`
- Concurrent structured memory retrieval: `peng2026prism`

## Related Work Boundary

The current paper distinguishes RC-TCMC from nearby work along the following axes:

| Area | Neighboring object | RC-TCMC object |
| --- | --- | --- |
| RAG / adaptive retrieval | retrieved evidence set | task-conditioned compiled evidence object |
| Long-context utilization | reader's ability to use long input | representation passed to the reader |
| Efficient attention / compression | compute/KV/activation cost | semantic memory evidence construction |
| Agent memory | memory storage and management | query-time reader-facing evidence object |
| Memory editing / persistent memory | model-side memory update | external non-parametric evidence construction |
| PRISM | retrieval-side structured memory and compact evidence bundle | reader-side evidence representation after sources are selected |

## Terminology Rules

Use:

- `RC-TCMC`
- `compiled evidence object`
- `reader-facing intermediate representation`
- `task-conditioned evidence compilation`
- `budgeted evidence construction`
- `relevance top-k`
- `raw memory list`

Avoid in final paper text:

- `ours`
- `current_best`
- `compiler_v*`
- `routed_bec`
- `TCMC non-oracle`
- `prompt engineering` except as a reviewer concern
- `pipeline` except as a reviewer concern or negative framing

## Current Status

Main paper terminology has been cleaned so that internal experiment names no longer appear in the main results or appendix narrative.
The remaining acceptable engineering terms are used as implementation details or limitations, for example `heuristic router` in the limitations section.
