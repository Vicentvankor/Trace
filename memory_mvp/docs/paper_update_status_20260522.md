# Paper Update Status

Date: 2026-05-22

This note records the update corresponding to the six requested gaps.

## 1. Main paper now includes latest frozen results

Updated:

```text
paper/main.tex
paper/main.pdf
```

The paper now includes:

- S500 calibration-to-heldout main table;
- Qwen3.5-Flash and DeepSeek-Chat results;
- 1024/2048/4096/8192 budget curve;
- statement that RC-TCMC@2048 beats relevance@8192 for both readers.

## 2. Ablation is now a formal result

The previous supporting table was rewritten into a component ablation table:

```text
relevance -> budgeted evidence coverage -> compiler -> TCMC
```

Main numbers:

| Dataset | relevance | BEC | compiler | TCMC |
| --- | ---: | ---: | ---: | ---: |
| LongMemEval-S500 | 0.1920 | 0.5380 | 0.5680 | 0.6240 |
| Mixed Stress | 0.1218 | 0.4744 | 0.5833 | 0.6603 |

Key narrative:

> The largest gain comes from converting relevance retrieval into compact evidence coverage; task-conditioned compilation and routing then add further gains.

## 3. Human judge validation is now in appendix

Added appendix table:

| Metric | Value |
| --- | ---: |
| TCMC judge-audit agreement | 99/100 |
| Baseline judge-audit agreement | 99/100 |
| TCMC audit accuracy | 52/100 |
| Baseline audit accuracy | 46/100 |

Paper wording is conservative:

> This is a judge reliability sanity check, not a replacement for full human evaluation.

## 4. LoCoMo is positioned as supporting evidence

The LoCoMo section now explicitly says:

- temporal slice improves strongly;
- overall gain is supporting, not the main claim;
- multi-hop does not improve, so relation-level reasoning remains a boundary.

This avoids overclaiming.

## 5. Preference recommendation operator is positioned correctly

The paper now reports the preference prompt as a diagnostic extension:

- Qwen preference clean split: 0.1111 -> 0.4074;
- DeepSeek preference clean split: 0.3704 -> 0.4815, but CI crosses zero.

It is not used as a frozen main result.

This is paper-safe because the operator came after failure inspection.

## 6. Related work and limitations are stronger

Added:

- RAG comparison paragraph;
- clearer limitation that preference recommendation is post-hoc diagnostic;
- clearer limitation that temporal and multi-hop reasoning still require stronger readout.

## Compile status

Command:

```text
PATH=<TinyTeX>/bin/universal-darwin:$PATH latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Status:

```text
success
```

Output:

```text
paper/main.pdf
```

Known formatting issues:

- two small overfull table warnings remain;
- no blocking LaTeX errors.

## Remaining highest-priority work

1. Tighten writing for clarity and reduce page pressure.
2. Add one compact qualitative case table or appendix excerpt.
3. Produce a reviewer attack checklist.
4. Decide whether to run a third cheap reader at 4096 only.
5. Formalize mixed-stress construction in appendix.
