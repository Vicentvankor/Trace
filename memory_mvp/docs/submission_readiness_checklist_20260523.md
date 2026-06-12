# Submission Readiness Checklist

Last updated: 2026-05-23

目标：把当前 RC-TCMC 论文从“实验结果可用”推进到“可投 ICML / ICLR / NeurIPS 主会的完整 submission package”。

## 当前判断

当前状态：主会投稿雏形已经成立，但还不是高分形态。

最强资产：

- 清晰 thesis：long context is not memory; memory must be compiled into reader-usable evidence under budget.
- 明确方法对象：compiled evidence object `E_z`。
- 主实验闭环：LongMemEval-S500 calibration-to-heldout，两个 reader，bootstrap CI。
- 强防御实验：same-selection rendering control。
- 关键边界说清楚：preference、temporal、LoCoMo multi-hop 仍未解决。

最大风险：

- Reviewer 把方法看成 heuristic RAG / prompt engineering。
- PRISM 等同期工作让贡献边界显得不够独立。
- 图表和 supplement 如果像实验记录，会削弱主会观感。

## Main Paper

| Item | Status | Notes |
| --- | --- | --- |
| Core claim | Ready | 主线已经稳定：memory as reader-facing intermediate representation。 |
| Abstract | Ready | 包含主结果、same-selection、CI 和边界。 |
| Introduction | Mostly ready | 已经强调 compiled evidence object；还可继续压缩口号式表述。 |
| Method | Mostly ready | 已从 pipeline 改成 evidence-object interface；仍需最终通读防止工程词残留。 |
| Related Work | Ready for current draft | 已区分 RAG、long-context、agent memory、persistent memory、PRISM；citation key 覆盖已审计。 |
| Experiments | Mostly ready | 每个实验已对应 reviewer-facing question。 |
| Limitations | Ready | 边界足够主动，不夸大。 |
| Page budget | Ready for current draft | `main.pdf` 已确认 8 页。 |

## Figures and Tables

| Slot | Artifact | Status | Action |
| --- | --- | --- | --- |
| Figure 1 method overview | `paper/figures/rc_tcmc_overview_case_guided_final.pdf` | Draft-ready | 最终最好矢量化重画，当前可用于论文 draft。 |
| Figure 2 budget curve | `paper/figures/rc_tcmc_budget_curve.pdf` | Ready | 已统一为 paper/figures 路径和 teal/gray 风格。 |
| Figure 3 ablation | `paper/figures/rc_tcmc_ablation_waterfall.pdf` | Ready | 已统一 palette，避免红色 warning 风格。 |
| Figure 4 case panel | `paper/figures/rc_tcmc_showcase_panel.pdf` | Ready for appendix/main analysis | 已改为灰/teal/amber 体系。 |
| Main result table | `results/paper_freeze_20260521/final_main_table.csv` | Ready | 主文已有。 |
| Same-selection table | main text | Ready | 这是防御 prompt/RAG 质疑的核心表。 |
| Judge audit table | supplement/main appendix | Ready | 明确不是 full human evaluation。 |

## Supplement / Appendix

| Item | Status | Notes |
| --- | --- | --- |
| Formal supplement TeX | Ready | `paper/supplement.tex` 已创建并可编译。 |
| Evidence schema table | Ready | 把方法对象正式化。 |
| Split and artifact table | Ready | 避免 reviewer 质疑 protocol 不清楚。 |
| Case studies | Ready | 聚焦 update、count、multi-session、preference boundary。 |
| Reviewer-risk table | Ready | 覆盖 prompt engineering、RAG、PRISM、judge、calibration、benchmark specificity。 |
| Reproducibility notes | Ready | 指向 freeze artifacts 和重建命令。 |
| Layout polish | Mostly ready | 表格已做 ragged-right 处理；supplement 已压到 4 页，仍建议最终人工逐页检查。 |

## Reproducibility

| Item | Status | Notes |
| --- | --- | --- |
| Frozen splits | Ready | calibration-50 / heldout-450 已固定。 |
| Frozen results | Ready | `results/paper_freeze_20260521/`。 |
| Judge audit | Ready | 99/100 agreement for both RC-TCMC and baseline。 |
| Build commands | Ready | 已写入 supplement 和 reproducibility doc。 |
| API keys | Safe | 从环境变量读取，不写入 artifacts。 |
| Code cleanup | Partially ready | 已新增 `REPRODUCTION.md`，但最终 release 仍需要单独整理 minimal reproduction tree。 |

## Claim Boundaries

必须坚持的 claim：

- RC-TCMC improves reader-usable evidence construction under budget.
- Compiled evidence can beat deeper raw relevance retrieval.
- Same selected memory IDs become more useful when rendered as evidence object.
- Reader calibration is necessary because plausible specialist routes can regress.

不要声称：

- Broad SOTA across all memory benchmarks.
- LoCoMo multi-hop is solved.
- Longer context always hurts.
- The current heuristic router is the final routing mechanism.
- Semantic judge audit replaces large-scale human evaluation.

## Remaining Work Before a Serious Submission Draft

1. 最终人工检查 `main.pdf` 和 `supplement.pdf` 排版。
2. 把 Figure 1 重画成真正可编辑矢量图，避免 image-generated artifact。
3. 做最后一次人工 bibliography pass，必要时补 DOI/OpenReview/arXiv URL。
4. 整理最小复现实验脚本，把当前 `REPRODUCTION.md` 变成一键 smoke test。
5. 准备 artifact release tree，避免代码仓库像实验沙盒。
