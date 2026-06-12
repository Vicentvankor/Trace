from __future__ import annotations

import argparse
import csv
from pathlib import Path


SLICE_NAMES = {
    "knowledge-update": "Knowledge update / 知识更新",
    "multi-session": "Multi-session / 多会话聚合",
    "single-session-assistant": "Assistant fact / 助手事实",
    "single-session-preference": "Preference / 偏好记忆",
    "single-session-user": "User fact / 用户事实",
    "temporal-reasoning": "Temporal reasoning / 时间推理",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument("--output_md", required=True)
    parser.add_argument("--result_root", default="results/overnight_20260522_reader_calibrated")
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f4(value: str | float) -> str:
    return f"{float(value):.4f}"


def row_map(rows: list[dict[str, str]]) -> dict[tuple[str, int, str], dict[str, str]]:
    return {(r["model"], int(r["budget"]), r["method"]): r for r in rows}


def bootstrap_row(result_root: Path, model: str, budget: int, group: str) -> dict[str, str] | None:
    model_dir = "qwen_heldout450" if model == "qwen3.5-flash" else "deepseek_heldout450"
    path = result_root / model_dir / f"bootstrap_ci_{group}_k{budget}.csv"
    if not path.exists():
        return None
    rows = load_csv(path)
    return rows[0] if rows else None


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary_csv)
    result_root = Path(args.result_root)
    rows = [r for r in load_csv(summary_path) if r.get("status") == "done"]
    rows_by_key = row_map(rows)
    models = sorted({r["model"] for r in rows})
    budgets = sorted({int(r["budget"]) for r in rows})

    lines: list[str] = [
        "# Reader-Calibrated Overnight Report",
        "",
        "## 一句话结论",
        "",
        "RC-TCMC 的主要优势不是把更多 memory 塞进 prompt，而是把 memory 编译成 reader 能使用的任务证据；在两个 reader 上，2048-token RC-TCMC 已经超过 8192-token relevance top-k。",
        "",
        "## 主预算曲线",
        "",
        "| Reader | Budget | Relevance top-k | RC-TCMC | Delta |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for model in models:
        for budget in budgets:
            rel = rows_by_key[(model, budget, "relevance_topk")]
            tcmc = rows_by_key[(model, budget, "tcmc")]
            delta = float(tcmc["overall"]) - float(rel["overall"])
            lines.append(
                f"| {model} | {budget} | {f4(rel['overall'])} | {f4(tcmc['overall'])} | {delta:+.4f} |"
            )

    lines.extend(
        [
            "",
            "## 预算效率",
            "",
            "| Reader | RC-TCMC@2048 | Relevance@8192 | Margin |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for model in models:
        t2048 = rows_by_key[(model, 2048, "tcmc")]
        r8192 = rows_by_key[(model, 8192, "relevance_topk")]
        margin = float(t2048["overall"]) - float(r8192["overall"])
        lines.append(f"| {model} | {f4(t2048['overall'])} | {f4(r8192['overall'])} | {margin:+.4f} |")

    lines.extend(
        [
            "",
            "## 4096-token 主结果",
            "",
            "| Reader | Method | Overall | KU | MS | Assistant | Preference | User | Temporal |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for model in models:
        for method in ("relevance_topk", "tcmc"):
            r = rows_by_key[(model, 4096, method)]
            label = "RC-TCMC" if method == "tcmc" else "Relevance top-k"
            lines.append(
                "| "
                + " | ".join(
                    [
                        model,
                        label,
                        f4(r["overall"]),
                        f4(r["knowledge-update"]),
                        f4(r["multi-session"]),
                        f4(r["single-session-assistant"]),
                        f4(r["single-session-preference"]),
                        f4(r["single-session-user"]),
                        f4(r["temporal-reasoning"]),
                    ]
                )
                + " |"
            )

    lines.extend(
        [
            "",
            "## Bootstrap CI 摘要",
            "",
            "| Reader | Budget | Slice | Delta | 95% CI | Wins/Losses |",
            "| --- | ---: | --- | ---: | --- | ---: |",
        ]
    )
    for model in models:
        for budget in (1024, 2048, 8192):
            for group in ("overall", "knowledge-update", "multi-session", "temporal-reasoning"):
                br = bootstrap_row(result_root, model, budget, group)
                if not br:
                    continue
                name = "Overall / 总体" if group == "overall" else SLICE_NAMES.get(group, group)
                lines.append(
                    f"| {model} | {budget} | {name} | {float(br['diff_a_minus_b']):+.4f} | "
                    f"[{float(br['diff_ci_low']):.4f}, {float(br['diff_ci_high']):.4f}] | "
                    f"{br['a_wins']}/{br['b_wins']} |"
                )

    lines.extend(
        [
            "",
            "## 目前最重要的发现",
            "",
            "1. `Selection quality / 选择质量` 已经升级为 `Evidence compilation / 证据编译`：单纯 relevance 增加预算会提升，但远不如 TCMC 把记忆组织成 task-conditioned evidence。",
            "2. `More context / 更多上下文` 不是单调收益：Qwen RC-TCMC 从 4096 到 8192 基本不涨，DeepSeek 从 4096 到 8192 还略降。",
            "3. `Cross-reader robustness / 跨读者稳健性` 初步成立：Qwen3.5-Flash 和 DeepSeek-Chat 都有大幅正提升，且 bootstrap CI 远离 0。",
            "4. `Preference memory / 偏好记忆` 仍是短板：当前 compact profile schema 对 preference slice 支撑不足，尤其 Qwen 几乎没有提升。",
            "5. `Temporal reasoning / 时间推理` 有稳定提升但绝对分数仍低，是下一阶段最值得补 operator/schema 的方向。",
            "",
            "## 下一步建议",
            "",
            "1. 短线：把这份 overnight 结果作为当前主表冻结，优先补 qualitative case study，展示 relevance@8192 失败而 RC-TCMC@2048/4096 成功的样本。",
            "2. 短线：专门诊断 preference slice，判断是 schema 缺失、reader 不会读 profile，还是 judge/答案形式问题。",
            "3. 长线：把方法命名稳定为 RC-TCMC，并把贡献从 memory selection 扩展为 reader-calibrated evidence compilation under budget。",
            "4. 长线：下一轮实验不要盲目加模型，应该优先补 ablation：router、coverage selector、compiler schema、specialist operators、reader calibration 各自贡献。",
        ]
    )

    out = Path(args.output_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
