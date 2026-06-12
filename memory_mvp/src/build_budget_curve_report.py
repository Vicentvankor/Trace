#!/usr/bin/env python3
"""Build a compact budget-curve report from judged prediction summaries."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any


QUESTION_TYPES = [
    "knowledge-update",
    "multi-session",
    "single-session-assistant",
    "single-session-preference",
    "single-session-user",
    "temporal-reasoning",
]

METHOD_ORDER = {
    "relevance_topk": 0,
    "routed_bec": 1,
    "compiler": 2,
    "compiler_v2": 2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report_csv", required=True, type=Path)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    parser.add_argument("--output_png", type=Path, default=None)
    parser.add_argument("--title", default="Compiler Budget Curve")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse_method(path_text: str, name: str) -> str:
    path = Path(path_text)
    parts = set(path.parts)
    if "relevance_topk" in parts:
        return "relevance_topk"
    if "routed_bec" in parts:
        return "routed_bec"
    if "compiler" in parts:
        return "compiler"
    if "relevance_topk" in name:
        return "relevance_topk"
    if "routed_bec" in name:
        return "routed_bec"
    return "compiler"


def parse_budget(text: str) -> int:
    matches = re.findall(r"_k(\d+)|/k(\d+)/|^k(\d+)_", text)
    flat = [item for group in matches for item in group if item]
    if not flat:
        raise ValueError(f"Could not parse budget from: {text}")
    return int(flat[-1])


def load_summary(path: Path) -> dict[str, float]:
    rows = read_csv(path)
    out: dict[str, float] = {}
    for row in rows:
        group = row["group"]
        out[group] = float(row["judge_accuracy"])
        if group == "overall":
            out["n"] = float(row["n"])
    return out


def fmt(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def build_rows(report_csv: Path) -> list[dict[str, Any]]:
    report_rows = read_csv(report_csv)
    rows: list[dict[str, Any]] = []
    for report_row in report_rows:
        name = report_row["name"]
        predictions_file = report_row["predictions_file"]
        summary_file = Path(report_row["summary_file"])
        summary = load_summary(summary_file)
        method = parse_method(predictions_file, name)
        budget = parse_budget(f"{name} {predictions_file}")
        row: dict[str, Any] = {
            "method": method,
            "budget": budget,
            "n": int(summary.get("n", float(report_row["n"]))),
            "overall": summary.get("overall", float(report_row["judge_accuracy"])),
            "predictions_file": predictions_file,
            "judged_file": report_row["judged_file"],
            "summary_file": str(summary_file),
        }
        for qtype in QUESTION_TYPES:
            row[qtype] = summary.get(qtype, "")
        rows.append(row)
    return sorted(rows, key=lambda r: (int(r["budget"]), METHOD_ORDER.get(str(r["method"]), 99)))


def write_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    fieldnames = [
        "method",
        "budget",
        "n",
        "overall",
        *QUESTION_TYPES,
        "predictions_file",
        "judged_file",
        "summary_file",
    ]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row.get(key, "")) for key in fieldnames})


def pivot(rows: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
    table: dict[int, dict[str, float]] = {}
    for row in rows:
        budget = int(row["budget"])
        method = str(row["method"])
        table.setdefault(budget, {})[method] = float(row["overall"])
    return table


def write_md(rows: list[dict[str, Any]], output_md: Path, title: str) -> None:
    by_budget = pivot(rows)
    lines = [
        f"# {title}",
        "",
        "## Overall Judge Accuracy",
        "",
        "| Budget | Relevance Top-k | Routed BEC | Compiler | Compiler - Relevance | Compiler - Routed |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for budget in sorted(by_budget):
        item = by_budget[budget]
        rel = item.get("relevance_topk")
        bec = item.get("routed_bec")
        comp = item.get("compiler")
        lines.append(
            "| "
            + " | ".join(
                [
                    str(budget),
                    fmt(rel),
                    fmt(bec),
                    fmt(comp),
                    fmt((comp - rel) if comp is not None and rel is not None else ""),
                    fmt((comp - bec) if comp is not None and bec is not None else ""),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## By Type",
            "",
            "| Method | Budget | Overall | Knowledge Update | Multi Session | Single Assistant | Preference | Single User | Temporal |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["method"]),
                    str(row["budget"]),
                    fmt(row["overall"]),
                    fmt(row["knowledge-update"]),
                    fmt(row["multi-session"]),
                    fmt(row["single-session-assistant"]),
                    fmt(row["single-session-preference"]),
                    fmt(row["single-session-user"]),
                    fmt(row["temporal-reasoning"]),
                ]
            )
            + " |"
        )

    lines.extend(["", "## Takeaways", ""])
    for budget in sorted(by_budget):
        item = by_budget[budget]
        rel = item.get("relevance_topk")
        bec = item.get("routed_bec")
        comp = item.get("compiler")
        if comp is not None and rel is not None:
            lines.append(f"- At {budget} tokens, compiler improves over relevance_topk by {comp - rel:.4f}.")
        if comp is not None and bec is not None:
            lines.append(f"- At {budget} tokens, compiler improves over routed_bec by {comp - bec:.4f}.")
    budgets = sorted(by_budget)
    if len(budgets) >= 2:
        first = budgets[0]
        last = budgets[-1]
        comp_first = by_budget[first].get("compiler")
        comp_last = by_budget[last].get("compiler")
        if comp_first is not None and comp_last is not None:
            lines.append(
                f"- Compiler scales from {comp_first:.4f} at {first} tokens to {comp_last:.4f} at {last} tokens."
            )
    if not lines[-1].startswith("-"):
        lines.append("- No complete compiler comparison was available.")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plot(rows: list[dict[str, Any]], output_png: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit("matplotlib is required for --output_png") from exc

    grouped: dict[str, list[tuple[int, float]]] = {}
    for row in rows:
        grouped.setdefault(str(row["method"]), []).append((int(row["budget"]), float(row["overall"])))

    labels = {
        "relevance_topk": "Relevance Top-k",
        "routed_bec": "Routed BEC",
        "compiler": "Compiler",
    }
    plt.figure(figsize=(7.5, 4.5))
    for method in sorted(grouped, key=lambda m: METHOD_ORDER.get(m, 99)):
        pairs = sorted(grouped[method])
        x = [budget for budget, _ in pairs]
        y = [score for _, score in pairs]
        plt.plot(x, y, marker="o", linewidth=2, label=labels.get(method, method))

    plt.xlabel("Token budget")
    plt.ylabel("Semantic judge accuracy")
    plt.title(output_png.stem.replace("_", " ").title())
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=220)


def main() -> None:
    args = parse_args()
    rows = build_rows(args.report_csv)
    write_csv(rows, args.output_csv)
    write_md(rows, args.output_md, args.title)
    if args.output_png:
        write_plot(rows, args.output_png)
        print(f"[saved] png={args.output_png}")
    print(f"[saved] csv={args.output_csv}")
    print(f"[saved] md={args.output_md}")


if __name__ == "__main__":
    main()
