from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError as e:
    raise SystemExit("matplotlib is required. Install with: pip install -r requirements.txt") from e


METHOD_LABELS = {
    "recency_topk": "Recency",
    "relevance_topk": "Relevance Top-k",
    "ours_coverage": "Ours-Coverage",
}

METHOD_STYLES = {
    "recency_topk": {"marker": "s", "color": "#777777", "linestyle": "--"},
    "relevance_topk": {"marker": "o", "color": "#1f77b4", "linestyle": "-"},
    "ours_coverage": {"marker": "D", "color": "#d62728", "linestyle": "-"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_csv", nargs="+", required=True)
    parser.add_argument("--metric", required=True, choices=["judge_accuracy", "evidence_recall", "em", "f1"])
    parser.add_argument("--output_png", required=True)
    parser.add_argument("--title", default="")
    parser.add_argument("--methods", nargs="+", default=["recency_topk", "relevance_topk", "ours_coverage"])
    parser.add_argument("--paper_style", action="store_true")
    return parser.parse_args()


def load_rows(paths: List[str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path_str in paths:
        path = Path(path_str)
        with path.open("r", encoding="utf-8", newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def metric_value(row: Dict[str, str], metric: str) -> float | None:
    value = row.get(metric, "")
    if value == "":
        return None
    return float(value)


def main() -> None:
    args = parse_args()
    rows = load_rows(args.metrics_csv)
    grouped: Dict[str, List[tuple[int, float]]] = {}
    for row in rows:
        method = row.get("method", "")
        if method not in args.methods:
            continue
        value = metric_value(row, args.metric)
        if value is None:
            continue
        grouped.setdefault(method, []).append((int(row["budget"]), value))

    if args.paper_style:
        plt.rcParams.update(
            {
                "font.size": 12,
                "axes.labelsize": 13,
                "legend.fontsize": 11,
                "xtick.labelsize": 11,
                "ytick.labelsize": 11,
                "axes.spines.top": False,
                "axes.spines.right": False,
            }
        )

    plt.figure(figsize=(6.2, 4.0) if args.paper_style else (7.2, 4.6))
    for method in args.methods:
        pairs = sorted(grouped.get(method, []))
        if not pairs:
            continue
        x = [p[0] for p in pairs]
        y = [p[1] for p in pairs]
        style = METHOD_STYLES.get(method, {})
        plt.plot(
            x,
            y,
            marker=style.get("marker", "o"),
            color=style.get("color"),
            linestyle=style.get("linestyle", "-"),
            linewidth=2.4,
            markersize=6.5,
            label=METHOD_LABELS.get(method, method),
        )

    plt.xlabel("Memory Budget (number of sessions)")
    ylabel = {
        "judge_accuracy": "Judge Accuracy",
        "evidence_recall": "Evidence Recall",
        "em": "Exact Match",
        "f1": "F1",
    }[args.metric]
    plt.ylabel(ylabel)
    plt.ylim(0, 1.02)
    plt.xticks(sorted({int(r["budget"]) for r in rows if r.get("budget", "").isdigit()}))
    plt.grid(True, axis="y", alpha=0.25)
    plt.legend(frameon=False)
    if args.title and not args.paper_style:
        plt.title(args.title)
    out = Path(args.output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=240)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
