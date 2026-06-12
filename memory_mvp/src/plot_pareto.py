from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError as e:
    raise SystemExit("matplotlib is required. Install with: pip install -r requirements.txt") from e


LABELS = {
    "relevance_topk": "Relevance Top-k",
    "ours_coverage": "Ours-Coverage",
    "ours_adaptive": "Ours-Adaptive",
}

STYLES = {
    "relevance_topk": {"marker": "o", "color": "#1f77b4"},
    "ours_coverage": {"marker": "D", "color": "#d62728"},
    "ours_adaptive": {"marker": "P", "color": "#2ca02c"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_csv", required=True)
    parser.add_argument("--output_png", required=True)
    parser.add_argument("--x_metric", default="avg_input_tokens")
    parser.add_argument("--y_metric", default="judge_accuracy")
    parser.add_argument("--paper_style", action="store_true")
    return parser.parse_args()


def load_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def point_label(row: Dict[str, str]) -> str:
    method = row.get("method", "")
    if method == "ours_adaptive":
        return f"t={row.get('threshold')}"
    budget = row.get("budget", "")
    return f"k={budget}"


def main() -> None:
    args = parse_args()
    rows = [
        row
        for row in load_rows(Path(args.metrics_csv))
        if row.get(args.x_metric, "") and row.get(args.y_metric, "")
    ]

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

    fig, ax = plt.subplots(figsize=(6.4, 4.2) if args.paper_style else (7.2, 4.8))
    for method in ["relevance_topk", "ours_coverage", "ours_adaptive"]:
        method_rows = [r for r in rows if r.get("method") == method]
        if not method_rows:
            continue
        method_rows.sort(key=lambda r: float(r[args.x_metric]))
        xs = [float(r[args.x_metric]) for r in method_rows]
        ys = [float(r[args.y_metric]) for r in method_rows]
        style = STYLES.get(method, {})
        ax.plot(
            xs,
            ys,
            marker=style.get("marker", "o"),
            color=style.get("color"),
            linewidth=2.2,
            markersize=7,
            label=LABELS.get(method, method),
        )
        for row, x, y in zip(method_rows, xs, ys):
            ax.annotate(point_label(row), (x, y), textcoords="offset points", xytext=(5, 5), fontsize=9)

    ax.set_xlabel("Average Input Tokens")
    ax.set_ylabel("Judge Accuracy")
    ax.set_ylim(0, 1.02)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    out = Path(args.output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=240)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
