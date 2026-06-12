from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


METHOD_LABELS = {
    "relevance_topk": "relevance top-k",
    "tcmc": "TRACE",
}

METHOD_COLORS = {
    "relevance_topk": "#6b7280",
    "tcmc": "#0f766e",
}

METHOD_MARKERS = {
    "relevance_topk": "o",
    "tcmc": "s",
}

MODEL_LABELS = {
    "qwen3.5-flash": "Qwen3.5-Flash",
    "deepseek-chat": "DeepSeek-v4-Flash",
}

MODEL_ORDER = {
    "qwen3.5-flash": 0,
    "deepseek-chat": 1,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument("--output_png", required=True)
    parser.add_argument("--output_pdf", default=None)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    args = parse_args()
    rows = [row for row in load_rows(Path(args.summary_csv)) if row.get("status") == "done"]
    if not rows:
        raise SystemExit(f"No completed rows found in {args.summary_csv}")

    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit("matplotlib is required for plotting") from exc

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    grouped: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["method"])].append((int(row["budget"]), float(row["overall"])))

    models = sorted({row["model"] for row in rows}, key=lambda model: MODEL_ORDER.get(model, 99))
    fig, axes = plt.subplots(1, len(models), figsize=(10.8, 3.7), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        for method in ("relevance_topk", "tcmc"):
            pairs = sorted(grouped.get((model, method), []))
            if not pairs:
                continue
            ax.plot(
                [p[0] for p in pairs],
                [p[1] for p in pairs],
                marker=METHOD_MARKERS[method],
                linewidth=2.4,
                markersize=5,
                color=METHOD_COLORS[method],
                label=METHOD_LABELS[method],
            )
        ax.set_title(MODEL_LABELS.get(model, model), fontsize=11, fontweight="bold")
        ax.set_xlabel("Token budget")
        ax.set_xticks([1024, 2048, 4096, 8192])
        ax.set_xscale("log", base=2)
        ax.grid(True, axis="y", alpha=0.22, linewidth=0.7)
        ax.grid(True, axis="x", alpha=0.08, linewidth=0.6)
    axes[0].set_ylabel("Semantic judge accuracy")
    axes[0].set_ylim(0.0, 0.72)
    axes[-1].legend(frameon=False, loc="lower right")
    fig.tight_layout()

    png_path = Path(args.output_png)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=260, bbox_inches="tight")
    print(f"[saved] {png_path}")

    if args.output_pdf:
        pdf_path = Path(args.output_pdf)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"[saved] {pdf_path}")


if __name__ == "__main__":
    main()
