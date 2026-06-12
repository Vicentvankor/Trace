from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

TEAL = "#0f766e"
TEAL_LIGHT = "#ccfbf1"
AMBER = "#b7791f"
AMBER_LIGHT = "#fef3c7"
GRAY = "#6b7280"
GRAY_LIGHT = "#f3f4f6"
INK = "#111827"
RED = "#b91c1c"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ablation_csv",
        default=str(ROOT / "results" / "paper_freeze_20260521" / "component_ablation_table.csv"),
    )
    parser.add_argument(
        "--output_pdf",
        default=str(ROOT / "paper" / "figures" / "trace_ablation_waterfall.pdf"),
    )
    parser.add_argument(
        "--output_png",
        default=str(ROOT / "paper" / "figures" / "trace_ablation_waterfall.png"),
    )
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_overall(rows: list[dict[str, str]], dataset: str, component: str) -> float:
    for row in rows:
        if row["dataset"] == dataset and row["component"] == component:
            return float(row["overall"])
    raise KeyError((dataset, component))


def draw_panel(ax, title: str, labels: list[str], values: list[float], colors: list[str]) -> None:
    xs = list(range(len(values)))
    ax.bar(xs, values, color=colors, edgecolor=[TEAL if c != GRAY_LIGHT else GRAY for c in colors], linewidth=1.1, width=0.68)
    ax.plot(xs, values, color=INK, linewidth=1.1, alpha=0.45, marker="o", markersize=3.6)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylim(0.0, 0.72)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(axis="x", labelsize=8.2)
    ax.tick_params(axis="y", labelsize=8.5)

    for i, v in enumerate(values):
        ax.text(i, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, color=INK)
        if i == 0:
            continue
        delta = v - values[i - 1]
        sign = "+" if delta >= 0 else ""
        color = TEAL if delta >= 0 else AMBER
        ax.text(i - 0.5, max(values[i], values[i - 1]) + 0.060, f"{sign}{delta:.3f}", ha="center", va="bottom", fontsize=8.0, color=color)


def main() -> None:
    args = parse_args()
    rows = load_rows(Path(args.ablation_csv))

    s500_components = [
        "0_relevance_selection",
        "1_budgeted_evidence_coverage",
        "2_task_conditioned_compiler",
        "3_plus_slot_and_versioned_readout",
        "4_nonoracle_router_v4",
    ]
    s500_labels = ["Raw\nrel.", "+Coverage", "+Compile", "+Specialist", "TRACE"]
    s500_values = [get_overall(rows, "LongMemEval-S500", c) for c in s500_components]

    stress_components = [
        "0_relevance_selection",
        "1_budgeted_evidence_coverage",
        "2_task_conditioned_compiler_v1",
        "4_plus_slot_operators",
        "5_plus_multi_session_router",
    ]
    stress_labels = ["Raw\nrel.", "+Coverage", "+Compile", "+Operators", "TRACE"]
    stress_values = [get_overall(rows, "LongMemEval-Mixed-Stress", c) for c in stress_components]

    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit("matplotlib is required for plotting") from exc

    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.35), sharey=True)
    draw_panel(
        axes[0],
        "LongMemEval-S500",
        s500_labels,
        s500_values,
        [GRAY_LIGHT, TEAL_LIGHT, TEAL_LIGHT, AMBER_LIGHT, TEAL],
    )
    draw_panel(
        axes[1],
        "Mixed Stress",
        stress_labels,
        stress_values,
        [GRAY_LIGHT, TEAL_LIGHT, TEAL_LIGHT, AMBER_LIGHT, TEAL],
    )
    axes[0].set_ylabel("Semantic judge accuracy", fontsize=9.5)
    fig.text(
        0.5,
        -0.01,
        "Ablation isolates evidence coverage, task-conditioned compilation, and reader-calibrated readout.",
        ha="center",
        va="top",
        fontsize=9.0,
        color=GRAY,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    pdf_path = Path(args.output_pdf)
    png_path = Path(args.output_png)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=260, bbox_inches="tight")
    print(f"[saved] {pdf_path}")
    print(f"[saved] {png_path}")


if __name__ == "__main__":
    main()
