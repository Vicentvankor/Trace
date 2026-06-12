from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"

TEAL = "#0f766e"
TEAL_DARK = "#0b4f4a"
TEAL_LIGHT = "#ccfbf1"
BLUE = "#1f4e79"
BLUE_LIGHT = "#dbeafe"
AMBER = "#b7791f"
AMBER_LIGHT = "#fef3c7"
GRAY = "#6b7280"
GRAY_LIGHT = "#f3f4f6"
INK = "#111827"


def annotate_bars(ax, bars, values: list[float], *, ypad: float = 0.014) -> None:
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + ypad,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=INK,
        )


def style_axis(ax, *, ylabel: str | None = None, ymax: float = 0.76) -> None:
    ax.set_ylim(0.0, ymax)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.3)
    ax.grid(True, axis="y", alpha=0.24, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(axis="x", labelsize=8.0)
    ax.tick_params(axis="y", labelsize=8.2)


def draw_s500_operating_points(ax) -> None:
    labels = ["raw\n4K", "raw\n8K", "reader\ncode", "single\nview", "RD\ncodebook"]
    values = [0.1933, 0.3044, 0.6111, 0.6889, 0.6840]
    ctx = [3926, 7990, 1485, 1375, 1438]
    colors = [GRAY_LIGHT, GRAY_LIGHT, TEAL_LIGHT, TEAL, TEAL_DARK]
    edges = [GRAY, GRAY, TEAL, TEAL_DARK, TEAL_DARK]

    xs = list(range(len(values)))
    bars = ax.bar(xs, values, color=colors, edgecolor=edges, linewidth=1.1, width=0.66)
    ax.plot(xs, values, color=INK, linewidth=1.0, alpha=0.35, marker="o", markersize=3.8)
    annotate_bars(ax, bars, values)
    for x, token_count in zip(xs, ctx):
        ax.text(x, 0.035, f"{token_count/1000:.1f}K ctx", ha="center", va="bottom", fontsize=7.5, color=GRAY)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_title("S500 latest operating points", fontsize=10.3, fontweight="bold", pad=7)
    style_axis(ax, ylabel="Semantic judge accuracy", ymax=0.76)


def save_s500_operating_points() -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.75, 3.1))
    draw_s500_operating_points(ax)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "trace_budget_curve.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "trace_budget_curve.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def draw_workload_support(ax) -> None:
    labels = ["S500", "M500", "O500", "LoCoMo"]
    clean = [0.544, 0.436, 0.660, 0.388]
    final = [0.684, 0.576, 0.714, 0.614]
    colors = [TEAL_DARK, TEAL, BLUE, AMBER]

    xs = list(range(len(labels)))
    bars = ax.bar(xs, final, color=colors, edgecolor="white", linewidth=0.8, width=0.62)
    ax.scatter(xs, clean, marker="o", s=34, color="white", edgecolor=INK, linewidth=0.85, zorder=3)
    annotate_bars(ax, bars, final)
    for x, y0, y1 in zip(xs, clean, final):
        ax.text(x, y1 + 0.048, f"+{y1-y0:.3f}", ha="center", va="bottom", fontsize=8.0, color=TEAL)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_title("Full-500 support", fontsize=10.3, fontweight="bold", pad=7)
    style_axis(ax, ylabel=None, ymax=0.82)


def save_workload_support() -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.75, 3.1))
    draw_workload_support(ax)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "trace_ablation_waterfall.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "trace_ablation_waterfall.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def save_combined_mechanism_diagnostics() -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.05))
    draw_s500_operating_points(axes[0])
    draw_workload_support(axes[1])
    fig.subplots_adjust(left=0.060, right=0.985, bottom=0.165, top=0.885, wspace=0.22)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "trace_latest_mechanism_diagnostics.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "trace_latest_mechanism_diagnostics.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    save_s500_operating_points()
    save_workload_support()
    save_combined_mechanism_diagnostics()
    print(f"[saved] {FIG_DIR / 'trace_budget_curve.pdf'}")
    print(f"[saved] {FIG_DIR / 'trace_ablation_waterfall.pdf'}")
    print(f"[saved] {FIG_DIR / 'trace_latest_mechanism_diagnostics.pdf'}")


if __name__ == "__main__":
    main()
