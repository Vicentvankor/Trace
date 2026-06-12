#!/usr/bin/env python3
"""Plot the component footprint of TRACE and same-protocol baselines."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "figure.dpi": 180,
        }
    )


def status_marker(status: str) -> tuple[str, str, int, str]:
    if status == "yes":
        return chr(10003), "#2e8b57", 19, "bold"
    if status == "no":
        return chr(10007), "#c0392b", 19, "bold"
    if status == "partial":
        return chr(9680), "#7f858c", 17, "bold"
    raise ValueError(status)


def plot_matrix() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    columns = [
        "Full\nctx",
        "LLM\nrerank",
        "LLM\ncompiler",
        "Mem0",
        "Mem0g",
        "MAGMA",
        "TRACE",
    ]
    numeric_rows = [
        ("S500 accuracy", ["0.438", "0.376", "0.329", "0.498", "0.544", "0.547", "0.656"]),
        ("Reader ctx.", ["79K", "8.1K", "99", "8.1K", "8.1K", "8.1K", "1.5K"]),
    ]
    status_rows = [
        (
            "Embedding / vector index",
            ["no", "no", "no", "yes", "yes", "yes", "no"],
        ),
        (
            "Graph / profile memory",
            ["no", "no", "no", "no", "yes", "yes", "no"],
        ),
        (
            "Extra pre-reader LLM call",
            ["no", "yes", "yes", "no", "no", "no", "no"],
        ),
        (
            "Reader-aligned evidence code",
            ["no", "no", "partial", "no", "no", "partial", "yes"],
        ),
        (
            "Suppression / missing slots",
            ["no", "no", "partial", "no", "no", "partial", "yes"],
        ),
        (
            "Typed symbolic readout",
            ["no", "no", "no", "no", "no", "no", "yes"],
        ),
    ]

    rows = numeric_rows + status_rows
    n_cols = len(columns)
    n_rows = len(rows)

    fig, ax = plt.subplots(figsize=(11.4, 5.9))
    ax.set_xlim(-2.75, n_cols - 0.5)
    ax.set_ylim(-1.45, n_rows + 1.25)
    ax.axis("off")

    trace_x = n_cols - 1
    ax.add_patch(
        Rectangle(
            (trace_x - 0.47, -0.28),
            0.94,
            n_rows + 1.00,
            facecolor="#e9f2fb",
            edgecolor="#174f7a",
            linewidth=2.0,
            zorder=0,
            joinstyle="round",
        )
    )

    ax.plot([-2.65, n_cols - 0.45], [n_rows + 0.18, n_rows + 0.18], color="#34383c", lw=1.3)
    ax.plot([-2.65, n_cols - 0.45], [-0.18, -0.18], color="#34383c", lw=1.3)

    for i, col in enumerate(columns):
        color = "#174f7a" if col == "TRACE" else "#2b2d30"
        weight = "bold" if col == "TRACE" else "normal"
        ax.text(i, n_rows + 0.34, col, ha="center", va="bottom", fontsize=12.5, color=color, fontweight=weight)

    for ridx, (label, values) in enumerate(rows):
        y = n_rows - 1 - ridx
        ax.plot([-2.65, n_cols - 0.45], [y - 0.5, y - 0.5], color="#d9dde2", lw=0.75)
        ax.text(-2.78, y, label, ha="right", va="center", fontsize=11.6, color="#2b2d30")
        for cidx, val in enumerate(values):
            if ridx < len(numeric_rows):
                color = "#174f7a" if cidx == trace_x else "#33383d"
                weight = "bold" if cidx == trace_x else "normal"
                ax.text(cidx, y, val, ha="center", va="center", fontsize=11.8, color=color, fontweight=weight)
            else:
                text, color, size, weight = status_marker(val)
                ax.text(cidx, y, text, ha="center", va="center", fontsize=size, color=color, fontweight=weight)

    legend_y = -0.62
    legend_items = [
        (chr(10003), "#2e8b57", "required / supported"),
        (chr(9680), "#7f858c", "partial"),
        (chr(10007), "#c0392b", "not used"),
    ]
    x0 = 1.1
    for j, (sym, color, text) in enumerate(legend_items):
        x = x0 + j * 1.65
        ax.text(x, legend_y, sym, ha="center", va="center", fontsize=15, color=color, fontweight="bold")
        ax.text(x + 0.18, legend_y, text, ha="left", va="center", fontsize=10.2, color="#3e444a")

    ax.text(
        -2.65,
        n_rows + 0.95,
        "Component footprint and evidence interface",
        ha="left",
        va="bottom",
        fontsize=13.5,
        fontweight="bold",
        color="#1f252b",
    )
    ax.text(
        -2.65,
        -1.12,
        "Same LongMemEval-S500 protocol; Mem0/Mem0g/MAGMA use server-side dense retrieval components.",
        ha="left",
        va="center",
        fontsize=9.7,
        color="#4f5963",
    )

    fig.tight_layout(pad=0.6)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"trace_component_footprint.{ext}"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
        print(f"saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    plot_matrix()
