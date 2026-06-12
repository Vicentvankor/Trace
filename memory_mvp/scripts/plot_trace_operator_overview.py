#!/usr/bin/env python3
"""Draw the compact TRACE operator overview used in the paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"


def rounded_box(ax, xy, w, h, title, body, fc, ec="#314256", lw=1.2, title_size=8.8, body_size=7.0):
    box = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.035",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    x, y = xy
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=title_size, weight="bold", color="#1c2533")
    ax.text(x + w / 2, y + h * 0.35, body, ha="center", va="center", fontsize=body_size, color="#344255", linespacing=1.16)


def arrow(ax, x1, y1, x2, y2, label=None):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color="#526173")
    ax.add_patch(arr)
    if label:
        ax.text((x1 + x2) / 2, y1 + 0.07, label, ha="center", va="center", fontsize=6.8, color="#526173")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.8, 2.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    blue = "#eaf3fb"
    green = "#e7f5ed"
    amber = "#fff3d9"
    gray = "#f2f4f7"

    rounded_box(
        ax,
        (0.03, 0.36),
        0.17,
        0.42,
        "Memory store R",
        "append-only records\nstale, conflicting,\nscattered evidence",
        gray,
    )
    rounded_box(
        ax,
        (0.245, 0.36),
        0.145,
        0.42,
        "Access path P",
        "lexical / vector /\ngraph candidates\n(no answer labels)",
        gray,
    )
    rounded_box(
        ax,
        (0.43, 0.23),
        0.235,
        0.68,
        "TRACE operator",
        "contract policy\nRD evidence encoder\nphysical codebook",
        blue,
        ec="#1f5f8b",
        lw=1.5,
        title_size=9.6,
        body_size=7.3,
    )
    rounded_box(
        ax,
        (0.71, 0.36),
        0.15,
        0.42,
        "Evidence code",
        "S: slots\nA: support\nR: suppress\nN: missing",
        green,
        ec="#23745d",
        lw=1.4,
    )
    rounded_box(
        ax,
        (0.905, 0.36),
        0.075,
        0.42,
        "Decoder",
        "typed op\nor reader",
        amber,
        ec="#9a6a14",
        lw=1.3,
        title_size=8.5,
        body_size=6.6,
    )

    arrow(ax, 0.20, 0.57, 0.245, 0.57)
    arrow(ax, 0.39, 0.57, 0.43, 0.57)
    arrow(ax, 0.665, 0.57, 0.71, 0.57)
    arrow(ax, 0.86, 0.57, 0.905, 0.57)

    ax.text(0.55, 0.085, "rate constraint: cost(Ez) <= B     objective: reduce reader distortion, not raw similarity", ha="center", va="center", fontsize=8.1, color="#1f5f8b", weight="bold")

    for ext in ("pdf", "png"):
        out = FIG_DIR / f"trace_operator_overview.{ext}"
        fig.savefig(out, bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
