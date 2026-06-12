from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"

INK = "#111827"
MUTED = "#4b5563"
LIGHT_TEXT = "#6b7280"
LINE = "#cbd5e1"
SOFT_LINE = "#e5e7eb"
PANEL = "#f8fafc"
TEAL = "#0f766e"
TEAL_DARK = "#115e59"
TEAL_FILL = "#ecfdf5"
AMBER = "#b7791f"
AMBER_FILL = "#fffbeb"
GRAY_FILL = "#f3f4f6"
BLUE_FILL = "#eff6ff"


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    *,
    fill: str = "white",
    edge: str = LINE,
    title_color: str = INK,
    body_color: str = MUTED,
    lw: float = 1.0,
    title_size: float = 8.5,
    body_size: float = 6.8,
    radius: float = 0.014,
    zorder: int = 2,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.009,rounding_size={radius}",
        linewidth=lw,
        edgecolor=edge,
        facecolor=fill,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h - 0.032,
        title,
        ha="center",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=zorder + 1,
    )
    if body:
        ax.text(
            x + w / 2,
            y + h - 0.073,
            body,
            ha="center",
            va="top",
            fontsize=body_size,
            color=body_color,
            linespacing=1.22,
            zorder=zorder + 1,
        )


def small_chip(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fill: str = "white",
    edge: str = LINE,
    color: str = INK,
    size: float = 6.1,
    lw: float = 0.75,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.010",
        linewidth=lw,
        edgecolor=edge,
        facecolor=fill,
        zorder=4,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, zorder=5)


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 1.0,
    dashed: bool = False,
    mutation_scale: float = 10.0,
    rad: float = 0.0,
) -> None:
    style = "arc3" if rad == 0 else f"arc3,rad={rad}"
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        color=color,
        linestyle=(0, (4, 3)) if dashed else "solid",
        connectionstyle=style,
        shrinkA=2,
        shrinkB=2,
        zorder=3,
    )
    ax.add_patch(patch)


def draw_evidence_object(ax: plt.Axes) -> None:
    x, y, w, h = 0.375, 0.190, 0.385, 0.320
    rounded_box(
        ax,
        x,
        y,
        w,
        h,
        r"Compiled Evidence Object $E_z$",
        "",
        fill="white",
        edge=TEAL,
        title_color=TEAL_DARK,
        lw=1.35,
        title_size=7.4,
        radius=0.014,
    )
    rows = [
        ("Update", "old value $\\rightarrow$ new value"),
        ("Temporal", "event order"),
        ("Multi-session", "evidence chain"),
        ("Preference", "stable / updated state"),
        ("Abstention", "missing required evidence"),
    ]
    row_h = 0.038
    row_gap = 0.007
    start_y = y + h - 0.118
    for i, (head, tail) in enumerate(rows):
        yy = start_y - i * (row_h + row_gap)
        small_chip(ax, x + 0.026, yy, 0.094, row_h, head, fill=TEAL_FILL, edge="#99f6e4", color=TEAL_DARK, size=5.0)
        small_chip(ax, x + 0.132, yy, 0.225, row_h, tail, fill="#ffffff", edge="#d1fae5", color=INK, size=5.0)


def draw_baseline_inset(ax: plt.Axes) -> None:
    x, y, w, h = 0.055, 0.160, 0.245, 0.135
    rounded_box(
        ax,
        x,
        y,
        w,
        h,
        "Naive Top-k inset",
        "q $\\rightarrow$ top-k raw memories $\\rightarrow$ reader",
        fill=PANEL,
        edge=SOFT_LINE,
        title_color=LIGHT_TEXT,
        body_color=LIGHT_TEXT,
        lw=0.9,
        title_size=6.3,
        body_size=5.3,
        radius=0.012,
        zorder=1,
    )
    labels = ["stale", "redundant", "distractor"]
    for i, label in enumerate(labels):
        small_chip(ax, x + 0.033 + i * 0.064, y + 0.028, 0.054, 0.027, label, fill="white", edge=LINE, color=LIGHT_TEXT, size=4.8)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # A 16:6 canvas fits a two-column paper figure while leaving room for legible labels.
    fig, ax = plt.subplots(figsize=(12.0, 4.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer frame.
    ax.add_patch(
        FancyBboxPatch(
            (0.030, 0.070),
            0.940,
            0.850,
            boxstyle="round,pad=0.010,rounding_size=0.014",
            linewidth=0.9,
            edgecolor=SOFT_LINE,
            facecolor="white",
            zorder=0,
        )
    )

    ax.text(0.050, 0.875, "Overview of RC-TCMC", ha="left", va="center", fontsize=10.4, fontweight="bold", color=INK)
    ax.text(
        0.050,
        0.825,
        "Compile a raw memory bank into a task-conditioned evidence object under a token budget.",
        ha="left",
        va="center",
        fontsize=7.2,
        color=MUTED,
    )

    # Main pipeline: variables first, then modules.
    y, h = 0.575, 0.150
    boxes = [
        (0.055, 0.120, "Inputs", "$q$: query\n$M$: memory bank\n$B$: token budget", BLUE_FILL, LINE, INK),
        (0.215, 0.125, "Task Router", "$z \\in$ update, temporal\nmulti-session, preference\nabstention", GRAY_FILL, LINE, INK),
        (0.390, 0.165, "Budgeted Selector", "$S_B = \\arg\\max U(S\\mid q,z)$\n$\\mathrm{s.t.}\\ C(S) \\leq B$\ncoverage | conflict | redundancy", AMBER_FILL, AMBER, AMBER),
        (0.810, 0.095, "Answer", "$y$\nor INSUFFICIENT", GRAY_FILL, LINE, INK),
    ]
    for x, w, title, body, fill, edge, title_color in boxes:
        rounded_box(
            ax,
            x,
            y,
            w,
            h,
            title,
            body,
            fill=fill,
            edge=edge,
            title_color=title_color,
            lw=1.15,
            title_size=8.0,
            body_size=5.35,
        )

    # Evidence compiler as a bridge into the central evidence object.
    rounded_box(
        ax,
        0.610,
        y,
        0.118,
        h,
        "Evidence Compiler",
        "raw memories\n$\\rightarrow E_z$",
        fill=TEAL_FILL,
        edge=TEAL,
        title_color=TEAL_DARK,
        lw=1.25,
        title_size=7.1,
        body_size=5.7,
    )
    draw_evidence_object(ax)

    # Reader/operator.
    rounded_box(
        ax,
        0.810,
        0.315,
        0.125,
        0.145,
        "Reader / Operator",
        "frozen reader\nor specialist",
        fill="white",
        edge=LINE,
        title_color=INK,
        lw=1.0,
        title_size=7.0,
        body_size=5.65,
    )

    # Arrows.
    arrow(ax, (0.175, y + h / 2), (0.215, y + h / 2))
    arrow(ax, (0.340, y + h / 2), (0.390, y + h / 2))
    arrow(ax, (0.555, y + h / 2), (0.610, y + h / 2), color=AMBER, lw=1.05)
    arrow(ax, (0.669, y), (0.640, 0.510), color=TEAL, lw=1.10)
    arrow(ax, (0.760, 0.350), (0.810, 0.385), color=TEAL, lw=1.10)
    arrow(ax, (0.872, 0.460), (0.858, y), color=INK, lw=0.90)

    # Reader calibration.
    rounded_box(
        ax,
        0.360,
        0.080,
        0.255,
        0.100,
        "Reader calibration",
        "enable specialist route only if validation split $C$ improves",
        fill="white",
        edge=LINE,
        title_color=MUTED,
        body_color=MUTED,
        lw=0.9,
        title_size=6.2,
        body_size=5.2,
        radius=0.012,
    )
    arrow(ax, (0.420, 0.180), (0.278, y - 0.005), color=MUTED, lw=0.65, dashed=True, mutation_scale=7.5, rad=-0.08)
    arrow(ax, (0.585, 0.180), (0.842, 0.315), color=MUTED, lw=0.75, dashed=True, mutation_scale=8.0, rad=-0.12)

    # Secondary baseline inset.
    draw_baseline_inset(ax)

    pdf_path = OUT_DIR / "rc_tcmc_overview.pdf"
    png_path = OUT_DIR / "rc_tcmc_overview.png"
    svg_path = OUT_DIR / "rc_tcmc_overview.svg"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.030)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.030)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.030)
    print(f"[saved] {pdf_path}")
    print(f"[saved] {svg_path}")
    print(f"[saved] {png_path}")


if __name__ == "__main__":
    main()
