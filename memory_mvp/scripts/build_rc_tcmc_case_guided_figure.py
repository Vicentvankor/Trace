from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"

INK = "#111827"
MUTED = "#4b5563"
GRAY = "#6b7280"
LINE = "#cbd5e1"
SOFT_LINE = "#e5e7eb"
PANEL = "#f8fafc"
TEAL = "#0f766e"
TEAL_DARK = "#115e59"
TEAL_FILL = "#ecfdf5"
AMBER = "#b7791f"
AMBER_FILL = "#fffbeb"
GRAY_FILL = "#f3f4f6"


def box(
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
    title_size: float = 8.0,
    body_size: float = 6.2,
    radius: float = 0.010,
    z: int = 2,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.008,rounding_size={radius}",
            facecolor=fill,
            edgecolor=edge,
            linewidth=lw,
            zorder=z,
        )
    )
    ax.text(
        x + w / 2,
        y + h - 0.026,
        title,
        ha="center",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=z + 1,
    )
    if body:
        ax.text(
            x + w / 2,
            y + h - 0.061,
            body,
            ha="center",
            va="top",
            fontsize=body_size,
            color=body_color,
            linespacing=1.18,
            zorder=z + 1,
        )


def label(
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
    size: float = 6.0,
    weight: str = "normal",
    lw: float = 0.8,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.006,rounding_size=0.006",
            facecolor=fill,
            edgecolor=edge,
            linewidth=lw,
            zorder=3,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight, color=color, zorder=4)


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 1.0,
    dashed: bool = False,
    rad: float = 0.0,
    scale: float = 10,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=lw,
            color=color,
            linestyle=(0, (4, 3)) if dashed else "solid",
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=2,
            shrinkB=2,
            zorder=5,
        )
    )


def draw_running_case(ax: plt.Axes) -> None:
    ax.text(0.035, 0.910, "Running case", fontsize=8.3, fontweight="bold", color=INK, ha="left", va="center")
    label(ax, 0.150, 0.865, 0.135, 0.070, "$q$: Where should Alice's\npackage be sent now?", edge=TEAL, color=INK, size=6.0, lw=1.1)
    arrow(ax, (0.286, 0.900), (0.315, 0.900), scale=9)
    memories = [
        ("m1", "Boston\naddress"),
        ("m2", "temporary\nChicago visit"),
        ("m3", "Seattle\naddress update"),
        ("m4", "Boston restaurant\npreference"),
        ("m5", "do not use\nold address"),
    ]
    x = 0.320
    for mid, text in memories:
        label(ax, x, 0.865, 0.086, 0.070, f"{mid}: {text}", edge=TEAL, color=INK, size=5.2, lw=1.0)
        x += 0.100
    ax.text(
        0.520,
        0.835,
        "Raw memory bank mixes updates, temporal facts, distractors, and preferences.",
        fontsize=6.4,
        color=MUTED,
        ha="center",
        va="center",
    )
    ax.add_line(Line2D([0.02, 0.98], [0.800, 0.800], color=SOFT_LINE, linewidth=0.9))


def draw_selector(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    box(
        ax,
        x,
        y,
        w,
        h,
        "Budgeted Evidence Selector",
        "select evidence under $B$",
        fill=AMBER_FILL,
        edge=AMBER,
        title_color=AMBER,
        lw=1.1,
        title_size=6.8,
        body_size=5.5,
    )
    ax.text(
        x + w / 2,
        y + h - 0.120,
        r"$S_B$: evidence set under $C(S)\leq B$",
        ha="center",
        va="center",
        fontsize=5.6,
        color=INK,
        zorder=4,
    )
    chips = [
        ("coverage", x + 0.020, y + h - 0.170),
        ("temporal fit", x + 0.096, y + h - 0.170),
        ("suppress conflict", x + 0.020, y + h - 0.222),
        ("deduplicate", x + 0.096, y + h - 0.222),
    ]
    for text, cx, cy in chips:
        label(ax, cx, cy, 0.066, 0.032, text, fill="white", edge=AMBER, color=INK, size=4.9, lw=0.8)


def draw_schema_compiler(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    box(
        ax,
        x,
        y,
        w,
        h,
        "Evidence Schema Compiler",
        "compile selected memories into $E_z$",
        fill="white",
        edge=TEAL,
        title_color=TEAL_DARK,
        lw=1.1,
        title_size=6.4,
        body_size=4.8,
    )
    ax.text(x + 0.020, y + h - 0.105, "slots", fontsize=4.8, color=INK, ha="left")
    gx, gy = x + 0.022, y + h - 0.153
    for i in range(4):
        ax.add_line(Line2D([gx, gx + 0.090], [gy + i * 0.012, gy + i * 0.012], color=GRAY, linewidth=0.45))
    for i in range(5):
        ax.add_line(Line2D([gx + i * 0.018, gx + i * 0.018], [gy, gy + 0.036], color=GRAY, linewidth=0.45))
    ax.text(x + 0.020, y + h - 0.205, "timeline", fontsize=4.8, color=INK, ha="left")
    ax.add_line(Line2D([x + 0.028, x + 0.120], [y + h - 0.228, y + h - 0.228], color=INK, linewidth=0.65))
    arrow(ax, (x + 0.118, y + h - 0.228), (x + 0.128, y + h - 0.228), scale=5, lw=0.6)
    for i in range(4):
        ax.plot(x + 0.035 + i * 0.023, y + h - 0.228, "o", color=INK, markersize=2.0)
    ax.text(x + 0.020, y + h - 0.242, "chain", fontsize=4.8, color=INK, ha="left")
    cx, cy = x + 0.033, y + h - 0.270
    for i in range(3):
        ax.plot(cx + i * 0.030, cy, marker="o", markersize=7.5, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.7)
        if i < 2:
            arrow(ax, (cx + i * 0.030 + 0.009, cy), (cx + (i + 1) * 0.030 - 0.009, cy), lw=0.6, scale=5)


def draw_compiler(ax: plt.Axes) -> None:
    box(ax, 0.025, 0.365, 0.505, 0.370, "Task-Conditioned Memory Compiler", "", fill="white", edge=TEAL, lw=1.15, title_size=8.0)

    # Operation router.
    box(ax, 0.045, 0.400, 0.125, 0.255, "Operation Router", "infer operation $z$", fill=TEAL_FILL, edge=TEAL, title_color=TEAL_DARK, lw=1.0, title_size=6.4, body_size=5.3)
    for i, route in enumerate(["update", "temporal", "multi-session", "preference", "abstention"]):
        label(ax, 0.068, 0.550 - i * 0.038, 0.080, 0.026, route, edge=TEAL, color=INK, size=4.9)

    draw_selector(ax, 0.192, 0.400, 0.176, 0.255)
    draw_schema_compiler(ax, 0.405, 0.400, 0.110, 0.255)
    arrow(ax, (0.170, 0.523), (0.195, 0.523), scale=8)
    arrow(ax, (0.368, 0.523), (0.405, 0.523), scale=8)


def draw_evidence_table(ax: plt.Axes) -> None:
    x, y, w, h = 0.550, 0.360, 0.240, 0.380
    box(ax, x, y, w, h, r"Compiled Evidence Object $E_{\mathrm{update+temporal}}$", "", fill="white", edge=TEAL, title_color=TEAL_DARK, lw=1.2, title_size=7.0)
    rows = [
        ("Operation", "update + temporal"),
        ("Entity", "Alice"),
        ("Attribute", "shipping address"),
        ("Old value", "Boston"),
        ("New value", "Seattle"),
        ("Valid after", "April"),
        ("Support", "m3"),
        ("Suppress", "m2, m4, m5-old-address"),
        ("Answer evidence", "Seattle"),
    ]
    tx, ty = x + 0.016, y + h - 0.080
    row_h = 0.030
    left_w = 0.080
    right_w = w - 0.032 - left_w
    for i, (k, v) in enumerate(rows):
        yy = ty - i * row_h
        fill = TEAL_FILL if i == 0 else "white"
        ax.add_patch(FancyBboxPatch((tx, yy - row_h + 0.002), left_w, row_h, boxstyle="square,pad=0", facecolor=fill, edgecolor=TEAL, linewidth=0.55, zorder=3))
        ax.add_patch(FancyBboxPatch((tx + left_w, yy - row_h + 0.002), right_w, row_h, boxstyle="square,pad=0", facecolor=fill if i == 0 else "white", edgecolor=TEAL, linewidth=0.55, zorder=3))
        ax.text(tx + 0.006, yy - row_h / 2 + 0.002, f"{k}:", ha="left", va="center", fontsize=5.0, fontweight="bold" if i in (0, 8) else "normal", color=TEAL_DARK if i == 0 else INK, zorder=4)
        ax.text(tx + left_w + 0.006, yy - row_h / 2 + 0.002, v, ha="left", va="center", fontsize=5.0, color=INK, zorder=4)


def draw_baseline_and_calibration(ax: plt.Axes) -> None:
    box(ax, 0.025, 0.145, 0.245, 0.145, "Naive Top-k", "", fill=PANEL, edge=LINE, title_color=INK, body_color=GRAY, lw=0.8, title_size=6.4, body_size=5.0)
    label(ax, 0.040, 0.225, 0.030, 0.026, "$q$", fill="white", edge=LINE, size=5.0)
    arrow(ax, (0.070, 0.238), (0.087, 0.238), scale=6)
    label(ax, 0.088, 0.225, 0.090, 0.026, "top-k raw memories", fill="white", edge=LINE, size=4.8)
    arrow(ax, (0.178, 0.238), (0.200, 0.238), scale=6)
    label(ax, 0.202, 0.225, 0.045, 0.026, "reader", fill="white", edge=LINE, size=4.8)
    for i, text in enumerate(["Boston", "Chicago", "Seattle", "Boston pref."]):
        label(ax, 0.047 + i * 0.052, 0.180, 0.046, 0.027, text, fill="white", edge=LINE, color=INK, size=4.5)
    ax.text(0.147, 0.160, "raw context remains unresolved", fontsize=4.7, color=GRAY, ha="center", va="center")

    label(ax, 0.375, 0.178, 0.060, 0.055, "validation\nsplit $C$", fill="white", edge=LINE, color=INK, size=4.9, lw=0.75)
    box(ax, 0.485, 0.158, 0.190, 0.090, "Reader calibration", "enable specialist route only if\nvalidation split $C$ improves reader", fill="white", edge=GRAY, title_color=INK, body_color=INK, lw=0.9, title_size=6.0, body_size=4.8, radius=0.008)
    arrow(ax, (0.318, 0.290), (0.318, 0.420), dashed=True, color=INK, lw=0.8, scale=7)
    arrow(ax, (0.435, 0.205), (0.485, 0.205), dashed=True, color=INK, lw=0.8, scale=7)
    arrow(ax, (0.585, 0.248), (0.625, 0.360), dashed=True, color=INK, lw=0.8, scale=7)


def draw_reader(ax: plt.Axes) -> None:
    box(ax, 0.815, 0.465, 0.090, 0.145, "Reader $f_\\theta$ /\noperator", "consume compiled\nevidence", fill=TEAL_FILL, edge=TEAL, title_color=TEAL_DARK, body_color=INK, lw=1.0, title_size=5.6, body_size=4.8)
    box(ax, 0.930, 0.485, 0.058, 0.105, "Answer", "Seattle\nor INSUFFICIENT", fill="white", edge=TEAL, title_color=TEAL_DARK, body_color=INK, lw=1.0, title_size=5.5, body_size=5.1)
    arrow(ax, (0.790, 0.550), (0.815, 0.550), scale=8)
    arrow(ax, (0.905, 0.550), (0.930, 0.550), scale=8)
    arrow(ax, (0.675, 0.248), (0.858, 0.465), dashed=True, color=INK, lw=0.8, scale=7, rad=0.20)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.0})

    fig, ax = plt.subplots(figsize=(12.8, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_running_case(ax)
    draw_compiler(ax)
    draw_evidence_table(ax)
    draw_reader(ax)
    draw_baseline_and_calibration(ax)

    ax.add_line(Line2D([0.02, 0.98], [0.115, 0.115], color=SOFT_LINE, linewidth=0.9))
    ax.text(0.50, 0.075, "Key idea: compile task-conditioned evidence under budget, rather than passing longer raw context.", fontsize=7.4, color=INK, ha="center", va="center")

    pdf_path = OUT_DIR / "rc_tcmc_overview_case_guided_vector.pdf"
    svg_path = OUT_DIR / "rc_tcmc_overview_case_guided_vector.svg"
    png_path = OUT_DIR / "rc_tcmc_overview_case_guided_vector.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.030)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.030)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.030)
    print(f"[saved] {pdf_path}")
    print(f"[saved] {svg_path}")
    print(f"[saved] {png_path}")


if __name__ == "__main__":
    main()
