from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"

INK = "#111827"
MUTED = "#4b5563"
GRAY = "#6b7280"
LINE = "#cbd5e1"
SOFT = "#f8fafc"
TEAL = "#0f766e"
TEAL_DARK = "#115e59"
TEAL_FILL = "#ecfdf5"
AMBER = "#b7791f"
AMBER_FILL = "#fffbeb"
RED = "#b91c1c"
RAW_FILL = "#f8fafc"
RAW_EDGE = "#cbd5e1"


CASES = [
    {
        "tag": "Knowledge update",
        "qid": "08e075c7",
        "question": "How long have I been using\nmy Fitbit Charge 3?",
        "gold": "9 months",
        "raw": "relevance@8192\nold answer evidence +\nunrelated distractors\n-> 6 months",
        "compiled": "TRACE@2048\npersonal-fact table\ncurrent evidence\n-> 9 months",
        "mechanism": "stale evidence suppressed",
    },
    {
        "tag": "Numeric update",
        "qid": "01493427",
        "question": "How many new postcards\nhave I added?",
        "gold": "25",
        "raw": "relevance@8192\nearlier count + adjacent\ncollection chatter\n-> 17",
        "compiled": "TRACE@2048\nlatest accumulation\nas evidence slot\n-> 25",
        "mechanism": "latest value exposed",
    },
    {
        "tag": "Multi-session count",
        "qid": "00ca467f",
        "question": "How many doctor's visits\ndid I go to in March?",
        "gold": "2",
        "raw": "relevance@8192\nmedical-looking but\nscattered context\n-> INSUFFICIENT",
        "compiled": "TRACE@2048\ncountable evidence\nchain\n-> 2",
        "mechanism": "aggregation path compiled",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_pdf", default=str(OUT_DIR / "trace_showcase_panel.pdf"))
    parser.add_argument("--output_png", default=str(OUT_DIR / "trace_showcase_panel.png"))
    return parser.parse_args()


def box(ax, x, y, w, h, text, *, fill="white", edge=LINE, color=INK, size=6.0, weight="normal", lw=0.9):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.006,rounding_size=0.010",
            facecolor=fill,
            edgecolor=edge,
            linewidth=lw,
            zorder=2,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, fontweight=weight, linespacing=1.15, zorder=3)


def arrow(ax, start, end, *, color=INK, lw=1.0, dashed=False, scale=9):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=lw,
            color=color,
            linestyle=(0, (4, 3)) if dashed else "solid",
            shrinkA=2,
            shrinkB=2,
            zorder=5,
        )
    )


def draw_case(ax, x, y, w, h, case):
    ax.text(x, y + h + 0.016, f"{case['tag']}  ({case['qid']})", ha="left", va="bottom", fontsize=7.2, fontweight="bold", color=INK)

    q_w = w * 0.23
    raw_w = w * 0.25
    comp_w = w * 0.26
    out_w = w * 0.16
    gap = w * 0.025

    box(ax, x, y + 0.025, q_w, h - 0.050, case["question"], fill="white", edge=TEAL, size=5.7, weight="bold", lw=1.1)
    raw_x = x + q_w + gap
    comp_x = raw_x + raw_w + gap
    out_x = comp_x + comp_w + gap

    box(ax, raw_x, y + 0.065, raw_w, h - 0.090, case["raw"], fill=RAW_FILL, edge=RAW_EDGE, color=INK, size=5.3)
    box(ax, comp_x, y + 0.065, comp_w, h - 0.090, case["compiled"], fill=TEAL_FILL, edge=TEAL, color=INK, size=5.3)
    box(ax, out_x, y + 0.065, out_w, h - 0.090, f"Gold\n{case['gold']}", fill=AMBER_FILL, edge=AMBER, color=INK, size=5.7, weight="bold")

    arrow(ax, (x + q_w, y + h / 2), (raw_x, y + h / 2), color=GRAY, scale=8)
    arrow(ax, (raw_x + raw_w, y + h / 2), (comp_x, y + h / 2), color=GRAY, dashed=True, scale=8)
    arrow(ax, (comp_x + comp_w, y + h / 2), (out_x, y + h / 2), color=TEAL, scale=8)
    ax.text(comp_x + comp_w / 2, y + 0.015, case["mechanism"], ha="center", va="bottom", fontsize=5.4, color=TEAL_DARK)


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.0})

    fig, ax = plt.subplots(figsize=(10.2, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.03, 0.950, "LongMemEval case mechanisms", fontsize=11.0, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(0.03, 0.902, "Same DeepSeek-v4-Flash reader: TRACE@2048 is correct while relevance top-k@8192 is wrong.", fontsize=7.2, color=MUTED, ha="left", va="center")
    ax.add_line(Line2D([0.03, 0.97], [0.872, 0.872], color=LINE, linewidth=0.8))

    y_positions = [0.655, 0.405, 0.155]
    for y, case in zip(y_positions, CASES):
        draw_case(ax, 0.045, y, 0.910, 0.165, case)
        if y != y_positions[-1]:
            ax.add_line(Line2D([0.045, 0.955], [y - 0.035, y - 0.035], color="#e5e7eb", linewidth=0.7))

    ax.text(
        0.50,
        0.045,
        "Mechanism: the memory system changes the evidence object consumed by the reader, not merely the amount of raw context.",
        ha="center",
        va="center",
        fontsize=7.2,
        color=GRAY,
    )

    pdf_path = Path(args.output_pdf)
    png_path = Path(args.output_png)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.030)
    fig.savefig(png_path, dpi=260, bbox_inches="tight", pad_inches=0.030)
    print(f"[saved] {pdf_path}")
    print(f"[saved] {png_path}")


if __name__ == "__main__":
    main()
