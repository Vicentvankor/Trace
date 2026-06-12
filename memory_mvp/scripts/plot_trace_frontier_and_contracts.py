#!/usr/bin/env python3
"""Plot TRACE accuracy-context landscape and contract-policy distribution."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
CONTRACT_JSONL = (
    ROOT
    / "results"
    / "rc_tcmc_iteration_20260525"
    / "current_no_label_v3"
    / "judge"
    / "judged_heuristic_routed_bec_v3_k4096.jsonl"
)


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.8,
            "axes.titlesize": 13.0,
            "axes.labelsize": 12.0,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 10.8,
            "ytick.labelsize": 10.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 180,
        }
    )


def _log_ellipse(ax, x0: float, y0: float, rx_log: float, ry: float, **kwargs) -> None:
    theta = np.linspace(0, 2 * np.pi, 240)
    xs = 10 ** (np.log10(x0) + rx_log * np.cos(theta))
    ys = y0 + ry * np.sin(theta)
    ax.add_patch(Polygon(np.c_[xs, ys], closed=True, **kwargs))


def _plot_landscape(ax) -> None:
    trace = (1438, 0.6840)
    memory_center = (8115, 0.524)
    raw_center = (6200, 0.295)
    rewrite_center = (145, 0.310)
    full_center = (79087, 0.438)

    # Baseline family regions. These are intentionally region-level summaries,
    # matching the accuracy-cost landscape role of the figure rather than the
    # exact numeric table in the main text.
    _log_ellipse(
        ax,
        memory_center[0],
        memory_center[1],
        0.19,
        0.070,
        facecolor="#d5d8dc",
        edgecolor="#b9bec4",
        linewidth=1.0,
        alpha=0.9,
        zorder=1,
    )
    _log_ellipse(
        ax,
        raw_center[0],
        raw_center[1],
        0.23,
        0.125,
        facecolor="#e1e3e6",
        edgecolor="#c1c6cc",
        linewidth=1.0,
        alpha=0.88,
        zorder=1,
    )
    _log_ellipse(
        ax,
        rewrite_center[0],
        rewrite_center[1],
        0.20,
        0.075,
        facecolor="#e7e0d8",
        edgecolor="#cfc6bd",
        linewidth=1.0,
        alpha=0.9,
        zorder=1,
    )
    _log_ellipse(
        ax,
        full_center[0],
        full_center[1],
        0.13,
        0.055,
        facecolor="#d9dce0",
        edgecolor="#b9bec4",
        linewidth=1.0,
        alpha=0.9,
        zorder=1,
    )
    _log_ellipse(
        ax,
        trace[0],
        trace[1],
        0.23,
        0.055,
        facecolor="none",
        edgecolor="#174f7a",
        linewidth=1.8,
        linestyle=(0, (5, 4)),
        zorder=3,
    )

    ax.scatter(*trace, s=210, color="#174f7a", edgecolor="white", linewidth=1.3, zorder=5)
    ax.scatter(1485, 0.6111, s=70, color="#174f7a", edgecolor="white", linewidth=0.8, alpha=0.85, zorder=4)
    ax.scatter([8114, 8112, 8115], [0.5289, 0.5200, 0.5222], s=55, marker="s", color="#8f959b", edgecolor="white", linewidth=0.7, zorder=4)
    ax.scatter([3926, 7990, 8072], [0.1933, 0.3044, 0.3756], s=50, marker="o", color="#9099a4", edgecolor="white", linewidth=0.7, zorder=4)
    ax.scatter([111, 99, 161], [0.2756, 0.3289, 0.3244], s=58, marker="^", color="#d8914b", edgecolor="white", linewidth=0.7, zorder=4)
    ax.scatter(79087, 0.4378, s=80, marker="X", color="#8f959b", edgecolor="white", linewidth=0.7, zorder=4)

    ax.text(1810, 0.675, "TRACE", color="#174f7a", fontsize=15, fontweight="bold", va="center", ha="left")
    ax.text(1810, 0.651, "small context,\nhigh accuracy", color="#174f7a", fontsize=10.5, style="italic", va="top", ha="left")
    ax.text(memory_center[0], memory_center[1] + 0.01, "Memory systems", ha="center", va="center", fontsize=12, fontweight="bold", color="#2b2d30")
    ax.text(memory_center[0], memory_center[1] - 0.02, "Mem0, Mem0g, MAGMA", ha="center", va="center", fontsize=10, style="italic", color="#4b4f54")
    ax.text(raw_center[0], raw_center[1] + 0.015, "Raw / reranked context", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#2b2d30")
    ax.text(raw_center[0], raw_center[1] - 0.02, "top-k, stale-filtered, reranker", ha="center", va="center", fontsize=9.8, style="italic", color="#4b4f54")
    ax.text(rewrite_center[0], rewrite_center[1] + 0.012, "LLM rewriting", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#2b2d30")
    ax.text(rewrite_center[0], rewrite_center[1] - 0.025, "summary /\nevidence table", ha="center", va="center", fontsize=9.5, style="italic", color="#4b4f54")
    ax.text(full_center[0] * 0.95, full_center[1] + 0.01, "Full context", ha="right", va="center", fontsize=11.5, fontweight="bold", color="#2b2d30")
    ax.text(full_center[0] * 0.95, full_center[1] - 0.02, "79K tokens", ha="right", va="center", fontsize=9.8, style="italic", color="#4b4f54")

    ax.annotate(
        "vs full context\n+24.6 pp, 55.0x less ctx",
        xy=(33000, 0.595),
        ha="center",
        va="center",
        fontsize=9.8,
        color="#2f6f9f",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#9fb9cf", linewidth=0.8),
    )

    ax.set_xscale("log")
    ax.set_xlim(70, 110000)
    ax.set_ylim(0.15, 0.72)
    ax.set_xticks([100, 500, 1000, 2000, 4000, 8000, 80000])
    ax.set_xticklabels(["100", "500", "1K", "2K", "4K", "8K", "80K"])
    ax.set_yticks(np.arange(0.2, 0.72, 0.1))
    ax.grid(True, which="major", axis="both", linestyle=":", linewidth=0.65, color="#d7dde2")
    ax.set_title("Accuracy-context landscape", loc="left", pad=9, fontweight="bold")
    ax.set_xlabel("Rendered reader context tokens per query (log scale)")
    ax.set_ylabel("Long-horizon memory QA accuracy")


def _plot_frontier(ax) -> None:
    colors = {
        "raw": "#8d9298",
        "rerank": "#7e9ab7",
        "rewrite": "#d8914b",
        "adapter": "#7b7f87",
        "trace": "#174f7a",
    }
    points = [
        ("Full context", 79087, 0.4378, "raw", "X"),
        ("Relevance top-k", 3926, 0.1933, "raw", "o"),
        ("Adaptive raw", 7990, 0.3044, "raw", "o"),
        ("LLM reranker", 8072, 0.3756, "rerank", "s"),
        ("Query compaction", 111, 0.2756, "rewrite", "^"),
        ("LLM evidence compiler", 99, 0.3289, "rewrite", "^"),
        ("Contract-aware LLM", 161, 0.3244, "rewrite", "^"),
        ("Mem0-style", 8114, 0.5289, "adapter", "s"),
        ("Mem0g-style", 8112, 0.5200, "adapter", "s"),
        ("MAGMA-style", 8115, 0.5222, "adapter", "s"),
        ("TRACE reader-only", 1485, 0.6111, "trace", "o"),
        ("TRACE", 1375, 0.6889, "trace", "*"),
    ]
    for name, ctx, acc, group, marker in points:
        size = 105 if name == "TRACE" else 42
        lw = 1.2 if name == "TRACE" else 0.7
        ax.scatter(
            ctx,
            acc,
            s=size,
            marker=marker,
            color=colors[group],
            edgecolor="white",
            linewidth=lw,
            zorder=4,
        )

    labels = {
        "TRACE": (1375, 0.6889, "TRACE\n1.4K ctx, 0.689", (12, 5)),
        "Full context": (79087, 0.4378, "Full context\n79K ctx", (-22, 20)),
        "MAGMA-style": (8115, 0.5222, "memory-system\nadapters", (8, -2)),
        "LLM evidence compiler": (99, 0.3289, "LLM rewriting", (8, 4)),
        "LLM reranker": (8072, 0.3756, "reranker", (8, -4)),
    }
    for _, _, _, _, _ in points:
        pass
    for _name, (x, y, text, offset) in labels.items():
        ax.annotate(
            text,
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            ha="left" if offset[0] >= 0 else "right",
            va="center",
            color="#26313a",
            fontsize=7.8,
            weight="bold" if "TRACE" in text else "normal",
        )

    arrow = FancyArrowPatch(
        (8115, 0.5222),
        (1375, 0.6889),
        arrowstyle="->",
        mutation_scale=11,
        linewidth=1.15,
        color="#2f6f9f",
        alpha=0.9,
        connectionstyle="arc3,rad=0.18",
        zorder=3,
    )
    ax.add_patch(arrow)
    ax.annotate(
        "+14.2 pp\n-6.7K ctx",
        xy=(3100, 0.625),
        ha="center",
        va="center",
        fontsize=7.8,
        color="#2f6f9f",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#9fb9cf", linewidth=0.7),
    )

    ax.set_xscale("log")
    ax.set_xlim(80, 100000)
    ax.set_ylim(0.15, 0.73)
    ax.set_xticks([100, 500, 1000, 2000, 4000, 8000, 80000])
    ax.set_xticklabels(["100", "500", "1K", "2K", "4K", "8K", "80K"])
    ax.set_yticks(np.arange(0.2, 0.73, 0.1))
    ax.grid(True, which="major", axis="both", linestyle=":", linewidth=0.55, color="#d7dde2")
    ax.set_title("(a) Accuracy-context frontier on LongMemEval-S500", loc="left", pad=8)
    ax.set_xlabel("Rendered reader context tokens (log scale)")
    ax.set_ylabel("Held-out judge accuracy")


def _plot_landscape_singlecol(ax) -> None:
    colors = {
        "trace": "#174f7a",
        "raw": "#8d9298",
        "rewrite": "#d8914b",
        "memory": "#7b7f87",
        "full": "#8d9298",
    }
    raw_x = [3926, 7990, 8072]
    raw_y = [0.1933, 0.3044, 0.3756]
    rewrite_x = [111, 99, 161]
    rewrite_y = [0.2756, 0.3289, 0.3244]
    memory_x = [8114, 8112, 8115]
    memory_y = [0.5289, 0.5200, 0.5222]

    ax.scatter(rewrite_x, rewrite_y, s=22, marker="^", color=colors["rewrite"], edgecolor="white", linewidth=0.45, zorder=3)
    ax.scatter(raw_x, raw_y, s=22, marker="o", color=colors["raw"], edgecolor="white", linewidth=0.45, zorder=3)
    ax.scatter(memory_x, memory_y, s=24, marker="s", color=colors["memory"], edgecolor="white", linewidth=0.45, zorder=3)
    ax.scatter(79087, 0.4378, s=36, marker="X", color=colors["full"], edgecolor="white", linewidth=0.45, zorder=3)
    ax.scatter(1485, 0.6111, s=34, marker="o", color=colors["trace"], edgecolor="white", linewidth=0.55, zorder=4)
    ax.scatter(1438, 0.6840, s=88, marker="*", color=colors["trace"], edgecolor="white", linewidth=0.65, zorder=5)

    ax.annotate("TRACE", xy=(1438, 0.6840), xytext=(10, 3), textcoords="offset points",
                color=colors["trace"], fontsize=9.5, fontweight="bold", ha="left")
    ax.annotate("full ctx", xy=(79087, 0.4378), xytext=(-7, 12), textcoords="offset points",
                color="#333333", fontsize=7.0, ha="right")
    ax.annotate("memory\nsystems", xy=(8115, 0.5289), xytext=(-8, 12), textcoords="offset points",
                color="#333333", fontsize=7.0, ha="right")
    ax.annotate("raw /\nrerank", xy=(7990, 0.3044), xytext=(-10, -18), textcoords="offset points",
                color="#333333", fontsize=7.0, ha="right")
    ax.annotate("LLM\nrewrite", xy=(111, 0.3289), xytext=(6, 3), textcoords="offset points",
                color="#333333", fontsize=7.0, ha="left")
    ax.annotate(
        "+24.6 pp vs full ctx\n55.0x less context",
        xy=(36000, 0.682),
        ha="center",
        va="center",
        fontsize=6.4,
        color="#2f6f9f",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#9fb9cf", linewidth=0.65),
    )

    ax.set_xscale("log")
    ax.set_xlim(75, 105000)
    ax.set_ylim(0.15, 0.75)
    ax.set_xticks([100, 1000, 8000, 80000])
    ax.set_xticklabels(["100", "1K", "8K", "80K"])
    ax.set_yticks([0.2, 0.4, 0.6])
    ax.grid(True, which="major", axis="both", linestyle=":", linewidth=0.45, color="#d7dde2")
    ax.set_title("Accuracy-context frontier", loc="left", pad=5, fontweight="bold", fontsize=8.8)
    ax.set_xlabel("Reader context tokens (log)", fontsize=7.8)
    ax.set_ylabel("Accuracy", fontsize=7.8)
    ax.tick_params(axis="both", labelsize=7.2, pad=1.5)


def _load_contract_counts() -> tuple[list[str], list[str], dict[str, Counter]]:
    route_map = {
        "knowledge-update": "state resolution",
        "multi-session": "aggregation",
        "temporal-reasoning": "temporal grounding",
        "single-session-preference": "constraint extraction",
        "default": "lookup / prior act",
    }
    slice_order = [
        "knowledge-update",
        "multi-session",
        "single-session-assistant",
        "single-session-preference",
        "single-session-user",
        "temporal-reasoning",
    ]
    slice_labels = {
        "knowledge-update": "KU",
        "multi-session": "MS",
        "single-session-assistant": "Asst.",
        "single-session-preference": "Pref.",
        "single-session-user": "User",
        "temporal-reasoning": "Temp.",
    }
    contract_order = [
        "state resolution",
        "aggregation",
        "temporal grounding",
        "constraint extraction",
        "lookup / prior act",
    ]
    counts: dict[str, Counter] = defaultdict(Counter)
    with CONTRACT_JSONL.open() as f:
        for line in f:
            row = json.loads(line)
            slice_name = row["question_type"]
            contract = route_map[row["heuristic_route_label"]]
            counts[slice_name][contract] += 1
    return [slice_labels[s] for s in slice_order], contract_order, {s: counts[s] for s in slice_order}


def _plot_contract_distribution(ax) -> None:
    slice_labels, contract_order, counts = _load_contract_counts()
    slice_order = [
        "knowledge-update",
        "multi-session",
        "single-session-assistant",
        "single-session-preference",
        "single-session-user",
        "temporal-reasoning",
    ]
    colors = {
        "state resolution": "#1f6f96",
        "aggregation": "#70b7d4",
        "temporal grounding": "#c8dce8",
        "constraint extraction": "#d76f55",
        "lookup / prior act": "#8f979f",
    }
    x = np.arange(len(slice_order))
    bottom = np.zeros(len(slice_order))
    totals = np.array([sum(counts[s].values()) for s in slice_order], dtype=float)
    for contract in contract_order:
        vals = np.array([counts[s][contract] / totals[i] * 100.0 for i, s in enumerate(slice_order)])
        ax.bar(
            x,
            vals,
            bottom=bottom,
            color=colors[contract],
            width=0.72,
            edgecolor="white",
            linewidth=0.8,
            label=contract,
        )
        for i, val in enumerate(vals):
            if val >= 22:
                ax.text(
                    i,
                    bottom[i] + val / 2,
                    f"{val:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    color="white" if contract in {"state resolution", "constraint extraction", "lookup / prior act"} else "#1f2a30",
                    weight="bold",
                )
        bottom += vals

    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab}\n(n={int(totals[i])})" for i, lab in enumerate(slice_labels)])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True, axis="y", linestyle=":", linewidth=0.55, color="#d7dde2")
    ax.set_axisbelow(True)
    ax.set_ylabel("% of held-out examples")
    ax.set_title("(b) Reporting slices are not TRACE contract codes", loc="left", pad=8)
    ax.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        frameon=False,
        columnspacing=1.2,
        handlelength=1.2,
    )


def main() -> None:
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(8.7, 4.9))
    _plot_landscape(ax)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.16, top=0.91)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"trace_accuracy_context_landscape.{ext}"
        fig.savefig(out, bbox_inches="tight")
        print(f"[saved] {out}")

    fig_single, ax_single = plt.subplots(1, 1, figsize=(3.35, 2.35))
    _plot_landscape_singlecol(ax_single)
    fig_single.subplots_adjust(left=0.17, right=0.985, bottom=0.22, top=0.88)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"trace_accuracy_context_landscape_singlecol.{ext}"
        fig_single.savefig(out, bbox_inches="tight")
        print(f"[saved] {out}")

    fig2, ax2 = plt.subplots(1, 1, figsize=(8.7, 3.9))
    _plot_contract_distribution(ax2)
    fig2.subplots_adjust(left=0.085, right=0.985, bottom=0.30, top=0.90)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"trace_contract_policy_distribution.{ext}"
        fig2.savefig(out, bbox_inches="tight")
        print(f"[saved] {out}")


if __name__ == "__main__":
    main()
