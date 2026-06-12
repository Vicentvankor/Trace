from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "results" / "trace_rd_physical_clean_full500_20260603"
FIG_DIR = ROOT / "paper" / "figures"

NAVY = "#1f4e79"
BLUE = "#3b82b6"
TEAL = "#0f766e"
AMBER = "#c47f1a"
GRAY = "#6b7280"
LIGHT_GRAY = "#e5e7eb"
INK = "#111827"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sec(row: dict[str, str], key: str) -> float:
    return float(row[key]) / 1000.0


def setup() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_component_scaling(ax) -> None:
    rows = read_csv(RESULT_ROOT / "icde_system_scaling" / "s500_repro30_trace_system_scaling_by_size.csv")
    rows = [r for r in rows if r["candidate_cap"] == "32"]
    rows.sort(key=lambda r: int(r["memory_size"]))

    labels = [r["memory_size"] for r in rows]
    access = [sec(r, "avg_access_path_ms") for r in rows]
    rd = [sec(r, "avg_rd_selection_ms") for r in rows]
    render = [sec(r, "avg_render_ms") for r in rows]
    route = [sec(r, "avg_route_ms") for r in rows]
    xs = list(range(len(rows)))

    ax.bar(xs, access, color=BLUE, label="candidate access", width=0.66)
    bottom = access[:]
    ax.bar(xs, rd, bottom=bottom, color=TEAL, label="RD selection", width=0.66)
    bottom = [a + b for a, b in zip(bottom, rd)]
    ax.bar(xs, render, bottom=bottom, color=AMBER, label="render", width=0.66)
    bottom = [a + b for a, b in zip(bottom, render)]
    ax.bar(xs, route, bottom=bottom, color=LIGHT_GRAY, edgecolor=GRAY, linewidth=0.4, label="contract policy", width=0.66)

    totals = [sec(r, "avg_total_compile_ms") for r in rows]
    for x, total in zip(xs, totals):
        ax.text(x, total + 0.08, f"{total:.2f}s", ha="center", va="bottom", fontsize=7.6, color=INK)

    ax.set_title("Compile-time components", fontsize=10.5, fontweight="bold", pad=7)
    ax.set_ylabel("query-time compile cost (s)")
    ax.set_xlabel("memory records per query")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(totals) * 1.22)
    ax.grid(True, axis="y", alpha=0.22, linewidth=0.7)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=7.2, handlelength=1.0, columnspacing=0.8)


def plot_index_interaction(ax) -> None:
    rows = read_csv(RESULT_ROOT / "icde_index_interaction" / "s500_index30_trace_index_interaction_summary.csv")
    by_path: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_path.setdefault(row["access_path"], []).append(row)
    for path_rows in by_path.values():
        path_rows.sort(key=lambda r: int(r["memory_size"]))

    styles = {
        "no_index_scan": ("no index scan", GRAY, "o"),
        "inverted_index": ("inverted index", TEAL, "s"),
    }
    for key in ("no_index_scan", "inverted_index"):
        path_rows = by_path[key]
        xs = [int(r["memory_size"]) for r in path_rows]
        ys = [sec(r, "avg_total_compile_ms_excluding_build") for r in path_rows]
        label, color, marker = styles[key]
        ax.plot(xs, ys, label=label, color=color, marker=marker, linewidth=2.2, markersize=4.8)

    ax.set_xscale("log")
    ax.set_title("Access-path interaction", fontsize=10.5, fontweight="bold", pad=7)
    ax.set_xlabel("memory records per query")
    ax.set_ylabel("query-time compile cost (s)")
    ax.set_xticks([100, 500, 2500, 10000])
    ax.set_xticklabels(["100", "500", "2.5K", "10K"])
    ax.set_ylim(0, 21)
    ax.grid(True, axis="y", alpha=0.22, linewidth=0.7)
    ax.grid(True, axis="x", alpha=0.08, linewidth=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    ax.annotate(
        "10K: 19.26s → 1.68s",
        xy=(10000, 1.6828),
        xytext=(1850, 8.0),
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.1},
        fontsize=8.4,
        color=TEAL,
        ha="left",
    )


def main() -> None:
    import matplotlib.pyplot as plt

    setup()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.05))
    plot_component_scaling(axes[0])
    plot_index_interaction(axes[1])
    fig.tight_layout(w_pad=2.2)

    for ext in ("pdf", "png"):
        out = FIG_DIR / f"trace_system_scaling_cost.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=260 if ext == "png" else None)
        print(f"[saved] {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
