from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compose_adaptive_task_router import classify_heuristic_v4


OUT_DIR = ROOT / "results" / "paper_freeze_20260521"
BUDGETS = [1024, 2048, 4096, 8192]


DATASETS = {
    "LongMemEval-S500": {
        "data": "data/processed/longmemeval_s_500.jsonl",
        "default_source": "compiler_v1",
        "route_source": "compiler_v2",
        "route": {"multi-session": "compiler_v2"},
        "sources": {
            "relevance_topk": "results/compiler_budget_curve_s500_judge/judged_relevance_topk_relevance_topk_k{budget}.jsonl",
            "routed_bec": "results/compiler_budget_curve_s500_judge/judged_routed_bec_routed_bec_k{budget}.jsonl",
            "compiler_v1": "results/compiler_budget_curve_s500_judge/judged_k{budget}_routed_compiler_count_claim_k{budget}.jsonl",
            "compiler_v2": "results/current_best_budget_curve_s500/current_best/k{budget}/cached_judged_current_best_k{budget}.jsonl",
            "oracle_like": "results/adaptive_task_router_s500/k{budget}/cached_judged_adaptive_task_router_k{budget}.jsonl",
        },
    },
    "LongMemEval-Mixed-Stress": {
        "data": "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl",
        "default_source": "versioned_update",
        "route_source": "current_best",
        "route": {"multi-session": "current_best"},
        "sources": {
            "relevance_topk": "results/current_best_budget_curve_mixed_stress_judge/judged_relevance_topk_relevance_topk_k{budget}.jsonl",
            "routed_bec": "results/current_best_budget_curve_mixed_stress_judge/judged_routed_bec_routed_bec_k{budget}.jsonl",
            "versioned_update": "results/current_best_budget_curve_mixed_stress_judge/judged_k{budget}_task_conditioned_memory_compiler_versioned_update_k{budget}.jsonl",
            "current_best": "results/current_best_budget_curve_mixed_stress/current_best/k{budget}/cached_judged_current_best_k{budget}.jsonl",
            "oracle_like": "results/current_best_budget_curve_mixed_stress/current_best/k{budget}/cached_judged_current_best_k{budget}.jsonl",
        },
    },
}

METHOD_ORDER = {
    "relevance_topk": 0,
    "routed_bec": 1,
    "TCMC_nonoracle_v4": 2,
    "oracle_like": 3,
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in read_jsonl(path)}


def correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    if "exact_match" in row:
        return 1.0 if float(row.get("exact_match") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def qtype(sample: dict[str, Any]) -> str:
    meta = sample.get("meta", {}) if isinstance(sample.get("meta", {}), dict) else {}
    return str(sample.get("question_type") or meta.get("question_type") or "unknown")


def avg(rows: list[dict[str, Any]], key: str) -> float | None:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if value not in (None, ""):
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                pass
    if not values:
        return None
    return sum(values) / len(values)


def compose_tcmc(dataset_name: str, config: dict[str, Any], budget: int) -> Path:
    data = load_map(ROOT / config["data"])
    sources = {
        name: load_map(ROOT / template.format(budget=budget))
        for name, template in config["sources"].items()
        if name not in {"relevance_topk", "routed_bec", "oracle_like"}
    }
    out_path = OUT_DIR / "budget_curve_sources" / dataset_name.replace(" ", "_").replace("-", "_") / f"tcmc_nonoracle_v4_k{budget}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for qid, sample in data.items():
        route_label, route_reason = classify_heuristic_v4(sample)
        source_name = config["route"].get(route_label, config["default_source"])
        row = dict(sources[source_name][qid])
        row["method"] = "TCMC_nonoracle_v4"
        row["budget"] = str(budget)
        row["adaptive_source"] = source_name
        row["adaptive_route_label"] = route_label
        row["adaptive_route_reason"] = route_reason
        row["adaptive_route_mode"] = "heuristic_v4"
        rows.append(row)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


def summarize(dataset_name: str, data_path: str, method: str, budget: int, pred_path: Path) -> dict[str, Any]:
    data = load_map(ROOT / data_path)
    preds = load_map(pred_path)
    qids = sorted(set(data) & set(preds))
    scores = [correct(preds[qid]) for qid in qids]
    by_type: dict[str, list[float]] = defaultdict(list)
    for qid in qids:
        by_type[qtype(data[qid])].append(correct(preds[qid]))
    rows = [preds[qid] for qid in qids]
    return {
        "dataset": dataset_name,
        "method": method,
        "budget": budget,
        "n": len(qids),
        "overall": sum(scores) / len(scores) if scores else 0.0,
        "knowledge-update": sum(by_type["knowledge-update"]) / len(by_type["knowledge-update"]) if by_type["knowledge-update"] else "",
        "multi-session": sum(by_type["multi-session"]) / len(by_type["multi-session"]) if by_type["multi-session"] else "",
        "temporal-reasoning": sum(by_type["temporal-reasoning"]) / len(by_type["temporal-reasoning"]) if by_type["temporal-reasoning"] else "",
        "avg_rendered_memory_tokens": avg(rows, "rendered_memory_tokens"),
        "avg_estimated_input_tokens": avg(rows, "estimated_input_tokens"),
        "path": str(pred_path.relative_to(ROOT)),
    }


def fmt(value: Any) -> str:
    if value in (None, ""):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_outputs(rows: list[dict[str, Any]]) -> None:
    csv_path = OUT_DIR / "tcmc_v4_budget_curve.csv"
    md_path = OUT_DIR / "tcmc_v4_budget_curve.md"
    fields = [
        "dataset",
        "method",
        "budget",
        "n",
        "overall",
        "knowledge-update",
        "multi-session",
        "temporal-reasoning",
        "avg_rendered_memory_tokens",
        "avg_estimated_input_tokens",
        "path",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: fmt(row.get(field, "")) for field in fields})

    lines = [
        "# TCMC v4 Budget Curve",
        "",
        "| Dataset | Method | Budget | n | Overall | KU | MS | Temporal | Avg Input Tokens |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["dataset"]),
                    str(row["method"]),
                    str(row["budget"]),
                    str(row["n"]),
                    fmt(row["overall"]),
                    fmt(row["knowledge-update"]),
                    fmt(row["multi-session"]),
                    fmt(row["temporal-reasoning"]),
                    fmt(row["avg_estimated_input_tokens"]),
                ]
            )
            + " |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {csv_path}")
    print(f"[saved] {md_path}")


def write_plot(rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("[skip] matplotlib not installed")
        return

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    datasets = list(DATASETS)
    fig, axes = plt.subplots(1, len(datasets), figsize=(10.8, 3.8), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    labels = {
        "relevance_topk": "relevance top-k",
        "routed_bec": "budgeted coverage",
        "TCMC_nonoracle_v4": "RC-TCMC",
        "oracle_like": "oracle-like route",
    }
    colors = {
        "relevance_topk": "#6b7280",
        "routed_bec": "#94a3b8",
        "TCMC_nonoracle_v4": "#0f766e",
        "oracle_like": "#111827",
    }
    linestyles = {
        "relevance_topk": "-",
        "routed_bec": "-",
        "TCMC_nonoracle_v4": "-",
        "oracle_like": "--",
    }
    markers = {
        "relevance_topk": "o",
        "routed_bec": "s",
        "TCMC_nonoracle_v4": "o",
        "oracle_like": "^",
    }
    for ax, dataset in zip(axes, datasets):
        subset = [row for row in rows if row["dataset"] == dataset]
        for method in sorted({row["method"] for row in subset}, key=lambda x: METHOD_ORDER.get(x, 99)):
            pairs = sorted((int(row["budget"]), float(row["overall"])) for row in subset if row["method"] == method)
            ax.plot(
                [p[0] for p in pairs],
                [p[1] for p in pairs],
                marker=markers.get(method, "o"),
                linewidth=2.3 if method == "TCMC_nonoracle_v4" else 1.8,
                color=colors.get(method),
                linestyle=linestyles.get(method, "-"),
                label=labels.get(method, method),
            )
        ax.set_title(dataset, fontsize=11, fontweight="bold")
        ax.set_xlabel("Token budget")
        ax.grid(True, axis="y", alpha=0.22, linewidth=0.7)
        ax.set_xticks(BUDGETS)
    axes[0].set_ylabel("Semantic judge accuracy")
    axes[0].set_ylim(0, 0.75)
    axes[-1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    png_path = OUT_DIR / "tcmc_v4_budget_curve.png"
    pdf_path = ROOT / "paper" / "figures" / "rc_tcmc_budget_curve.pdf"
    paper_png_path = ROOT / "paper" / "figures" / "rc_tcmc_budget_curve.png"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=260, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(paper_png_path, dpi=260, bbox_inches="tight")
    print(f"[saved] {png_path}")
    print(f"[saved] {pdf_path}")
    print(f"[saved] {paper_png_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for dataset_name, config in DATASETS.items():
        for budget in BUDGETS:
            tcmc_path = compose_tcmc(dataset_name, config, budget)
            method_paths = {
                "relevance_topk": ROOT / config["sources"]["relevance_topk"].format(budget=budget),
                "routed_bec": ROOT / config["sources"]["routed_bec"].format(budget=budget),
                "TCMC_nonoracle_v4": tcmc_path,
                "oracle_like": ROOT / config["sources"]["oracle_like"].format(budget=budget),
            }
            for method, path in method_paths.items():
                rows.append(summarize(dataset_name, config["data"], method, budget, path))
    rows.sort(key=lambda row: (row["dataset"], int(row["budget"]), METHOD_ORDER.get(row["method"], 99)))
    write_outputs(rows)
    write_plot(rows)


if __name__ == "__main__":
    main()
