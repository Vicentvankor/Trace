from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "paper_freeze_20260521"

LOCOMO_NAMES = {
    "1": "locomo_single_hop",
    "2": "locomo_temporal",
    "3": "locomo_multi_hop",
    "4": "locomo_open_domain",
    "5": "locomo_adversarial_or_abstention",
}

COMPONENTS = [
    ("LongMemEval-S500", "data/processed/longmemeval_s_500.jsonl", "0_relevance_selection", "Relevance top-k under token budget.", "results/compiler_budget_curve_s500_judge/judged_relevance_topk_relevance_topk_k4096.jsonl"),
    ("LongMemEval-S500", "data/processed/longmemeval_s_500.jsonl", "1_budgeted_evidence_coverage", "Budgeted evidence coverage with routed composition.", "results/compiler_budget_curve_s500_judge/judged_routed_bec_routed_bec_k4096.jsonl"),
    ("LongMemEval-S500", "data/processed/longmemeval_s_500.jsonl", "2_task_conditioned_compiler", "Task-conditioned compiler before adaptive non-oracle routing.", "results/compiler_budget_curve_s500_judge/judged_k4096_routed_compiler_count_claim_k4096.jsonl"),
    ("LongMemEval-S500", "data/processed/longmemeval_s_500.jsonl", "3_plus_slot_and_versioned_readout", "Compiler v2 with slot operators and versioned update readout.", "results/current_best_budget_curve_s500/current_best/k4096/cached_judged_current_best_k4096.jsonl"),
    ("LongMemEval-S500", "data/processed/longmemeval_s_500.jsonl", "4_nonoracle_router_v4", "Deployable heuristic router v4.", "results/nonoracle_adaptive_router_s500/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl"),
    ("LongMemEval-S500", "data/processed/longmemeval_s_500.jsonl", "5_oracle_like_router", "Oracle-like routing upper bound.", "results/adaptive_task_router_s500/k4096/cached_judged_adaptive_task_router_k4096.jsonl"),
    ("LongMemEval-Mixed-Stress", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl", "0_relevance_selection", "Relevance top-k under token budget.", "results/current_best_budget_curve_mixed_stress_judge/judged_relevance_topk_relevance_topk_k4096.jsonl"),
    ("LongMemEval-Mixed-Stress", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl", "1_budgeted_evidence_coverage", "Budgeted evidence coverage with routed composition.", "results/current_best_budget_curve_mixed_stress_judge/judged_routed_bec_routed_bec_k4096.jsonl"),
    ("LongMemEval-Mixed-Stress", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl", "2_task_conditioned_compiler_v1", "Task-conditioned compiler before versioned update.", "results/versioned_update_mixed_stress_k4096/judge/judged_frozen_compiler_mixed_temporal_stress_clean_det_k4096_task_conditioned_memory_compiler_k4096.jsonl"),
    ("LongMemEval-Mixed-Stress", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl", "3_plus_versioned_update", "Adds versioned/latest evidence readout for knowledge updates.", "results/versioned_update_mixed_stress_k4096/judge/judged_versioned_update_mixed_stress_k4096_compiler_plus_versioned_update_k4096.jsonl"),
    ("LongMemEval-Mixed-Stress", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl", "4_plus_slot_operators", "Adds slot/table operators and compiler v2 readout.", "results/current_best_budget_curve_mixed_stress_judge/judged_k4096_task_conditioned_memory_compiler_versioned_update_k4096.jsonl"),
    ("LongMemEval-Mixed-Stress", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl", "5_plus_multi_session_router", "Adds conservative multi-session operator router.", "results/current_best_budget_curve_mixed_stress/current_best/k4096/cached_judged_current_best_k4096.jsonl"),
    ("LongMemEval-Mixed-Stress", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl", "6_nonoracle_router_v4", "Deployable heuristic router v4.", "results/nonoracle_adaptive_router_mixed_stress/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl"),
    ("LoCoMo-QA500", "data/processed/locomo_qa_500_with_dates.jsonl", "0_routed_bec", "Budgeted evidence coverage fallback on LoCoMo.", "results/locomo_qa500_with_dates_baselines_k4096_judge/judged_locomo_qa500_with_dates_baselines_k4096_routed_bec_k4096.jsonl"),
    ("LoCoMo-QA500", "data/processed/locomo_qa_500_with_dates.jsonl", "1_temporal_router", "First non-oracle temporal duration/router extension.", "results/nonoracle_locomo_router_qa500/k4096/cached_judged_nonoracle_locomo_router_v3_k4096.jsonl"),
    ("LoCoMo-QA500", "data/processed/locomo_qa_500_with_dates.jsonl", "2_entity_event_graph_gate_v1", "Non-oracle entity-event graph gate before temporal-only prompt.", "results/entity_event_graph_reader_gated/cached_judged_tcmc_plus_when_howlong_entity_event_graph_gate_b512.jsonl"),
    ("LoCoMo-QA500", "data/processed/locomo_qa_500_with_dates.jsonl", "3_temporal_entity_event_graph_gate_v2", "Temporal-only entity-event graph gate with relative-time reader.", "results/entity_event_graph_reader_temporal_gate_v2/cached_judged_tcmc_plus_temporal_graph_gate_v2_b512.jsonl"),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    if "exact_match" in row:
        return 1.0 if float(row.get("exact_match") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def qtype(row: dict[str, Any]) -> str:
    meta = row.get("meta", {}) if isinstance(row.get("meta", {}), dict) else {}
    if meta.get("locomo_category") is not None:
        return LOCOMO_NAMES.get(str(meta.get("locomo_category")), "locomo_unknown")
    return str(row.get("question_type") or meta.get("question_type") or "unknown")


def load_groups(data_path: str) -> dict[str, str]:
    return {str(row["qid"]): qtype(row) for row in read_jsonl(ROOT / data_path)}


def load_scores(path: str) -> dict[str, float]:
    return {str(row["qid"]): correct(row) for row in read_jsonl(ROOT / path)}


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key, value in list(out.items()):
                if isinstance(value, float):
                    out[key] = f"{value:.4f}"
            writer.writerow(out)


def write_md(path: Path, title: str, rows: list[dict[str, Any]], fields: list[str]) -> None:
    lines = [f"# {title}", "", "| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for row in rows:
        values = []
        for field in fields:
            value = row.get(field, "")
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    table_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    group_cache: dict[str, dict[str, str]] = {}

    for dataset, data, component, description, path in COMPONENTS:
        groups = group_cache.setdefault(data, load_groups(data))
        scores = load_scores(path)
        qids = sorted(set(groups) & set(scores))
        by_type: dict[str, list[float]] = defaultdict(list)
        for qid in qids:
            by_type[groups[qid]].append(scores[qid])
        table_rows.append(
            {
                "dataset": dataset,
                "component": component,
                "n": len(qids),
                "overall": mean([scores[qid] for qid in qids]),
                "knowledge_update": mean(by_type["knowledge-update"]),
                "multi_session": mean(by_type["multi-session"]),
                "temporal": mean(by_type["temporal-reasoning"]),
                "locomo_single_hop": mean(by_type["locomo_single_hop"]),
                "locomo_temporal": mean(by_type["locomo_temporal"]),
                "locomo_multi_hop": mean(by_type["locomo_multi_hop"]),
                "locomo_open_domain": mean(by_type["locomo_open_domain"]),
                "description": description,
                "path": path,
            }
        )
        by_dataset[dataset].append({"component": component, "scores": scores})

    for dataset, items in by_dataset.items():
        previous: dict[str, Any] | None = None
        for item in sorted(items, key=lambda row: row["component"]):
            if previous is None:
                previous = item
                continue
            qids = sorted(set(previous["scores"]) & set(item["scores"]))
            diffs = [item["scores"][qid] - previous["scores"][qid] for qid in qids]
            pair_rows.append(
                {
                    "dataset": dataset,
                    "from_component": previous["component"],
                    "to_component": item["component"],
                    "n": len(qids),
                    "delta": mean(diffs),
                    "wins": sum(1 for diff in diffs if diff > 0),
                    "losses": sum(1 for diff in diffs if diff < 0),
                    "ties": sum(1 for diff in diffs if diff == 0),
                }
            )
            previous = item

    table_fields = [
        "dataset",
        "component",
        "n",
        "overall",
        "knowledge_update",
        "multi_session",
        "temporal",
        "locomo_single_hop",
        "locomo_temporal",
        "locomo_multi_hop",
        "locomo_open_domain",
        "description",
        "path",
    ]
    pair_fields = ["dataset", "from_component", "to_component", "n", "delta", "wins", "losses", "ties"]
    write_csv(OUT_DIR / "component_ablation_table.csv", table_rows, table_fields)
    write_md(OUT_DIR / "component_ablation_table.md", "Component Ablation Table", table_rows, table_fields[:-1])
    write_csv(OUT_DIR / "component_ablation_pairwise.csv", pair_rows, pair_fields)
    write_md(OUT_DIR / "component_ablation_pairwise.md", "Component Ablation Pairwise Deltas", pair_rows, pair_fields)
    print(f"[saved] {OUT_DIR / 'component_ablation_table.csv'}")
    print(f"[saved] {OUT_DIR / 'component_ablation_table.md'}")
    print(f"[saved] {OUT_DIR / 'component_ablation_pairwise.csv'}")
    print(f"[saved] {OUT_DIR / 'component_ablation_pairwise.md'}")


if __name__ == "__main__":
    main()
