from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "paper_freeze_20260521"

LONGMEM_TYPES = [
    "knowledge-update",
    "multi-session",
    "single-session-assistant",
    "single-session-preference",
    "single-session-user",
    "temporal-reasoning",
]

LOCOMO_NAMES = {
    "1": "locomo_single_hop",
    "2": "locomo_temporal",
    "3": "locomo_multi_hop",
    "4": "locomo_open_domain",
    "5": "locomo_adversarial_or_abstention",
}


MAIN_ENTRIES = [
    {
        "dataset": "LongMemEval-S500",
        "data": "data/processed/longmemeval_s_500.jsonl",
        "method": "relevance_topk",
        "role": "baseline",
        "path": "results/compiler_budget_curve_s500_judge/judged_relevance_topk_relevance_topk_k4096.jsonl",
    },
    {
        "dataset": "LongMemEval-S500",
        "data": "data/processed/longmemeval_s_500.jsonl",
        "method": "routed_bec",
        "role": "baseline",
        "path": "results/compiler_budget_curve_s500_judge/judged_routed_bec_routed_bec_k4096.jsonl",
    },
    {
        "dataset": "LongMemEval-S500",
        "data": "data/processed/longmemeval_s_500.jsonl",
        "method": "compiler_v1",
        "role": "ablation",
        "path": "results/compiler_budget_curve_s500_judge/judged_k4096_routed_compiler_count_claim_k4096.jsonl",
    },
    {
        "dataset": "LongMemEval-S500",
        "data": "data/processed/longmemeval_s_500.jsonl",
        "method": "compiler_v2",
        "role": "ablation",
        "path": "results/current_best_budget_curve_s500/current_best/k4096/cached_judged_current_best_k4096.jsonl",
    },
    {
        "dataset": "LongMemEval-S500",
        "data": "data/processed/longmemeval_s_500.jsonl",
        "method": "TCMC_nonoracle",
        "role": "deployable",
        "path": "results/nonoracle_adaptive_router_s500/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl",
    },
    {
        "dataset": "LongMemEval-S500",
        "data": "data/processed/longmemeval_s_500.jsonl",
        "method": "TCMC_oracle_adaptive",
        "role": "oracle_upper_bound",
        "path": "results/adaptive_task_router_s500/k4096/cached_judged_adaptive_task_router_k4096.jsonl",
    },
    {
        "dataset": "LongMemEval-Mixed-Stress",
        "data": "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl",
        "method": "relevance_topk",
        "role": "baseline",
        "path": "results/current_best_budget_curve_mixed_stress_judge/judged_relevance_topk_relevance_topk_k4096.jsonl",
    },
    {
        "dataset": "LongMemEval-Mixed-Stress",
        "data": "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl",
        "method": "routed_bec",
        "role": "baseline",
        "path": "results/current_best_budget_curve_mixed_stress_judge/judged_routed_bec_routed_bec_k4096.jsonl",
    },
    {
        "dataset": "LongMemEval-Mixed-Stress",
        "data": "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl",
        "method": "compiler_v1",
        "role": "ablation",
        "path": "results/versioned_update_mixed_stress_k4096/judge/judged_frozen_compiler_mixed_temporal_stress_clean_det_k4096_task_conditioned_memory_compiler_k4096.jsonl",
    },
    {
        "dataset": "LongMemEval-Mixed-Stress",
        "data": "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl",
        "method": "compiler_v2",
        "role": "ablation",
        "path": "results/current_best_budget_curve_mixed_stress_judge/judged_k4096_task_conditioned_memory_compiler_versioned_update_k4096.jsonl",
    },
    {
        "dataset": "LongMemEval-Mixed-Stress",
        "data": "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl",
        "method": "TCMC_nonoracle",
        "role": "deployable",
        "path": "results/nonoracle_adaptive_router_mixed_stress/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl",
    },
    {
        "dataset": "LongMemEval-Mixed-Stress",
        "data": "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl",
        "method": "current_best_oracle_like",
        "role": "oracle_like_upper_bound",
        "path": "results/current_best_budget_curve_mixed_stress/current_best/k4096/cached_judged_current_best_k4096.jsonl",
    },
    {
        "dataset": "LoCoMo-QA500",
        "data": "data/processed/locomo_qa_500_with_dates.jsonl",
        "method": "routed_bec",
        "role": "baseline",
        "path": "results/locomo_qa500_with_dates_baselines_k4096_judge/judged_locomo_qa500_with_dates_baselines_k4096_routed_bec_k4096.jsonl",
    },
    {
        "dataset": "LoCoMo-QA500",
        "data": "data/processed/locomo_qa_500_with_dates.jsonl",
        "method": "temporal_duration_oracle_route",
        "role": "oracle_upper_bound",
        "path": "results/locomo_qa500_compiler_relative_time_duration_k4096_cachedbase_judge/judged_locomo_qa500_compiler_relative_time_duration_k4096_cachedbase_task_conditioned_memory_compiler_locomo_duration_k4096.jsonl",
    },
    {
        "dataset": "LoCoMo-QA500",
        "data": "data/processed/locomo_qa_500_with_dates.jsonl",
        "method": "TCMC_nonoracle_temporal_router",
        "role": "ablation",
        "path": "results/nonoracle_locomo_router_qa500/k4096/cached_judged_nonoracle_locomo_router_v3_k4096.jsonl",
    },
    {
        "dataset": "LoCoMo-QA500",
        "data": "data/processed/locomo_qa_500_with_dates.jsonl",
        "method": "TCMC_temporal_entity_event_graph_gate_v2",
        "role": "deployable",
        "path": "results/entity_event_graph_reader_temporal_gate_v2/cached_judged_tcmc_plus_temporal_graph_gate_v2_b512.jsonl",
    },
]


ABLATION_ENTRIES = [
    ("0_relevance_topk", "results/current_best_budget_curve_mixed_stress_judge/judged_relevance_topk_relevance_topk_k4096.jsonl", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl"),
    ("1_budgeted_evidence_coverage", "results/current_best_budget_curve_mixed_stress_judge/judged_routed_bec_routed_bec_k4096.jsonl", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl"),
    ("2_task_conditioned_compiler_v1", "results/versioned_update_mixed_stress_k4096/judge/judged_frozen_compiler_mixed_temporal_stress_clean_det_k4096_task_conditioned_memory_compiler_k4096.jsonl", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl"),
    ("3_plus_versioned_update", "results/versioned_update_mixed_stress_k4096/judge/judged_versioned_update_mixed_stress_k4096_compiler_plus_versioned_update_k4096.jsonl", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl"),
    ("4_compiler_v2", "results/current_best_budget_curve_mixed_stress_judge/judged_k4096_task_conditioned_memory_compiler_versioned_update_k4096.jsonl", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl"),
    ("5_current_best_oracle_like", "results/current_best_budget_curve_mixed_stress/current_best/k4096/cached_judged_current_best_k4096.jsonl", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl"),
    ("6_TCMC_nonoracle", "results/nonoracle_adaptive_router_mixed_stress/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl", "data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl"),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_sample_groups(path_text: str | None) -> dict[str, str]:
    if not path_text:
        return {}
    path = ROOT / path_text
    if not path.exists():
        return {}
    groups: dict[str, str] = {}
    for row in read_jsonl(path):
        qid = str(row.get("qid", ""))
        meta = row.get("meta", {}) if isinstance(row.get("meta", {}), dict) else {}
        if meta.get("locomo_category") is not None:
            groups[qid] = LOCOMO_NAMES.get(str(meta.get("locomo_category")), "locomo_unknown")
        else:
            groups[qid] = str(row.get("question_type") or meta.get("question_type") or "unknown")
    return groups


def correctness(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    if "exact_match" in row:
        return 1.0 if float(row.get("exact_match") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def question_group(row: dict[str, Any], sample_groups: dict[str, str]) -> str:
    qid = str(row.get("qid", ""))
    if qid in sample_groups:
        return sample_groups[qid]
    meta = row.get("meta", {}) if isinstance(row.get("meta", {}), dict) else {}
    if meta.get("locomo_category") is not None:
        return LOCOMO_NAMES.get(str(meta.get("locomo_category")), "locomo_unknown")
    return str(row.get("question_type") or meta.get("question_type") or "unknown")


def avg_number(rows: list[dict[str, Any]], keys: list[str]) -> str:
    values: list[float] = []
    for row in rows:
        for key in keys:
            value = row.get(key)
            if value not in (None, ""):
                try:
                    values.append(float(value))
                    break
                except (TypeError, ValueError):
                    pass
    return f"{mean(values):.2f}" if values else ""


def summarize(path_text: str, data_text: str | None = None) -> dict[str, Any]:
    path = ROOT / path_text
    rows = read_jsonl(path)
    sample_groups = load_sample_groups(data_text)
    scores = [correctness(row) for row in rows]
    by_group: dict[str, list[float]] = defaultdict(list)
    for row, score in zip(rows, scores):
        by_group[question_group(row, sample_groups)].append(score)

    out: dict[str, Any] = {
        "n": len(rows),
        "overall": mean(scores),
        "avg_selected": avg_number(rows, ["num_selected", "selected_count"]),
        "avg_rendered_memory_tokens": avg_number(rows, ["rendered_memory_tokens", "selected_memory_tokens"]),
        "avg_estimated_input_tokens": avg_number(rows, ["estimated_input_tokens", "input_tokens"]),
    }
    for name in LONGMEM_TYPES:
        out[name] = mean(by_group[name])
        out[f"{name}_n"] = len(by_group[name])
    for name in LOCOMO_NAMES.values():
        out[name] = mean(by_group[name])
        out[f"{name}_n"] = len(by_group[name])
    return out


def fmt(value: Any) -> str:
    if value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row.get(key, "")) for key in fields})


def write_md_table(path: Path, title: str, rows: list[dict[str, Any]], fields: list[str]) -> None:
    labels = {
        "dataset": "Dataset",
        "method": "Method",
        "role": "Role",
        "n": "n",
        "overall": "Overall",
        "knowledge-update": "KU",
        "multi-session": "MS",
        "temporal-reasoning": "Temporal",
        "single-session-assistant": "Asst",
        "single-session-preference": "Pref",
        "single-session-user": "User",
        "locomo_single_hop": "LoCoMo Single",
        "locomo_temporal": "LoCoMo Temporal",
        "locomo_multi_hop": "LoCoMo Multi",
        "locomo_open_domain": "LoCoMo Open",
        "avg_rendered_memory_tokens": "Avg Memory Tokens",
        "avg_estimated_input_tokens": "Avg Input Tokens",
        "delta_overall": "Delta",
        "path": "Path",
    }
    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(labels.get(field, field) for field in fields) + " |")
    lines.append("| " + " | ".join("---:" if field not in {"dataset", "method", "role", "path"} else "---" for field in fields) + " |")
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(field, "")) for field in fields) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_main_table() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in MAIN_ENTRIES:
        row = {**entry, **summarize(entry["path"], entry.get("data"))}
        rows.append(row)
    return rows


def build_ablation_table() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    prev: dict[str, Any] | None = None
    for idx, (method, path, data) in enumerate(ABLATION_ENTRIES):
        row = {
            "stage": idx,
            "dataset": "LongMemEval-Mixed-Stress",
            "method": method,
            "path": path,
            **summarize(path, data),
        }
        row["delta_overall"] = 0.0 if prev is None else row["overall"] - float(prev["overall"])
        rows.append(row)
        prev = row
    return rows


def build_manifest(main_rows: list[dict[str, Any]], ablation_rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "freeze_date": "2026-05-21",
        "frozen_methods": {
            "TCMC_nonoracle": {
                "description": "Deployable heuristic task router over frozen compiler branches.",
                "s500_path": "results/nonoracle_adaptive_router_s500/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl",
                "mixed_stress_path": "results/nonoracle_adaptive_router_mixed_stress/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl",
                "locomo_path": "results/entity_event_graph_reader_temporal_gate_v2/cached_judged_tcmc_plus_temporal_graph_gate_v2_b512.jsonl",
            },
            "current_best_oracle_like": {
                "description": "Upper-bound / oracle-like adaptive composition used for development, not deployable as-is.",
                "s500_path": "results/adaptive_task_router_s500/k4096/cached_judged_adaptive_task_router_k4096.jsonl",
                "mixed_stress_path": "results/current_best_budget_curve_mixed_stress/current_best/k4096/cached_judged_current_best_k4096.jsonl",
            },
        },
        "main_table_rows": len(main_rows),
        "ablation_rows": len(ablation_rows),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main_rows = build_main_table()
    ablation_rows = build_ablation_table()

    main_fields = [
        "dataset",
        "method",
        "role",
        "n",
        "overall",
        "knowledge-update",
        "multi-session",
        "temporal-reasoning",
        "single-session-assistant",
        "single-session-preference",
        "single-session-user",
        "locomo_single_hop",
        "locomo_temporal",
        "locomo_multi_hop",
        "locomo_open_domain",
        "avg_rendered_memory_tokens",
        "avg_estimated_input_tokens",
        "path",
    ]
    ablation_fields = [
        "stage",
        "dataset",
        "method",
        "n",
        "overall",
        "delta_overall",
        "knowledge-update",
        "multi-session",
        "avg_rendered_memory_tokens",
        "avg_estimated_input_tokens",
        "path",
    ]

    write_csv(OUT_DIR / "final_main_table.csv", main_rows, main_fields)
    write_md_table(OUT_DIR / "final_main_table.md", "Final Main Table Freeze", main_rows, main_fields[:-1])
    write_csv(OUT_DIR / "final_ablation_table.csv", ablation_rows, ablation_fields)
    write_md_table(OUT_DIR / "final_ablation_table.md", "Final Ablation Table Freeze", ablation_rows, ablation_fields[:-1])

    manifest = build_manifest(main_rows, ablation_rows)
    (OUT_DIR / "method_freeze_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[saved] {OUT_DIR / 'method_freeze_manifest.json'}")
    print(f"[saved] {OUT_DIR / 'final_main_table.csv'}")
    print(f"[saved] {OUT_DIR / 'final_main_table.md'}")
    print(f"[saved] {OUT_DIR / 'final_ablation_table.csv'}")
    print(f"[saved] {OUT_DIR / 'final_ablation_table.md'}")


if __name__ == "__main__":
    main()
