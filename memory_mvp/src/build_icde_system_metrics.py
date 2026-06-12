#!/usr/bin/env python3
"""Build ICDE-oriented TRACE system metrics from frozen full-500 artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_RUNS = {
    "s500_full500": "results/trace_rd_physical_clean_full500_20260603/s500_full500_fresh_codebook_v12_ku_ms_temp/judged_trace_rd_physical_codebook_v12_ku_ms_temp.jsonl",
    "m500": "results/trace_rd_physical_clean_full500_20260603/m500_fresh_codebook_v12_ku_ms_temp/judged_trace_rd_physical_codebook_v12_ku_ms_temp.jsonl",
    "o500": "results/trace_rd_physical_clean_full500_20260603/o500_temporal_v4_datefix/judged_temporal_event_operator_top4.jsonl",
    "locomo_qa500": "results/trace_rd_physical_clean_full500_20260603/locomo_v13_1_set_distortion_event_safe/judged_locomo_v13_1_set_distortion_event_safe.jsonl",
}

ABLATION_RUNS = {
    "s500_clean_rd": "results/trace_rd_physical_clean_full500_20260603/s500_full500/judged_trace_rd_physical_v1_k4096.jsonl",
    "s500_codebook_v12": "results/trace_rd_physical_clean_full500_20260603/s500_full500_fresh_codebook_v12_ku_ms_temp/judged_trace_rd_physical_codebook_v12_ku_ms_temp.jsonl",
    "m500_clean_rd": "results/trace_rd_physical_clean_full500_20260603/m500/judged_trace_rd_physical_v1_k4096.jsonl",
    "m500_codebook_v12": "results/trace_rd_physical_clean_full500_20260603/m500_fresh_codebook_v12_ku_ms_temp/judged_trace_rd_physical_codebook_v12_ku_ms_temp.jsonl",
    "o500_clean_rd": "results/trace_rd_physical_clean_full500_20260603/o500/judged_trace_rd_physical_v1_k4096.jsonl",
    "o500_temporal_datefix": "results/trace_rd_physical_clean_full500_20260603/o500_temporal_v4_datefix/judged_temporal_event_operator_top4.jsonl",
    "locomo_clean_rd": "results/trace_rd_physical_clean_full500_20260603/locomo_qa500/judged_trace_rd_physical_v1_k4096.jsonl",
    "locomo_graph_set_entity": "results/trace_rd_physical_clean_full500_20260603/locomo_v12_entity_property_balanced_safe_v2/judged_locomo_v12_entity_property_balanced_safe_v2.jsonl",
    "locomo_graph_set_entity_relation": "results/trace_rd_physical_clean_full500_20260603/locomo_v12_graph_set_entity_relation_codebook_v3/judged_locomo_v12_graph_set_entity_relation_codebook_v3.jsonl",
    "locomo_event_safe_distortion_gate": "results/trace_rd_physical_clean_full500_20260603/locomo_v13_1_set_distortion_event_safe/judged_locomo_v13_1_set_distortion_event_safe.jsonl",
}

OPERATOR_FLAGS = [
    "comparator_used",
    "typed_aggregation_policy_used",
    "multi_session_operator_policy_used",
    "assistant_span_operator_used",
    "count_claim_policy_used",
    "count_slot_policy_used",
    "duration_slot_policy_used",
    "abstention_slot_policy_used",
    "arithmetic_slot_policy_used",
    "numeric_table_policy_used",
    "entity_property_used",
    "set_coverage_used",
    "relation_codeword_used",
    "set_distortion_estimator_used",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="results/trace_rd_physical_clean_full500_20260603/icde_system_metrics")
    parser.add_argument("--write_md", default="docs/trace_icde_system_metrics_20260603.md")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def number(row: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = row.get(key)
        if value in (None, ""):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def percentile(values: Iterable[float], pct: float) -> float:
    vals = sorted(values)
    if not vals:
        return 0.0
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def has_operator(row: dict[str, Any]) -> bool:
    return any(bool(row.get(flag)) for flag in OPERATOR_FLAGS)


def codeword(row: dict[str, Any]) -> str:
    if row.get("set_distortion_estimator_used"):
        return "set_distortion_gate_code"
    if row.get("relation_codeword_used"):
        return "relation_path_code"
    if row.get("entity_property_used"):
        return "entity_property_code"
    if row.get("set_coverage_used"):
        return "set_coverage_code"
    if row.get("comparator_used"):
        return "temporal_anchor_operator"
    if row.get("multi_session_operator_policy_used") or row.get("typed_aggregation_policy_used"):
        return "set_aggregation_operator"
    if row.get("assistant_span_operator_used"):
        return "assistant_act_operator"
    if any(row.get(flag) for flag in ["count_claim_policy_used", "count_slot_policy_used", "duration_slot_policy_used", "arithmetic_slot_policy_used", "numeric_table_policy_used"]):
        return "numeric_or_count_operator"
    if row.get("abstention_slot_policy_used"):
        return "abstention_code"
    route = str(row.get("trace_contract_route") or row.get("adaptive_route_label") or "").lower()
    mode = str(row.get("effective_composition_mode") or row.get("composition_mode") or "").lower()
    if "temporal" in route or "temporal" in mode:
        return "temporal_anchor_code"
    if "multi" in route or "multi_session" in mode:
        return "set_aggregation_code"
    if "assistant" in route or "assistant" in mode:
        return "assistant_act_code"
    if "preference" in route or "preference" in mode:
        return "constraint_code"
    if "knowledge" in route or "personal_fact" in mode or "user" in route:
        return "state_or_entity_code"
    if "entity_event_graph" in mode or row.get("reader_mode") == "temporal":
        return "graph_date_code"
    return "raw_or_default_code"


def summarize(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rendered = [v for row in rows if (v := number(row, "rendered_memory_tokens", "selected_tokens", "input_tokens_est")) is not None]
    estimated = [v for row in rows if (v := number(row, "estimated_input_tokens", "input_tokens_est", "rendered_memory_tokens", "selected_tokens")) is not None]
    latency = [v for row in rows if (v := number(row, "latency_ms")) is not None and v >= 0]
    accs = [float(row.get("judge_correct", 0.0)) for row in rows]
    return {
        "run": name,
        "n": len(rows),
        "accuracy": round(mean(accs), 4),
        "avg_rendered_tokens": round(mean(rendered), 1),
        "p50_rendered_tokens": round(percentile(rendered, 0.5), 1),
        "p95_rendered_tokens": round(percentile(rendered, 0.95), 1),
        "avg_estimated_input_tokens": round(mean(estimated), 1),
        "p50_latency_ms": round(percentile(latency, 0.5), 1),
        "p95_latency_ms": round(percentile(latency, 0.95), 1),
        "avg_latency_ms": round(mean(latency), 1),
        "operator_or_specialized_decoder_rate": round(mean(1.0 if has_operator(row) else 0.0 for row in rows), 4),
        "mean_selected_memories": round(mean(float(row.get("num_selected") or row.get("num_composed") or len(row.get("selected_memory_ids") or [])) for row in rows), 2),
    }


def summarize_codewords(run_name: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[codeword(row)].append(row)
    out: list[dict[str, Any]] = []
    for cw, group in sorted(grouped.items()):
        rendered = [v for row in group if (v := number(row, "rendered_memory_tokens", "selected_tokens", "input_tokens_est")) is not None]
        latency = [v for row in group if (v := number(row, "latency_ms")) is not None and v >= 0]
        out.append(
            {
                "run": run_name,
                "codeword": cw,
                "n": len(group),
                "share": round(len(group) / max(1, len(rows)), 4),
                "accuracy": round(mean(float(row.get("judge_correct", 0.0)) for row in group), 4),
                "avg_rendered_tokens": round(mean(rendered), 1),
                "p95_rendered_tokens": round(percentile(rendered, 0.95), 1),
                "avg_latency_ms": round(mean(latency), 1),
                "flags": ";".join(f"{flag}={sum(1 for row in group if row.get(flag))}" for flag in OPERATOR_FLAGS if any(row.get(flag) for row in group)),
            }
        )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    final_rows_by_name = {name: read_jsonl(Path(path)) for name, path in DEFAULT_RUNS.items()}
    system_rows = [summarize(name, rows) for name, rows in final_rows_by_name.items()]
    codeword_rows: list[dict[str, Any]] = []
    for name, rows in final_rows_by_name.items():
        codeword_rows.extend(summarize_codewords(name, rows))

    ablation_rows = []
    for name, path in ABLATION_RUNS.items():
        p = Path(path)
        if p.exists():
            ablation_rows.append(summarize(name, read_jsonl(p)))

    write_csv(output_dir / "final_system_metrics.csv", system_rows)
    write_csv(output_dir / "final_codeword_metrics.csv", codeword_rows)
    write_csv(output_dir / "ablation_system_metrics.csv", ablation_rows)

    md_path = Path(args.write_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# TRACE ICDE System Metrics\n\n")
        f.write("All rows are computed from frozen full-500 JSONL artifacts.  Rate is reader-facing rendered evidence tokens unless otherwise noted; latency is recorded prediction latency in the artifact and should be read as artifact-side API latency, not a universal deployment benchmark.\n\n")
        f.write("## Final Rows\n\n")
        f.write(markdown_table(system_rows, ["run", "n", "accuracy", "avg_rendered_tokens", "p95_rendered_tokens", "avg_estimated_input_tokens", "operator_or_specialized_decoder_rate", "avg_latency_ms", "p95_latency_ms"]))
        f.write("\n\n## Codeword Distribution\n\n")
        f.write(markdown_table(codeword_rows, ["run", "codeword", "n", "share", "accuracy", "avg_rendered_tokens", "avg_latency_ms"]))
        f.write("\n\n## Ablation / Recovery Rows\n\n")
        f.write(markdown_table(ablation_rows, ["run", "n", "accuracy", "avg_rendered_tokens", "p95_rendered_tokens", "operator_or_specialized_decoder_rate", "avg_latency_ms"]))
        f.write("\n\n## Interpretation\n\n")
        f.write("- The ICDE system claim should be framed as a query-time evidence-codebook operator under a rate budget.\n")
        f.write("- The LoCoMo artifact is a conservative composition experiment; a deployed policy would choose one codeword family before decoding instead of running every diagnostic branch.\n")
        f.write("- Operator firing is reported to separate deterministic or specialized readout from plain LLM reading.\n")
    print(f"[saved] {output_dir / 'final_system_metrics.csv'}")
    print(f"[saved] {output_dir / 'final_codeword_metrics.csv'}")
    print(f"[saved] {output_dir / 'ablation_system_metrics.csv'}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    main()
