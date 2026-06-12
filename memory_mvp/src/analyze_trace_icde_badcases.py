#!/usr/bin/env python3
"""Diagnose final TRACE ICDE artifacts without making model calls."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


LONG_TYPES = [
    "knowledge-update",
    "multi-session",
    "single-session-assistant",
    "single-session-preference",
    "single-session-user",
    "temporal-reasoning",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm_id(x: object) -> str:
    text = str(x)
    if "__chunk_" in text:
        return text.split("__chunk_", 1)[0]
    return text


def load_sources(path: Path | None) -> dict[str, set[str]]:
    if not path:
        return {}
    out: dict[str, set[str]] = {}
    for row in load_jsonl(path):
        meta = row.get("meta", {}) or {}
        out[str(row.get("qid", ""))] = {norm_id(x) for x in meta.get("answer_session_ids", [])}
    return out


def correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def qtype(row: dict[str, Any]) -> str:
    return str(row.get("question_type") or row.get("meta", {}).get("question_type") or row.get("locomo_category") or "unknown")


def codeword(row: dict[str, Any]) -> str:
    if row.get("set_distortion_estimator_used"):
        return "set_distortion_gate_code"
    if row.get("relation_codeword_used"):
        return "relation_path_code"
    if row.get("set_coverage_used"):
        return "set_coverage_code"
    if row.get("entity_property_used"):
        return "entity_property_code"
    if row.get("reader_mode"):
        return f"{row.get('reader_mode')}_code"
    if row.get("comparator_used"):
        return "temporal_anchor_operator"
    if row.get("multi_session_operator_policy_used") or row.get("typed_aggregation_policy_used"):
        return "set_aggregation_operator"
    if any(row.get(k) for k in [
        "count_claim_policy_used",
        "count_slot_policy_used",
        "duration_slot_policy_used",
        "arithmetic_slot_policy_used",
        "numeric_table_policy_used",
    ]):
        return "numeric_or_count_operator"
    if row.get("abstention_slot_policy_used"):
        return "abstention_code"
    route = str(row.get("trace_contract_route") or row.get("heuristic_route_label") or "").lower()
    mode = str(row.get("effective_composition_mode") or row.get("composition_mode") or "").lower()
    source = str(row.get("trace_cascade_source") or "").lower()
    if "assistant" in route or "assistant" in mode:
        return "assistant_act_code"
    if "preference" in route or "preference" in mode:
        return "constraint_code"
    if "multi" in route or "aggregate" in mode or "chain" in mode:
        return "set_aggregation_code"
    if "temporal" in route or "temporal" in mode:
        return "temporal_anchor_code"
    if "aggregation_compiler" in source or "personal_fact" in mode or "knowledge" in route:
        return "state_or_entity_code"
    if "rate_distortion" in source:
        return "raw_or_default_code"
    return "raw_or_default_code"


def source_coverage(row: dict[str, Any], sources: dict[str, set[str]]) -> tuple[str, float]:
    gold = sources.get(str(row.get("qid", "")), set())
    if not gold:
        return "no_source_labels", 0.0
    selected = {norm_id(x) for x in row.get("selected_memory_ids", [])}
    selected |= {norm_id(x) for x in row.get("composed_memory_ids", [])}
    overlap = gold & selected
    if not overlap:
        return "source_miss", 0.0
    recall = len(overlap) / len(gold)
    if gold <= selected:
        return "source_full", recall
    return "source_partial", recall


def failure_bucket(row: dict[str, Any], sources: dict[str, set[str]]) -> str:
    if correct(row):
        return "correct"
    cov, _ = source_coverage(row, sources)
    qt = qtype(row)
    cw = codeword(row)
    pred = str(row.get("prediction", "")).strip().lower()
    judge_reason = str(row.get("judge_reason", "")).lower()
    if cov == "source_miss":
        return "retrieval/source miss"
    if pred in {"", "insufficient", "__error__"}:
        return "over-abstention/readout miss"
    if "temporal" in qt or "temporal" in cw:
        if cov in {"source_full", "source_partial", "no_source_labels"}:
            return "temporal grounding/readout"
    if "multi-session" in qt or "aggregation" in cw:
        return "aggregation/readout"
    if "preference" in qt or "constraint" in cw:
        return "preference/constraint readout"
    if "assistant" in qt or "assistant" in cw:
        return "assistant span/readout"
    if "does not match" in judge_reason or "not match" in judge_reason:
        return "value selection/readout"
    return "semantic/readout mismatch"


def summarize_group(rows: list[dict[str, Any]], sources: dict[str, set[str]], key_fn) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[key_fn(row)].append(row)
    out: list[dict[str, Any]] = []
    for key, group in sorted(groups.items()):
        n = len(group)
        acc = sum(correct(r) for r in group) / n if n else 0.0
        cov_counts = Counter(source_coverage(r, sources)[0] for r in group)
        avg_recall_values = [source_coverage(r, sources)[1] for r in group if source_coverage(r, sources)[0] != "no_source_labels"]
        out.append({
            "group": key,
            "n": n,
            "accuracy": round(acc, 4),
            "errors": int(n - sum(correct(r) for r in group)),
            "source_full": cov_counts.get("source_full", 0),
            "source_partial": cov_counts.get("source_partial", 0),
            "source_miss": cov_counts.get("source_miss", 0),
            "no_source_labels": cov_counts.get("no_source_labels", 0),
            "mean_source_recall": round(sum(avg_recall_values) / len(avg_recall_values), 4) if avg_recall_values else "",
        })
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def compact_case(row: dict[str, Any], sources: dict[str, set[str]]) -> dict[str, Any]:
    cov, recall = source_coverage(row, sources)
    return {
        "qid": row.get("qid", ""),
        "question_type": qtype(row),
        "codeword": codeword(row),
        "failure_bucket": failure_bucket(row, sources),
        "source_coverage": cov,
        "source_recall": round(recall, 4),
        "question": str(row.get("question", ""))[:240],
        "gold": str(row.get("gold", ""))[:160],
        "prediction": str(row.get("prediction", ""))[:160],
        "judge_reason": str(row.get("judge_reason", ""))[:240],
        "selected_ids": " ".join(str(x) for x in row.get("selected_memory_ids", [])[:8]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", action="append", required=True, help="NAME=judged.jsonl")
    parser.add_argument("--data", action="append", default=[], help="NAME=dataset.jsonl")
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--top_errors", type=int, default=25)
    args = parser.parse_args()

    data_by_name: dict[str, Path] = {}
    for item in args.data:
        name, path = item.split("=", 1)
        data_by_name[name] = Path(path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    md_lines = ["# TRACE ICDE Badcase Diagnostics", ""]

    for item in args.artifact:
        name, path_s = item.split("=", 1)
        path = Path(path_s)
        rows = load_jsonl(path)
        sources = load_sources(data_by_name.get(name))
        overall = sum(correct(r) for r in rows) / len(rows)
        md_lines += [f"## {name}", "", f"- artifact: `{path}`", f"- n: {len(rows)}", f"- accuracy: {overall:.4f}", ""]

        by_type = summarize_group(rows, sources, qtype)
        by_codeword = summarize_group(rows, sources, codeword)
        by_failure = summarize_group(rows, sources, lambda r: failure_bucket(r, sources))

        write_csv(args.output_dir / f"{name}_by_type.csv", by_type)
        write_csv(args.output_dir / f"{name}_by_codeword.csv", by_codeword)
        write_csv(args.output_dir / f"{name}_by_failure_bucket.csv", by_failure)

        md_lines += ["### Failure Buckets", "", "| Bucket | n | Acc. | Errors | Source miss | Source partial | Source full |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in sorted(by_failure, key=lambda r: (-int(r["errors"]), str(r["group"]))):
            md_lines.append(
                f"| {row['group']} | {row['n']} | {row['accuracy']:.4f} | {row['errors']} | "
                f"{row['source_miss']} | {row['source_partial']} | {row['source_full']} |"
            )
        md_lines += ["", "### Weakest Codewords", "", "| Codeword | n | Acc. | Errors | Mean source recall |", "| --- | ---: | ---: | ---: | ---: |"]
        for row in sorted(by_codeword, key=lambda r: (float(r["accuracy"]), -int(r["n"])))[:10]:
            md_lines.append(
                f"| {row['group']} | {row['n']} | {row['accuracy']:.4f} | {row['errors']} | {row['mean_source_recall']} |"
            )
        md_lines.append("")

        errors = [compact_case(r, sources) for r in rows if not correct(r)]
        write_csv(args.output_dir / f"{name}_top_errors.csv", errors[: args.top_errors])
        md_lines += ["### Representative Errors", ""]
        for case in errors[: min(args.top_errors, 8)]:
            md_lines += [
                f"- `{case['qid']}` [{case['question_type']} / {case['codeword']} / {case['failure_bucket']} / {case['source_coverage']}]",
                f"  - Q: {case['question']}",
                f"  - gold: {case['gold']}",
                f"  - pred: {case['prediction']}",
                f"  - judge: {case['judge_reason']}",
            ]
        md_lines.append("")

    (args.output_dir / "trace_icde_badcase_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_dir}")


if __name__ == "__main__":
    main()
