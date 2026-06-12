#!/usr/bin/env python3
"""Build a blinded A/B audit packet for independent human validation."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def by_qid(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in rows}


def correct(row: dict[str, Any]) -> bool:
    return float(row.get("judge_correct", 0.0)) >= 0.5


def outcome(trace: dict[str, Any], baseline: dict[str, Any]) -> str:
    t = correct(trace)
    b = correct(baseline)
    if t and b:
        return "both_correct"
    if t and not b:
        return "trace_only_correct"
    if b and not t:
        return "baseline_only_correct"
    return "both_wrong"


def sample_stratified(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row["outcome_group"]].append(row)
    for group_rows in by_group.values():
        rng.shuffle(group_rows)

    order = ["trace_only_correct", "baseline_only_correct", "both_wrong", "both_correct"]
    quota = max(1, n // len(order))
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for group in order:
        for row in by_group.get(group, [])[:quota]:
            selected.append(row)
            used.add(row["qid"])
    if len(selected) < n:
        rest = [row for row in rows if row["qid"] not in used]
        rng.shuffle(rest)
        selected.extend(rest[: n - len(selected)])
    return selected[:n]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--sample_size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=26)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--key_csv", required=True)
    parser.add_argument("--summary_md", required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    trace = by_qid(read_jsonl(Path(args.trace)))
    baseline = by_qid(read_jsonl(Path(args.baseline)))
    common = sorted(set(trace) & set(baseline))
    rows: list[dict[str, Any]] = []
    for qid in common:
        t = trace[qid]
        b = baseline[qid]
        rows.append(
            {
                "qid": qid,
                "question_type": t.get("question_type") or b.get("question_type") or "",
                "question": t.get("question") or b.get("question") or "",
                "gold": t.get("gold") or b.get("gold") or "",
                "trace_prediction": t.get("prediction", ""),
                "baseline_prediction": b.get("prediction", ""),
                "trace_judge_correct": t.get("judge_correct", ""),
                "baseline_judge_correct": b.get("judge_correct", ""),
                "trace_judge_reason": t.get("judge_reason", ""),
                "baseline_judge_reason": b.get("judge_reason", ""),
                "outcome_group": outcome(t, b),
            }
        )

    sampled = sample_stratified(rows, args.sample_size, args.seed)
    audit_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(sampled, 1):
        trace_is_a = rng.random() < 0.5
        a_pred = row["trace_prediction"] if trace_is_a else row["baseline_prediction"]
        b_pred = row["baseline_prediction"] if trace_is_a else row["trace_prediction"]
        audit_id = f"audit_{idx:04d}"
        audit_rows.append(
            {
                "audit_id": audit_id,
                "question_type": row["question_type"],
                "question": row["question"],
                "gold": row["gold"],
                "system_a_prediction": a_pred,
                "system_b_prediction": b_pred,
                "system_a_correct": "",
                "system_b_correct": "",
                "notes": "",
            }
        )
        key_rows.append(
            {
                "audit_id": audit_id,
                "qid": row["qid"],
                "outcome_group": row["outcome_group"],
                "system_a": "TRACE" if trace_is_a else "baseline",
                "system_b": "baseline" if trace_is_a else "TRACE",
                "trace_judge_correct": row["trace_judge_correct"],
                "baseline_judge_correct": row["baseline_judge_correct"],
                "trace_judge_reason": row["trace_judge_reason"],
                "baseline_judge_reason": row["baseline_judge_reason"],
            }
        )

    write_csv(
        Path(args.output_csv),
        audit_rows,
        [
            "audit_id",
            "question_type",
            "question",
            "gold",
            "system_a_prediction",
            "system_b_prediction",
            "system_a_correct",
            "system_b_correct",
            "notes",
        ],
    )
    write_csv(
        Path(args.key_csv),
        key_rows,
        [
            "audit_id",
            "qid",
            "outcome_group",
            "system_a",
            "system_b",
            "trace_judge_correct",
            "baseline_judge_correct",
            "trace_judge_reason",
            "baseline_judge_reason",
        ],
    )

    counts: dict[str, int] = defaultdict(int)
    for row in key_rows:
        counts[row["outcome_group"]] += 1
    lines = [
        "# Blind Audit Packet",
        "",
        f"n = {len(audit_rows)}",
        "",
        "The audit CSV hides method names and judge labels. The key CSV maps System A/B back to methods after annotation.",
        "",
        "| Outcome group | Count |",
        "| --- | ---: |",
    ]
    for group in ["trace_only_correct", "baseline_only_correct", "both_wrong", "both_correct"]:
        lines.append(f"| {group} | {counts[group]} |")
    Path(args.summary_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_csv} rows={len(audit_rows)}")
    print(f"[saved] {args.key_csv}")
    print(f"[saved] {args.summary_md}")


if __name__ == "__main__":
    main()
