#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


QUESTION_TYPES = [
    "knowledge-update",
    "multi-session",
    "single-session-assistant",
    "single-session-preference",
    "single-session-user",
    "temporal-reasoning",
]


def load_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def is_correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def write_summary(rows: list[dict[str, Any]], path: Path) -> None:
    by_type: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    for row in rows:
        score = is_correct(row)
        all_scores.append(score)
        qtype = str(row.get("question_type") or row.get("meta", {}).get("question_type") or "unknown")
        by_type[qtype].append(score)
    fieldnames = ["metric", "n", "judge_accuracy"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({"metric": "overall", "n": len(all_scores), "judge_accuracy": f"{sum(all_scores)/len(all_scores):.4f}"})
        for qtype in QUESTION_TYPES:
            scores = by_type.get(qtype, [])
            if scores:
                writer.writerow({"metric": qtype, "n": len(scores), "judge_accuracy": f"{sum(scores)/len(scores):.4f}"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Compose a cached-judge policy evaluation without rejudging unchanged rows.")
    parser.add_argument("--base_judged", required=True, type=Path)
    parser.add_argument("--override_judged", required=True, type=Path)
    parser.add_argument("--override_predictions", required=True, type=Path)
    parser.add_argument("--output_jsonl", required=True, type=Path)
    parser.add_argument("--summary_csv", required=True, type=Path)
    parser.add_argument("--method", required=True)
    args = parser.parse_args()

    base = load_map(args.base_judged)
    override_judged = load_map(args.override_judged)
    override_qids = set(load_map(args.override_predictions))

    rows: list[dict[str, Any]] = []
    replaced = 0
    for qid, base_row in base.items():
        if qid in override_qids and qid in override_judged:
            row = dict(override_judged[qid])
            row["cached_policy_replaced"] = True
            replaced += 1
        else:
            row = dict(base_row)
            row["cached_policy_replaced"] = False
        row["method"] = args.method
        rows.append(row)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_summary(rows, args.summary_csv)
    acc = sum(is_correct(row) for row in rows) / len(rows)
    print(f"[saved] {args.output_jsonl} total={len(rows)} replaced={replaced} cached_judge_acc={acc:.4f}")
    print(f"[saved] {args.summary_csv}")


if __name__ == "__main__":
    main()
