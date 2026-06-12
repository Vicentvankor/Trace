from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def by_qid(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in rows}


def op_type(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(which|what)\b.*\b(most|largest|highest|least|lowest|smallest)\b", q):
        return "argmax_argmin"
    if re.search(r"\b(how much more|difference|compared to)\b", q):
        return "difference"
    if re.search(r"\b(average|mean)\b", q):
        return "average"
    if re.search(r"\b(how much|total amount|total money|spent|raised|cost)\b", q):
        return "sum_money"
    if re.search(r"\b(hours?|days?|weeks?|months?)\b.*\b(total|combined|in total)\b", q):
        return "sum_duration"
    if "how many" in q or "total number" in q:
        return "count"
    if re.search(r"\b(which|what)\b", q):
        return "list_or_select"
    return "other"


def is_correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    if "exact_match" in row:
        return 1.0 if float(row.get("exact_match") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize multi-session accuracy by aggregation operation type.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--prediction", action="append", required=True, help="NAME=judged.jsonl")
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    args = parser.parse_args()

    samples = by_qid(load_jsonl(args.data))
    pred_maps: list[tuple[str, dict[str, dict[str, Any]]]] = []
    for item in args.prediction:
        if "=" not in item:
            raise ValueError("--prediction must use NAME=PATH")
        name, path = item.split("=", 1)
        pred_maps.append((name, by_qid(load_jsonl(Path(path)))))

    counts = Counter(op_type(row["question"]) for row in samples.values())
    rows: list[dict[str, Any]] = []
    for name, preds in pred_maps:
        by_op: dict[str, list[float]] = defaultdict(list)
        for qid, sample in samples.items():
            pred = preds.get(qid)
            if pred is None:
                continue
            by_op[op_type(sample["question"])].append(is_correct(pred))
        for op in sorted(counts):
            scores = by_op.get(op, [])
            rows.append(
                {
                    "method": name,
                    "operation": op,
                    "n": len(scores),
                    "accuracy": round(sum(scores) / len(scores), 4) if scores else 0.0,
                }
            )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "operation", "n", "accuracy"])
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Multi-Session Operation Analysis",
        "",
        "Operation counts:",
        "",
        "| Operation | n |",
        "| --- | ---: |",
    ]
    for op, n in sorted(counts.items()):
        lines.append(f"| {op} | {n} |")
    lines.extend(["", "Accuracy by operation:", "", "| Method | Operation | n | Accuracy |", "| --- | --- | ---: | ---: |"])
    for row in rows:
        lines.append(f"| {row['method']} | {row['operation']} | {row['n']} | {row['accuracy']:.4f} |")
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
