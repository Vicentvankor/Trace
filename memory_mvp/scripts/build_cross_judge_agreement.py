#!/usr/bin/env python3
"""Summarize agreement between two judged JSONL files for the same predictions."""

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


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[str(row["qid"])] = row
    return rows


def correct(row: dict[str, Any]) -> int:
    if "judge_correct" in row:
        return 1 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0
    return 1 if str(row.get("judge_label", "")).lower() == "correct" else 0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def parse_entry(text: str) -> tuple[str, Path, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("Entry must use NAME=JUDGE_A_JSONL,JUDGE_B_JSONL format.")
    name, paths = text.split("=", 1)
    if "," not in paths:
        raise argparse.ArgumentTypeError("Entry must use NAME=JUDGE_A_JSONL,JUDGE_B_JSONL format.")
    left, right = paths.split(",", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("Entry name cannot be empty.")
    return name, Path(left.strip()), Path(right.strip())


def summarize(name: str, judge_a_path: Path, judge_b_path: Path) -> dict[str, Any]:
    judge_a = read_jsonl(judge_a_path)
    judge_b = read_jsonl(judge_b_path)
    common = sorted(set(judge_a) & set(judge_b))
    groups: dict[str, list[float]] = defaultdict(list)
    a_scores: list[float] = []
    b_scores: list[float] = []
    agreements: list[float] = []
    a_only = 0
    b_only = 0
    both_correct = 0
    both_wrong = 0

    for qid in common:
        a = correct(judge_a[qid])
        b = correct(judge_b[qid])
        qtype = str(judge_a[qid].get("question_type") or judge_b[qid].get("question_type") or "unknown")
        a_scores.append(float(a))
        b_scores.append(float(b))
        agreements.append(1.0 if a == b else 0.0)
        groups[qtype].append(1.0 if a == b else 0.0)
        if a and b:
            both_correct += 1
        elif a and not b:
            a_only += 1
        elif b and not a:
            b_only += 1
        else:
            both_wrong += 1

    row: dict[str, Any] = {
        "method": name,
        "n": len(common),
        "judge_a_accuracy": mean(a_scores),
        "judge_b_accuracy": mean(b_scores),
        "agreement": mean(agreements),
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "judge_a_only_correct": a_only,
        "judge_b_only_correct": b_only,
        "judge_a_path": str(judge_a_path),
        "judge_b_path": str(judge_b_path),
    }
    for qtype in QUESTION_TYPES:
        row[f"{qtype}_agreement"] = mean(groups[qtype])
        row[f"{qtype}_n"] = len(groups[qtype])
    return row


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", action="append", required=True, type=parse_entry)
    parser.add_argument("--judge_a_name", default="judge_a")
    parser.add_argument("--judge_b_name", default="judge_b")
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    args = parser.parse_args()

    rows = [summarize(name, left, right) for name, left, right in args.entry]
    fieldnames = [
        "method",
        "n",
        "judge_a_accuracy",
        "judge_b_accuracy",
        "agreement",
        "both_correct",
        "both_wrong",
        "judge_a_only_correct",
        "judge_b_only_correct",
        *[f"{qtype}_agreement" for qtype in QUESTION_TYPES],
        "judge_a_path",
        "judge_b_path",
    ]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row.get(key, "")) for key in fieldnames})

    lines = [
        "# Cross-Judge Agreement",
        "",
        f"Judge A: `{args.judge_a_name}`",
        f"Judge B: `{args.judge_b_name}`",
        "",
        "| Method | n | A Acc | B Acc | Agreement | Both Correct | Both Wrong | A Only | B Only |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["method"]),
                    fmt(row["n"]),
                    fmt(row["judge_a_accuracy"]),
                    fmt(row["judge_b_accuracy"]),
                    fmt(row["agreement"]),
                    fmt(row["both_correct"]),
                    fmt(row["both_wrong"]),
                    fmt(row["judge_a_only_correct"]),
                    fmt(row["judge_b_only_correct"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Per-type agreement:",
            "",
            "| Method | KU | MS | Assistant | Preference | User | Temporal |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["method"]),
                    fmt(row["knowledge-update_agreement"]),
                    fmt(row["multi-session_agreement"]),
                    fmt(row["single-session-assistant_agreement"]),
                    fmt(row["single-session-preference_agreement"]),
                    fmt(row["single-session-user_agreement"]),
                    fmt(row["temporal-reasoning_agreement"]),
                ]
            )
            + " |"
        )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
