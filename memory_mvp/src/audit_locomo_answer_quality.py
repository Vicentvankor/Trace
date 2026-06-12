#!/usr/bin/env python3
"""Audit answer availability in a processed LoCoMo JSONL file."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", required=True, type=Path)
    parser.add_argument("--original_json", default="", type=Path)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    return parser.parse_args()


def read_original(path: Path) -> dict[str, list[dict[str, Any]]]:
    if not path or not path.exists():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {str(row.get("sample_id", "")): list(row.get("qa", []) or []) for row in rows}


def original_answer(original: dict[str, list[dict[str, Any]]], qid: str) -> object:
    if "_qa_" not in qid:
        return ""
    sample_id, idx_s = qid.rsplit("_qa_", 1)
    try:
        idx = int(idx_s)
    except ValueError:
        return ""
    qa_rows = original.get(sample_id, [])
    if idx < 0 or idx >= len(qa_rows):
        return ""
    return qa_rows[idx].get("answer", "")


def main() -> None:
    args = parse_args()
    original = read_original(args.original_json)
    totals: Counter[str] = Counter()
    empty: Counter[str] = Counter()
    original_none: Counter[str] = Counter()
    original_nonempty: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}

    with args.processed.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("qid", ""))
            category = str((row.get("meta") or {}).get("locomo_category", "unknown"))
            answer = row.get("answer", "")
            totals[category] += 1
            if answer in ("", None):
                empty[category] += 1
                orig = original_answer(original, qid)
                if orig in ("", None):
                    original_none[category] += 1
                else:
                    original_nonempty[category] += 1
                examples.setdefault(category, [])
                if len(examples[category]) < 6:
                    examples[category].append(qid)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for category in sorted(totals, key=lambda x: (x == "unknown", int(x) if x.isdigit() else 999, x)):
        n = totals[category]
        e = empty[category]
        rows.append(
            {
                "locomo_category": category,
                "n": n,
                "empty_answer": e,
                "empty_rate": f"{e / n:.4f}" if n else "0.0000",
                "empty_also_none_in_original": original_none[category],
                "empty_but_original_nonempty": original_nonempty[category],
                "example_qids": " ".join(examples.get(category, [])),
            }
        )
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "locomo_category",
                "n",
                "empty_answer",
                "empty_rate",
                "empty_also_none_in_original",
                "empty_but_original_nonempty",
                "example_qids",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# LoCoMo Answer-Availability Audit",
        "",
        "| Category | n | Empty answer | Empty rate | Empty also None in original | Empty but original nonempty | Example qids |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['locomo_category']} | {row['n']} | {row['empty_answer']} | {row['empty_rate']} | "
            f"{row['empty_also_none_in_original']} | {row['empty_but_original_nonempty']} | {row['example_qids']} |"
        )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
