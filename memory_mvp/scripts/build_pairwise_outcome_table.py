#!/usr/bin/env python3
"""Build per-slice pairwise outcome counts from two judged prediction files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def correct(row: dict[str, Any]) -> bool:
    return float(row.get("judge_correct") or 0.0) >= 0.5


def pct(num: int, den: int) -> float:
    return num / den if den else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, type=Path)
    parser.add_argument("--b", required=True, type=Path)
    parser.add_argument("--a_name", default="A")
    parser.add_argument("--b_name", default="B")
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    args = parser.parse_args()

    a = read_jsonl(args.a)
    b = read_jsonl(args.b)
    qids = sorted(set(a) & set(b))
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for qid in qids:
        qtype = str(a[qid].get("question_type") or b[qid].get("question_type") or "unknown")
        a_ok = correct(a[qid])
        b_ok = correct(b[qid])
        counts[qtype]["n"] += 1
        counts["overall"]["n"] += 1
        if a_ok and b_ok:
            key = "both_correct"
        elif a_ok and not b_ok:
            key = "a_only"
        elif b_ok and not a_ok:
            key = "b_only"
        else:
            key = "both_wrong"
        counts[qtype][key] += 1
        counts["overall"][key] += 1

    order = [
        "overall",
        "knowledge-update",
        "multi-session",
        "single-session-assistant",
        "single-session-preference",
        "single-session-user",
        "temporal-reasoning",
    ]
    rows = []
    for qtype in order:
        c = counts[qtype]
        n = c["n"]
        if not n:
            continue
        rows.append(
            {
                "slice": qtype,
                "n": n,
                "a_only": c["a_only"],
                "b_only": c["b_only"],
                "both_correct": c["both_correct"],
                "both_wrong": c["both_wrong"],
                "a_accuracy": pct(c["a_only"] + c["both_correct"], n),
                "b_accuracy": pct(c["b_only"] + c["both_correct"], n),
                "a_minus_b": pct(c["a_only"] - c["b_only"], n),
            }
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "slice",
        "n",
        "a_accuracy",
        "b_accuracy",
        "a_minus_b",
        "a_only",
        "b_only",
        "both_correct",
        "both_wrong",
    ]
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: f"{row[key]:.4f}" if isinstance(row[key], float) else row[key]
                    for key in fieldnames
                }
            )

    lines = [
        "# Pairwise Outcome Table",
        "",
        f"A: `{args.a_name}`",
        f"B: `{args.b_name}`",
        "",
        "| Slice | n | A Acc | B Acc | A-B | A Only | B Only | Both Correct | Both Wrong |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["slice"]),
                    str(row["n"]),
                    f"{row['a_accuracy']:.4f}",
                    f"{row['b_accuracy']:.4f}",
                    f"{row['a_minus_b']:.4f}",
                    str(row["a_only"]),
                    str(row["b_only"]),
                    str(row["both_correct"]),
                    str(row["both_wrong"]),
                ]
            )
            + " |"
        )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
