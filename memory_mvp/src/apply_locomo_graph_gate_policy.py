#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter LoCoMo entity-event graph override predictions with a "
            "deployable, label-free gate. The default policy targets date "
            "grounding questions, where the graph reader is strongest, without "
            "using LoCoMo category metadata."
        )
    )
    parser.add_argument("--override_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--min_top_score", type=float, default=7.0)
    parser.add_argument("--question_prefix", default="when")
    parser.add_argument(
        "--exclude_temporal_comparison",
        action="store_true",
        help="Exclude before/after comparison-style questions from the graph override gate.",
    )
    return parser.parse_args()


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalized_prefix(prefix: str) -> str:
    return re.sub(r"\s+", " ", prefix.strip().lower())


def use_row(row: dict[str, Any], prefix: str, min_top_score: float, exclude_temporal_comparison: bool) -> bool:
    question = re.sub(r"\s+", " ", str(row.get("question") or "").strip().lower())
    prefix = normalized_prefix(prefix)
    if prefix and not question.startswith(prefix + " "):
        return False
    if exclude_temporal_comparison and re.search(r"\b(before|after)\b", question):
        return False
    info = row.get("graph_gate_info") if isinstance(row.get("graph_gate_info"), dict) else {}
    return float(info.get("top_score") or 0.0) >= min_top_score


def main() -> None:
    args = parse_args()
    rows = read_rows(args.override_predictions)
    selected = [
        row
        for row in rows
        if use_row(
            row,
            args.question_prefix,
            args.min_top_score,
            args.exclude_temporal_comparison,
        )
    ]
    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in selected:
            row = dict(row)
            row["locomo_graph_gate_policy"] = {
                "question_prefix": args.question_prefix,
                "min_top_score": args.min_top_score,
                "exclude_temporal_comparison": args.exclude_temporal_comparison,
                "uses_locomo_category": False,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {out} selected={len(selected)} total={len(rows)}")


if __name__ == "__main__":
    main()
