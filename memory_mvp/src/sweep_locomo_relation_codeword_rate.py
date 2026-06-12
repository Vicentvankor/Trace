#!/usr/bin/env python3
"""Sweep LoCoMo relation-codeword rate/coverage trade-offs without API calls."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_loader import Sample, load_dataset
from src.run_locomo_relation_codeword import extract_relation_rows, render_code, select_rows, should_target


def parse_int_list(value: str) -> list[int]:
    out: list[int] = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep TRACE v11.9 LoCoMo relation-codeword rate settings.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--target_category", default="1,2,3,4")
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--max_rows_values", default="12,16,20,24,28,32")
    parser.add_argument("--source_floor_values", default="0,4,8,12,16,20,24,28")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_pareto_csv", required=True)
    parser.add_argument("--output_jsonl", default="")
    return parser.parse_args()


def source_ids(sample: Sample) -> set[str]:
    return {str(x) for x in (sample.meta or {}).get("answer_session_ids", [])}


def evaluate_setting(
    samples: list[Sample],
    pools: dict[str, Any],
    *,
    budget: int,
    max_rows: int,
    source_floor: int,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for sample in samples:
        gold = source_ids(sample)
        if not gold:
            continue
        rows = select_rows(pools[sample.qid], budget, max_rows, source_support_floor=source_floor)
        selected = {row.source_id for row in rows}
        overlap = gold & selected
        code = render_code(sample, rows)
        records.append(
            {
                "hit_any": float(bool(overlap)),
                "full_cover": float(gold <= selected),
                "session_recall": len(overlap) / len(gold),
                "covered": len(overlap),
                "gold": len(gold),
                "selected_sources": len(selected),
                "selected_rows": len(rows),
                "selected_rate": sum(row.rate for row in rows),
                "code_tokens": max(1, len(code.split())),
                "selected_edr": sum(row.distortion_reduction for row in rows),
            }
        )
    n = len(records)
    covered = sum(row["covered"] for row in records)
    gold = sum(row["gold"] for row in records)
    return {
        "budget": budget,
        "max_rows": max_rows,
        "source_support_floor": source_floor,
        "n": n,
        "hit_any_source": round(sum(row["hit_any"] for row in records) / n, 6),
        "full_source_cover": round(sum(row["full_cover"] for row in records) / n, 6),
        "mean_session_recall": round(sum(row["session_recall"] for row in records) / n, 6),
        "micro_session_recall": round(covered / gold, 6) if gold else 0.0,
        "avg_selected_sources": round(sum(row["selected_sources"] for row in records) / n, 6),
        "avg_selected_rows": round(sum(row["selected_rows"] for row in records) / n, 6),
        "avg_selected_rate": round(sum(row["selected_rate"] for row in records) / n, 6),
        "avg_code_tokens": round(sum(row["code_tokens"] for row in records) / n, 6),
        "avg_selected_edr": round(sum(row["selected_edr"] for row in records) / n, 6),
    }


def pareto_frontier(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frontier: list[dict[str, Any]] = []
    for row in rows:
        dominated = False
        for other in rows:
            if other is row:
                continue
            other_better_or_equal = (
                float(other["hit_any_source"]) >= float(row["hit_any_source"])
                and float(other["full_source_cover"]) >= float(row["full_source_cover"])
                and float(other["mean_session_recall"]) >= float(row["mean_session_recall"])
                and float(other["avg_code_tokens"]) <= float(row["avg_code_tokens"])
            )
            other_strict = (
                float(other["hit_any_source"]) > float(row["hit_any_source"])
                or float(other["full_source_cover"]) > float(row["full_source_cover"])
                or float(other["mean_session_recall"]) > float(row["mean_session_recall"])
                or float(other["avg_code_tokens"]) < float(row["avg_code_tokens"])
            )
            if other_better_or_equal and other_strict:
                dominated = True
                break
        if not dominated:
            frontier.append(row)
    return sorted(frontier, key=lambda row: (float(row["avg_code_tokens"]), -float(row["full_source_cover"])))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    samples = [sample for sample in load_dataset(args.data) if should_target(sample, args.target_category)]
    pools = {sample.qid: extract_relation_rows(sample) for sample in samples}
    max_rows_values = parse_int_list(args.max_rows_values)
    source_floor_values = parse_int_list(args.source_floor_values)
    rows: list[dict[str, Any]] = []
    for max_rows in max_rows_values:
        for source_floor in source_floor_values:
            if source_floor > max_rows:
                continue
            row = evaluate_setting(
                samples,
                pools,
                budget=args.budget,
                max_rows=max_rows,
                source_floor=source_floor,
            )
            rows.append(row)
            print(
                f"max_rows={max_rows:2d} floor={source_floor:2d} "
                f"hit={row['hit_any_source']:.4f} full={row['full_source_cover']:.4f} "
                f"tokens={row['avg_code_tokens']:.1f}"
            )

    write_csv(Path(args.output_csv), rows)
    frontier = pareto_frontier(rows)
    write_csv(Path(args.output_pareto_csv), frontier)
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_pareto_csv}")
    if args.output_jsonl:
        out = Path(args.output_jsonl)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[saved] {args.output_jsonl}")


if __name__ == "__main__":
    main()
