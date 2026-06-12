#!/usr/bin/env python3
"""Analyze LoCoMo answer-source coverage for prediction/selection artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize LoCoMo answer-source coverage by category.")
    parser.add_argument("--data", required=True, help="Processed LoCoMo JSONL.")
    parser.add_argument(
        "--entry",
        nargs="+",
        required=True,
        help="Named artifact entries in name=path form.",
    )
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_md", default="")
    parser.add_argument(
        "--categories",
        default="",
        help="Optional comma-separated LoCoMo categories to include, e.g. 1,2,3,4.",
    )
    return parser.parse_args()


def source_id(memory_id: object) -> str:
    mid = str(memory_id)
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def token_proxy(row: dict[str, Any]) -> int:
    for key in ("relation_code_tokens", "rendered_memory_tokens", "estimated_input_tokens", "ctx_tokens"):
        value = row.get(key)
        try:
            ivalue = int(float(value))
        except (TypeError, ValueError):
            continue
        if ivalue > 0:
            return ivalue
    return 0


def parse_categories(value: str) -> set[str]:
    return {part.strip() for part in str(value or "").split(",") if part.strip()}


def load_meta(path: Path, categories: set[str]) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row["qid"])
            row_meta = row.get("meta", {}) or {}
            if str(row_meta.get("benchmark", "")) != "locomo":
                continue
            category = str(row_meta.get("locomo_category", "unknown"))
            if categories and category not in categories:
                continue
            meta[qid] = {
                "category": category,
                "answer_sources": {str(x) for x in row_meta.get("answer_session_ids", [])},
            }
    return meta


def read_entry(entry: str) -> tuple[str, Path]:
    if "=" not in entry:
        raise ValueError(f"Expected name=path entry, got: {entry}")
    name, path = entry.split("=", 1)
    return name, Path(path)


def summarize_one(name: str, path: Path, meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("qid", ""))
            if qid not in meta:
                continue
            gold = set(meta[qid]["answer_sources"])
            if not gold:
                continue
            selected = {source_id(x) for x in row.get("selected_memory_ids", [])}
            overlap = gold & selected
            record = {
                "hit_any": float(bool(overlap)),
                "full_cover": float(gold <= selected),
                "session_recall": len(overlap) / len(gold),
                "gold_count": len(gold),
                "covered_count": len(overlap),
                "selected_sources": len(selected),
                "tokens": token_proxy(row),
            }
            groups[meta[qid]["category"]].append(record)
            groups["all"].append(record)

    out: list[dict[str, Any]] = []
    for group in sorted(groups, key=lambda g: (g != "all", g)):
        records = groups[group]
        n = len(records)
        covered = sum(r["covered_count"] for r in records)
        gold = sum(r["gold_count"] for r in records)
        out.append(
            {
                "method": name,
                "category": group,
                "n": n,
                "hit_any_source": round(sum(r["hit_any"] for r in records) / n, 4),
                "full_source_cover": round(sum(r["full_cover"] for r in records) / n, 4),
                "mean_session_recall": round(sum(r["session_recall"] for r in records) / n, 4),
                "micro_session_recall": round(covered / gold, 4) if gold else 0.0,
                "avg_selected_sources": round(sum(r["selected_sources"] for r in records) / n, 3),
                "avg_tokens": round(sum(r["tokens"] for r in records) / n, 1),
            }
        )
    return out


def write_md(rows: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# LoCoMo Source Coverage",
        "",
        "| Method | Category | n | Hit any | Full cover | Mean recall | Micro recall | Sources | Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['category']} | {row['n']} | {row['hit_any_source']:.4f} | "
            f"{row['full_source_cover']:.4f} | {row['mean_session_recall']:.4f} | "
            f"{row['micro_session_recall']:.4f} | {row['avg_selected_sources']:.3f} | {row['avg_tokens']:.1f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    meta = load_meta(Path(args.data), parse_categories(args.categories))
    rows: list[dict[str, Any]] = []
    for entry in args.entry:
        name, path = read_entry(entry)
        rows.extend(summarize_one(name, path, meta))

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "method",
            "category",
            "n",
            "hit_any_source",
            "full_source_cover",
            "mean_session_recall",
            "micro_session_recall",
            "avg_selected_sources",
            "avg_tokens",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[saved] {out_csv}")
    for row in rows:
        print(
            f"{row['method']} cat={row['category']} n={row['n']} "
            f"hit={row['hit_any_source']:.4f} full={row['full_source_cover']:.4f} "
            f"tokens={row['avg_tokens']:.1f}"
        )
    if args.output_md:
        write_md(rows, Path(args.output_md))
        print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
