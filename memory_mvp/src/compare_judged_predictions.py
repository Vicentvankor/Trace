from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--a", required=True, type=Path)
    parser.add_argument("--b", required=True, type=Path)
    parser.add_argument("--a_name", default="a")
    parser.add_argument("--b_name", default="b")
    parser.add_argument("--budget", default="")
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in load_jsonl(path)}


def qtype(row: dict[str, Any]) -> str:
    meta = row.get("meta", {}) or {}
    return str(row.get("question_type") or meta.get("question_type") or "unknown")


def correct(row: dict[str, Any]) -> bool:
    if "judge_correct" in row:
        return float(row.get("judge_correct") or 0.0) >= 0.5
    if "exact_match" in row:
        return float(row.get("exact_match") or 0.0) >= 0.5
    return str(row.get("judge_label", "")).lower() == "correct"


def rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def summarize(args: argparse.Namespace) -> list[dict[str, Any]]:
    data = load_map(args.data)
    a = load_map(args.a)
    b = load_map(args.b)
    qids = sorted(set(data) & set(a) & set(b))

    groups: dict[str, list[str]] = defaultdict(list)
    groups["all"] = qids
    for qid in qids:
        groups[qtype(data[qid])].append(qid)

    rows: list[dict[str, Any]] = []
    for group, ids in sorted(groups.items(), key=lambda item: (item[0] != "all", item[0])):
        a_correct = [qid for qid in ids if correct(a[qid])]
        b_correct = [qid for qid in ids if correct(b[qid])]
        a_win = [qid for qid in ids if correct(a[qid]) and not correct(b[qid])]
        b_win = [qid for qid in ids if correct(b[qid]) and not correct(a[qid])]
        both_correct = [qid for qid in ids if correct(a[qid]) and correct(b[qid])]
        both_wrong = [qid for qid in ids if not correct(a[qid]) and not correct(b[qid])]
        rows.append(
            {
                "budget": args.budget,
                "question_type": group,
                "n": len(ids),
                f"{args.a_name}_acc": rate(len(a_correct), len(ids)),
                f"{args.b_name}_acc": rate(len(b_correct), len(ids)),
                "delta_a_minus_b": rate(len(a_correct), len(ids)) - rate(len(b_correct), len(ids)),
                f"{args.a_name}_win": len(a_win),
                f"{args.b_name}_win": len(b_win),
                "both_correct": len(both_correct),
                "both_wrong": len(both_wrong),
            }
        )
    return rows


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: fmt(row.get(field, "")) for field in fields})


def write_md(rows: list[dict[str, Any]], path: Path, a_name: str, b_name: str) -> None:
    fields = list(rows[0].keys()) if rows else []
    lines = [
        f"# Pairwise Summary: {a_name} vs {b_name}",
        "",
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(field, "")) for field in fields) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = summarize(args)
    write_csv(rows, args.output_csv)
    write_md(rows, args.output_md, args.a_name, args.b_name)
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
