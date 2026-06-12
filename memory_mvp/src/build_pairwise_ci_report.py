#!/usr/bin/env python3
"""Build paired win/loss and bootstrap-CI reports from judged prediction files."""

from __future__ import annotations

import argparse
import csv
import json
import random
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
    parser.add_argument("--tag", default="")
    parser.add_argument("--bootstrap_samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in load_jsonl(path)}


def qtype(row: dict[str, Any]) -> str:
    meta = row.get("meta", {}) or {}
    return str(row.get("question_type") or meta.get("question_type") or "unknown")


def correct(row: dict[str, Any]) -> int:
    if "judge_correct" in row:
        return 1 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0
    if "exact_match" in row:
        return 1 if float(row.get("exact_match") or 0.0) >= 0.5 else 0
    return 1 if str(row.get("judge_label", "")).lower() == "correct" else 0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = (len(values) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(values) - 1)
    frac = idx - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def bootstrap_ci(deltas: list[int], samples: int, seed: int) -> tuple[float, float]:
    if not deltas:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(deltas)
    means: list[float] = []
    for _ in range(samples):
        total = 0
        for _ in range(n):
            total += deltas[rng.randrange(n)]
        means.append(total / n)
    return percentile(means, 0.025), percentile(means, 0.975)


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
        a_scores = [correct(a[qid]) for qid in ids]
        b_scores = [correct(b[qid]) for qid in ids]
        deltas = [x - y for x, y in zip(a_scores, b_scores)]
        ci_low, ci_high = bootstrap_ci(deltas, args.bootstrap_samples, args.seed)
        a_win = sum(1 for x, y in zip(a_scores, b_scores) if x and not y)
        b_win = sum(1 for x, y in zip(a_scores, b_scores) if y and not x)
        both_correct = sum(1 for x, y in zip(a_scores, b_scores) if x and y)
        both_wrong = sum(1 for x, y in zip(a_scores, b_scores) if not x and not y)
        n = len(ids)
        a_acc = sum(a_scores) / n if n else 0.0
        b_acc = sum(b_scores) / n if n else 0.0
        rows.append(
            {
                "tag": args.tag,
                "question_type": group,
                "n": n,
                f"{args.a_name}_acc": a_acc,
                f"{args.b_name}_acc": b_acc,
                "delta": a_acc - b_acc,
                "ci_low": ci_low,
                "ci_high": ci_high,
                f"{args.a_name}_win": a_win,
                f"{args.b_name}_win": b_win,
                "both_correct": both_correct,
                "both_wrong": both_wrong,
            }
        )
    return rows


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    args = parse_args()
    rows = summarize(args)
    fields = list(rows[0].keys()) if rows else []
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: fmt(row.get(field, "")) for field in fields})

    lines = [
        f"# Pairwise Bootstrap Report: {args.a_name} vs {args.b_name}",
        "",
        f"Bootstrap samples: {args.bootstrap_samples}; seed: {args.seed}.",
        "",
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(field, "")) for field in fields) + " |")
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
