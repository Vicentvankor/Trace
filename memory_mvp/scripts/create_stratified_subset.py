from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a deterministic stratified JSONL subset.")
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20260521)
    parser.add_argument("--group_key", default="question_type")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def group_value(row: dict[str, Any], key: str) -> str:
    if key in row and row[key] not in (None, ""):
        return str(row[key])
    meta = row.get("meta", {}) if isinstance(row.get("meta", {}), dict) else {}
    return str(meta.get(key, "unknown"))


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    rows = read_jsonl(Path(args.input_jsonl))
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[group_value(row, args.group_key)].append(row)

    groups = sorted(by_group)
    if not groups:
        raise ValueError("empty input")
    base = args.n // len(groups)
    remainder = args.n % len(groups)

    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    leftovers: list[dict[str, Any]] = []
    for idx, group in enumerate(groups):
        items = list(by_group[group])
        rng.shuffle(items)
        take = min(len(items), base + (1 if idx < remainder else 0))
        selected.extend(items[:take])
        counts[group] = take
        leftovers.extend(items[take:])

    if len(selected) < args.n:
        rng.shuffle(leftovers)
        for row in leftovers[: args.n - len(selected)]:
            selected.append(row)
            group = group_value(row, args.group_key)
            counts[group] = counts.get(group, 0) + 1

    selected = selected[: args.n]
    selected.sort(key=lambda row: str(row.get("qid", "")))

    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[saved] {out}")
    print(f"n={len(selected)} seed={args.seed}")
    for group in sorted(counts):
        print(f"{group}: {counts[group]}")


if __name__ == "__main__":
    main()
