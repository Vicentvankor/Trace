from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter a jsonl dataset by qids whose prediction field matches a value.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--field", required=True)
    parser.add_argument("--value", default="true")
    parser.add_argument("--output_jsonl", required=True)
    return parser.parse_args()


def matches(value: Any, expected: str) -> bool:
    expected_lower = expected.lower()
    if expected_lower in {"true", "false"}:
        return bool(value) is (expected_lower == "true")
    return str(value) == expected


def main() -> None:
    args = parse_args()
    keep_qids: set[str] = set()
    with Path(args.predictions).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if matches(row.get(args.field), args.value):
                keep_qids.add(str(row["qid"]))

    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    total = 0
    with Path(args.data).open("r", encoding="utf-8") as fin, out.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            if str(row["qid"]) in keep_qids:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1

    print(f"[saved] {out} kept={kept} total={total} matched_qids={len(keep_qids)}")


if __name__ == "__main__":
    main()
