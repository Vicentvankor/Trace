from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter a jsonl dataset by metadata fields.")
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--meta_key", required=True)
    parser.add_argument("--meta_value", required=True)
    return parser.parse_args()


def get_meta(row: dict[str, Any], key: str) -> Any:
    meta = row.get("meta", {})
    if isinstance(meta, dict):
        return meta.get(key)
    return None


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    total = 0
    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1
            row = json.loads(line)
            if get_meta(row, args.meta_key) == args.meta_value:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1

    print(f"[saved] {output_path} kept={kept} total={total}")


if __name__ == "__main__":
    main()
