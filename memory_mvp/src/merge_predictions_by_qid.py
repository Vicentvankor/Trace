from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge override predictions into a base prediction file by qid.")
    parser.add_argument("--base", required=True)
    parser.add_argument("--override", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--method", default="")
    return parser.parse_args()


def load_map(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row["qid"])] = row
    return rows


def main() -> None:
    args = parse_args()
    override = load_map(Path(args.override))
    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    replaced = 0
    with Path(args.base).open("r", encoding="utf-8") as fin, out.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            base_row = json.loads(line)
            qid = str(base_row["qid"])
            row = override.get(qid, base_row)
            if qid in override:
                replaced += 1
                row = dict(row)
                row["base_method"] = base_row.get("method", "")
                row["merged_from_override"] = True
            else:
                row = dict(row)
                row["merged_from_override"] = False
            if args.method:
                row["method"] = args.method
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[saved] {out} total={total} replaced={replaced}")


if __name__ == "__main__":
    main()
