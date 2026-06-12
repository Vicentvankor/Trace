from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from memory_compiler import stage_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the frozen memory compiler stage manifest.")
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--output_csv", type=Path, required=True)
    args = parser.parse_args()

    rows = stage_manifest()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fields = ["name", "task", "schema", "operator", "implementation", "uses_llm", "description"]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[saved] {args.output_json}")
    print(f"[saved] {args.output_csv}")


if __name__ == "__main__":
    main()
