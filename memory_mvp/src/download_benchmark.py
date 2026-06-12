from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable

from datasets import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="THUDM/LongBench")
    parser.add_argument("--subset", default="qasper")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max_samples", type=int, default=200)
    parser.add_argument("--output_dir", default="data/benchmarks")
    return parser.parse_args()


def to_jsonable(row: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        else:
            out[k] = json.loads(json.dumps(v, ensure_ascii=False))
    return out


def write_jsonl(rows: Iterable[Dict[str, Any]], output_path: Path) -> int:
    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    args = parse_args()
    ds = load_dataset(args.dataset, args.subset, split=args.split)
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_ds = args.dataset.replace("/", "__")
    output_path = output_dir / f"{safe_ds}__{args.subset}__{args.split}.jsonl"
    n = write_jsonl(ds, output_path)
    print(f"[saved] {output_path} samples={n}")


if __name__ == "__main__":
    main()
