from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a stratified calibration/held-out JSONL split.")
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--calibration_jsonl", required=True)
    parser.add_argument("--heldout_jsonl", required=True)
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument("--calibration_size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def question_type(row: Dict) -> str:
    return row.get("question_type") or row.get("meta", {}).get("question_type") or "unknown"


def read_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def allocate(by_type: Dict[str, List[Dict]], calibration_size: int, total: int) -> Dict[str, int]:
    raw = {qt: calibration_size * (len(rows) / total) for qt, rows in by_type.items()}
    alloc = {qt: int(v) for qt, v in raw.items()}
    remaining = calibration_size - sum(alloc.values())
    ranked = sorted(((raw[qt] - alloc[qt], qt) for qt in by_type), reverse=True)
    for _, qt in ranked[:remaining]:
        alloc[qt] += 1
    return alloc


def split(rows: List[Dict], calibration_size: int, seed: int) -> Tuple[List[Dict], List[Dict]]:
    by_type: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        by_type[question_type(row)].append(row)

    rng = random.Random(seed)
    for group_rows in by_type.values():
        group_rows.sort(key=lambda r: r.get("qid", ""))
        rng.shuffle(group_rows)

    alloc = allocate(by_type, calibration_size, len(rows))
    calibration: List[Dict] = []
    heldout: List[Dict] = []
    for qt, group_rows in by_type.items():
        n = min(alloc[qt], len(group_rows))
        calibration.extend(group_rows[:n])
        heldout.extend(group_rows[n:])
    calibration.sort(key=lambda r: r.get("qid", ""))
    heldout.sort(key=lambda r: r.get("qid", ""))
    return calibration, heldout


def write_summary(path: Path, calibration: List[Dict], heldout: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for split_name, split_rows in [("calibration", calibration), ("heldout", heldout)]:
        counts = Counter(question_type(row) for row in split_rows)
        rows.append({"split": split_name, "question_type": "overall", "n": len(split_rows)})
        for qt, n in sorted(counts.items()):
            rows.append({"split": split_name, "question_type": qt, "n": n})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "question_type", "n"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rows = read_jsonl(Path(args.input_jsonl))
    calibration, heldout = split(rows, args.calibration_size, args.seed)
    write_jsonl(Path(args.calibration_jsonl), calibration)
    write_jsonl(Path(args.heldout_jsonl), heldout)
    write_summary(Path(args.summary_csv), calibration, heldout)
    print(f"[saved] calibration={args.calibration_jsonl} n={len(calibration)}")
    print(f"[saved] heldout={args.heldout_jsonl} n={len(heldout)}")
    print(f"[saved] summary={args.summary_csv}")


if __name__ == "__main__":
    main()
