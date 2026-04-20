from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import exact_match, mean, simple_f1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, help="Prediction jsonl file")
    parser.add_argument("--report_csv", default="", help="Optional CSV to append summary row")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_path = Path(args.predictions)
    rows: List[Dict] = []
    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        raise ValueError(f"No rows found in {pred_path}")

    em = [exact_match(r["prediction"], r["gold"]) for r in rows]
    f1 = [simple_f1(r["prediction"], r["gold"]) for r in rows]
    avg_tokens = mean(float(r.get("estimated_input_tokens", 0.0)) for r in rows)
    avg_latency = mean(float(r.get("latency_ms", 0.0)) for r in rows)

    summary = {
        "method": rows[0].get("method", "unknown"),
        "budget": rows[0].get("budget", "unknown"),
        "n": len(rows),
        "accuracy_em": round(mean(em), 4),
        "f1": round(mean(f1), 4),
        "avg_input_tokens": round(avg_tokens, 2),
        "avg_latency_ms": round(avg_latency, 2),
    }
    print(summary)

    if args.report_csv:
        report_path = Path(args.report_csv)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        exists = report_path.exists()
        with report_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "method",
                    "budget",
                    "n",
                    "accuracy_em",
                    "f1",
                    "avg_input_tokens",
                    "avg_latency_ms",
                ],
            )
            if not exists:
                writer.writeheader()
            writer.writerow(summary)
        print(f"[saved] {report_path}")


if __name__ == "__main__":
    main()
