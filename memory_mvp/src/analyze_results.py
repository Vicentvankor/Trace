from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import exact_match, normalize_text, simple_f1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, help="Prediction jsonl file")
    parser.add_argument("--data", required=True, help="Processed dataset jsonl (with meta.question_type)")
    parser.add_argument("--output_csv", default="", help="Optional output csv for per-type report")
    return parser.parse_args()


def load_data_types(data_path: Path) -> Dict[str, str]:
    qtype = {}
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row["qid"])
            typ = row.get("meta", {}).get("question_type", "unknown")
            qtype[qid] = str(typ)
    return qtype


def main() -> None:
    args = parse_args()
    pred_path = Path(args.predictions)
    data_path = Path(args.data)
    qtype_map = load_data_types(data_path)

    rows: List[Dict] = []
    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No prediction rows found: {pred_path}")

    def is_insuff(x: object) -> bool:
        return normalize_text(x) == "insufficient"

    overall_nonins = 0
    overall_false_insuff = 0
    overall_gold_ins = 0
    overall_missed_ins = 0
    for r in rows:
        g, p = r["gold"], r["prediction"]
        if not is_insuff(g):
            overall_nonins += 1
            if is_insuff(p):
                overall_false_insuff += 1
        else:
            overall_gold_ins += 1
            if not is_insuff(p):
                overall_missed_ins += 1

    print("== Overall ==")
    em = sum(exact_match(r["prediction"], r["gold"]) for r in rows) / len(rows)
    f1 = sum(simple_f1(r["prediction"], r["gold"]) for r in rows) / len(rows)
    print(f"n={len(rows)} em={em:.4f} f1={f1:.4f}")
    if overall_nonins > 0:
        print(
            f"insufficient_false_positive_rate={overall_false_insuff / overall_nonins:.4f} "
            f"({overall_false_insuff}/{overall_nonins})"
        )
    if overall_gold_ins > 0:
        print(
            f"insufficient_miss_rate={overall_missed_ins / overall_gold_ins:.4f} "
            f"({overall_missed_ins}/{overall_gold_ins})"
        )

    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        grouped[qtype_map.get(str(r["qid"]), "unknown")].append(r)

    report_rows = []
    print("\n== By Question Type ==")
    for typ in sorted(grouped):
        grp = grouped[typ]
        n = len(grp)
        em_t = sum(exact_match(r["prediction"], r["gold"]) for r in grp) / max(1, n)
        f1_t = sum(simple_f1(r["prediction"], r["gold"]) for r in grp) / max(1, n)

        nonins = sum(1 for r in grp if not is_insuff(r["gold"]))
        false_ins = sum(1 for r in grp if (not is_insuff(r["gold"])) and is_insuff(r["prediction"]))
        gold_ins = sum(1 for r in grp if is_insuff(r["gold"]))
        miss_ins = sum(1 for r in grp if is_insuff(r["gold"]) and (not is_insuff(r["prediction"])))
        fpr = (false_ins / nonins) if nonins else 0.0
        miss = (miss_ins / gold_ins) if gold_ins else 0.0

        print(
            f"{typ:24s} n={n:3d} em={em_t:.4f} f1={f1_t:.4f} "
            f"ins_fp={fpr:.4f} ({false_ins}/{nonins}) "
            f"ins_miss={miss:.4f} ({miss_ins}/{gold_ins})"
        )
        report_rows.append(
            {
                "question_type": typ,
                "n": n,
                "em": round(em_t, 4),
                "f1": round(f1_t, 4),
                "insufficient_false_positive_rate": round(fpr, 4),
                "insufficient_false_positive_count": false_ins,
                "non_insufficient_count": nonins,
                "insufficient_miss_rate": round(miss, 4),
                "insufficient_miss_count": miss_ins,
                "gold_insufficient_count": gold_ins,
            }
        )

    if args.output_csv:
        out = Path(args.output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "question_type",
                    "n",
                    "em",
                    "f1",
                    "insufficient_false_positive_rate",
                    "insufficient_false_positive_count",
                    "non_insufficient_count",
                    "insufficient_miss_rate",
                    "insufficient_miss_count",
                    "gold_insufficient_count",
                ],
            )
            writer.writeheader()
            writer.writerows(report_rows)
        print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
