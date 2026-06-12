from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.selectors import select_ours_adaptive, select_ours_coverage
from src.dataset_loader import load_dataset


def parse_float_list(values: List[str]) -> List[float]:
    return [float(v) for v in values]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--max_k", type=int, default=32)
    parser.add_argument("--thresholds", nargs="+", default=["0.02", "0.05", "0.10", "0.15", "0.20"])
    parser.add_argument("--fixed_budgets", nargs="+", default=["4", "8", "16", "32"])
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--gamma", type=float, default=0.0)
    parser.add_argument("--output_csv", required=True)
    return parser.parse_args()


def load_answer_sessions(path: Path) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            out[str(row["qid"])] = {str(x) for x in row.get("meta", {}).get("answer_session_ids", [])}
    return out


def compute_recall(selected_ids: Iterable[str], gold_ids: Set[str]) -> Dict[str, float]:
    selected = {str(x) for x in selected_ids}
    overlap = selected & gold_ids
    return {
        "hit_any": 1.0 if overlap else 0.0,
        "full_cover": 1.0 if gold_ids and gold_ids <= selected else 0.0,
        "session_recall": len(overlap) / len(gold_ids) if gold_ids else 0.0,
        "covered": float(len(overlap)),
        "gold": float(len(gold_ids)),
    }


def summarize(rows: List[Dict[str, float]], selected_counts: List[int]) -> Dict[str, float]:
    n = max(1, len(rows))
    gold_total = sum(r["gold"] for r in rows)
    return {
        "hit_any_rate": sum(r["hit_any"] for r in rows) / n,
        "full_cover_rate": sum(r["full_cover"] for r in rows) / n,
        "mean_session_recall": sum(r["session_recall"] for r in rows) / n,
        "micro_session_recall": sum(r["covered"] for r in rows) / gold_total if gold_total else 0.0,
        "avg_selected": sum(selected_counts) / max(1, len(selected_counts)),
    }


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    answer_sessions = load_answer_sessions(Path(args.data))
    rows_out: List[Dict[str, object]] = []

    for budget in [int(x) for x in args.fixed_budgets]:
        recall_rows = []
        selected_counts = []
        for sample in samples:
            selected = select_ours_coverage(
                sample.memory_bank,
                sample.question,
                budget,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
            )
            recall_rows.append(compute_recall([m.id for m in selected], answer_sessions.get(sample.qid, set())))
            selected_counts.append(len(selected))
        summary = summarize(recall_rows, selected_counts)
        rows_out.append(
            {
                "method": "ours_coverage",
                "max_k": budget,
                "threshold": "",
                **{k: round(v, 4) for k, v in summary.items()},
            }
        )

    for threshold in parse_float_list(args.thresholds):
        recall_rows = []
        selected_counts = []
        for sample in samples:
            selected = select_ours_adaptive(
                sample.memory_bank,
                sample.question,
                args.max_k,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
                threshold=threshold,
            )
            recall_rows.append(compute_recall([m.id for m in selected], answer_sessions.get(sample.qid, set())))
            selected_counts.append(len(selected))
        summary = summarize(recall_rows, selected_counts)
        rows_out.append(
            {
                "method": "ours_adaptive",
                "max_k": args.max_k,
                "threshold": threshold,
                **{k: round(v, 4) for k, v in summary.items()},
            }
        )

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"[saved] {out}")
    for row in rows_out:
        print(row)


if __name__ == "__main__":
    main()
