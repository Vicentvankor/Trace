from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compose a LoCoMo v10 label-free policy from a full v10 judged view, "
            "a fallback judged view, and a label-free graph-override selection. "
            "This avoids using LoCoMo category ids for graph routing while "
            "preserving the stronger v10 non-graph fallback surface."
        )
    )
    parser.add_argument("--v10_judged", required=True, type=Path)
    parser.add_argument("--fallback_judged", required=True, type=Path)
    parser.add_argument("--graph_judged", required=True, type=Path)
    parser.add_argument("--graph_predictions", required=True, type=Path)
    parser.add_argument("--output_jsonl", required=True, type=Path)
    parser.add_argument("--summary_csv", required=True, type=Path)
    parser.add_argument("--method", default="trace_v10_locomo_label_free_when_simple")
    return parser.parse_args()


def read_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("qid", ""))
            if not qid:
                raise ValueError(f"{path}:{line_no}: missing qid")
            rows[qid] = row
    return rows


def is_correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def category(row: dict[str, Any]) -> str:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    return str(
        row.get("locomo_category")
        or meta.get("locomo_category")
        or row.get("category")
        or row.get("question_type")
        or "unknown"
    )


def write_summary(rows: list[dict[str, Any]], path: Path) -> None:
    grouped: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    for row in rows:
        score = is_correct(row)
        all_scores.append(score)
        grouped[category(row)].append(score)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "n", "judge_accuracy"])
        writer.writeheader()
        writer.writerow(
            {
                "group": "overall",
                "n": len(all_scores),
                "judge_accuracy": f"{sum(all_scores) / len(all_scores):.4f}",
            }
        )
        for group, scores in sorted(grouped.items()):
            writer.writerow(
                {
                    "group": group,
                    "n": len(scores),
                    "judge_accuracy": f"{sum(scores) / len(scores):.4f}",
                }
            )


def main() -> None:
    args = parse_args()
    v10 = read_map(args.v10_judged)
    fallback = read_map(args.fallback_judged)
    graph_judged = read_map(args.graph_judged)
    graph_selected = set(read_map(args.graph_predictions))

    rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    for qid, v10_row in v10.items():
        if qid in graph_selected:
            row = dict(graph_judged[qid])
            source = "label_free_graph_override"
        elif "graph_gate_info" in v10_row:
            # v10_judged includes a category-gated graph override for this qid.
            # If the label-free graph policy did not select it, fall back to
            # the non-graph judged row so category metadata does not leak.
            row = dict(fallback[qid])
            source = "fallback_for_unselected_graph"
        else:
            row = dict(v10_row)
            source = "v10_fallback_view"
        row["method"] = args.method
        row["locomo_v10_label_free_source"] = source
        row["locomo_v10_label_free_uses_category"] = False
        row["locomo_v10_label_free_graph_policy"] = {
            "question_prefix": "when",
            "min_top_score": 7.0,
            "exclude_temporal_comparison": True,
        }
        rows.append(row)
        source_counts[source] += 1

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_summary(rows, args.summary_csv)
    acc = sum(is_correct(row) for row in rows) / len(rows)
    print(
        f"[saved] {args.output_jsonl} rows={len(rows)} acc={acc:.4f} "
        f"sources={dict(source_counts)}"
    )
    print(f"[saved] {args.summary_csv}")


if __name__ == "__main__":
    main()
