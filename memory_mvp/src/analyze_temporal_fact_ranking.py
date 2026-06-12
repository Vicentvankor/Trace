from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--facts_jsonl", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", default="")
    parser.add_argument("--topks", nargs="+", default=["2", "4", "8", "12"])
    parser.add_argument("--output_csv", required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_gold_sources(path: Path) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[str(row["qid"])] = {str(x) for x in row.get("meta", {}).get("answer_session_ids", [])}
    return out


def classify_question(question: str) -> str:
    q = question.lower()
    if "how many days" in q:
        return "duration_days"
    if "how many weeks" in q:
        return "duration_weeks"
    if "how many months" in q:
        return "duration_months"
    if "which event happened first" in q or ("which" in q and " first" in q):
        return "which_first"
    if "order of" in q or "earliest to latest" in q:
        return "ordering"
    if "ago" in q:
        return "relative_ago"
    return "other_temporal"


def fact_score(fact: Dict) -> float:
    return (
        3.0 * float(fact.get("question_overlap", 0))
        + 2.0 * float(bool(fact.get("has_explicit_date")))
        + 1.0 * float(bool(fact.get("has_relative_time")))
        + 0.5 * float(bool(fact.get("has_temporal_verb")))
    )


def summarize(rows: List[Dict], group: str, topk: int) -> Dict[str, object]:
    n = len(rows)
    return {
        "group": group,
        "topk": topk,
        "n": n,
        "hit_any_source_rate": round(sum(float(r["hit_any"]) for r in rows) / n, 4) if n else 0.0,
        "full_cover_source_rate": round(sum(float(r["full_cover"]) for r in rows) / n, 4) if n else 0.0,
        "mean_source_recall": round(sum(float(r["source_recall"]) for r in rows) / n, 4) if n else 0.0,
        "avg_unique_sources": round(sum(float(r["unique_sources"]) for r in rows) / n, 2) if n else 0.0,
    }


def main() -> None:
    args = parse_args()
    topks = [int(x) for x in args.topks]
    gold_sources = load_gold_sources(Path(args.data))
    data_rows = {str(r["qid"]): r for r in load_jsonl(Path(args.data))}
    pred_rows = {str(r["qid"]): r for r in load_jsonl(Path(args.predictions))} if args.predictions else {}

    facts_by_qid: Dict[str, List[Dict]] = {}
    for fact in load_jsonl(Path(args.facts_jsonl)):
        facts_by_qid.setdefault(str(fact["qid"]), []).append(fact)
    for facts in facts_by_qid.values():
        facts.sort(key=lambda f: (-fact_score(f), int(f.get("time", 0)), str(f.get("chunk_id", "")), int(f.get("sentence_index", 0))))

    output_rows: List[Dict[str, object]] = []
    for topk in topks:
        detail_rows: List[Dict] = []
        for qid, gold in gold_sources.items():
            facts = facts_by_qid.get(qid, [])[:topk]
            selected_sources = {str(f.get("source_id", "")) for f in facts}
            overlap = gold & selected_sources
            source_recall = len(overlap) / len(gold) if gold else 0.0
            pred = pred_rows.get(qid, {})
            detail_rows.append(
                {
                    "qid": qid,
                    "question_subtype": classify_question(str(data_rows.get(qid, {}).get("question", ""))),
                    "prediction_correct": float(pred.get("judge_correct", 0.0)) if pred else "",
                    "hit_any": 1.0 if overlap else 0.0,
                    "full_cover": 1.0 if gold and gold <= selected_sources else 0.0,
                    "source_recall": source_recall,
                    "unique_sources": len(selected_sources),
                }
            )

        output_rows.append(summarize(detail_rows, "all", topk))
        if pred_rows:
            correct = [r for r in detail_rows if r["prediction_correct"] != "" and float(r["prediction_correct"]) >= 1.0]
            wrong = [r for r in detail_rows if r["prediction_correct"] != "" and float(r["prediction_correct"]) < 1.0]
            output_rows.append(summarize(correct, "correct", topk))
            output_rows.append(summarize(wrong, "wrong", topk))

        by_subtype: Dict[str, List[Dict]] = {}
        for row in detail_rows:
            by_subtype.setdefault(str(row["question_subtype"]), []).append(row)
        for subtype, subtype_rows in sorted(by_subtype.items()):
            output_rows.append(summarize(subtype_rows, subtype, topk))

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)

    for row in output_rows:
        if row["group"] in {"all", "correct", "wrong"}:
            print(
                f"{row['group']}@{row['topk']}: hit_any={row['hit_any_source_rate']} "
                f"full_cover={row['full_cover_source_rate']} recall={row['mean_source_recall']}"
            )
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
