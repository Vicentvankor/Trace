from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output_csv", default="")
    return parser.parse_args()


def locomo_evidence_to_sessions(evidence: object) -> Set[str]:
    sessions: Set[str] = set()
    if not isinstance(evidence, list):
        return sessions
    for item in evidence:
        text = str(item)
        if not text.startswith("D"):
            continue
        day = text[1:].split(":", 1)[0]
        if day.isdigit():
            sessions.add(f"session_{int(day)}")
    return sessions


def load_answer_sessions(path: Path) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row["qid"])
            meta = row.get("meta", {}) or {}
            ids = {str(x) for x in meta.get("answer_session_ids", [])}
            if not ids:
                ids = locomo_evidence_to_sessions(meta.get("evidence", []))
            out[qid] = ids
    return out


def summarize(pred_path: Path, answer_sessions: Dict[str, Set[str]]) -> Dict[str, object]:
    rows: List[Dict] = []
    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No rows in {pred_path}")

    hit_any = 0
    full_cover = 0
    recall_sum = 0.0
    covered_count = 0
    gold_count = 0
    for row in rows:
        gold = answer_sessions.get(str(row["qid"]), set())
        selected = {str(x) for x in row.get("selected_memory_ids", [])}
        overlap = gold & selected
        if overlap:
            hit_any += 1
        if gold and gold <= selected:
            full_cover += 1
        if gold:
            recall_sum += len(overlap) / len(gold)
        covered_count += len(overlap)
        gold_count += len(gold)

    first = rows[0]
    return {
        "file": str(pred_path),
        "method": first.get("method", "unknown"),
        "budget": first.get("budget", "unknown"),
        "n": len(rows),
        "hit_any_rate": round(hit_any / len(rows), 4),
        "full_cover_rate": round(full_cover / len(rows), 4),
        "mean_session_recall": round(recall_sum / len(rows), 4),
        "micro_session_recall": round((covered_count / gold_count) if gold_count else 0.0, 4),
        "covered_sessions": covered_count,
        "gold_sessions": gold_count,
    }


def main() -> None:
    args = parse_args()
    answer_sessions = load_answer_sessions(Path(args.data))
    summaries = [summarize(Path(p), answer_sessions) for p in args.predictions]
    for s in summaries:
        print(
            f"{s['method']}@{s['budget']} n={s['n']} "
            f"hit_any={s['hit_any_rate']} full_cover={s['full_cover_rate']} "
            f"mean_recall={s['mean_session_recall']}"
        )
    if args.output_csv:
        out = Path(args.output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)
        print(f"[saved] {out}")


if __name__ == "__main__":
    main()
