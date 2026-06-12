from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze LoCoMo judged predictions by heuristic answer type.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--question_type", default="")
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row["qid"])] = row
    return rows


def answer_type(question: object) -> str:
    q = " ".join(str(question).lower().split())
    if re.search(r"\bwould\b|\blikely\b|\bif\b.*\bhad(?:n't| not)?\b|\bif\b.*\bwere\b", q):
        return "counterfactual_or_likely"
    if re.search(r"\bpersonality\b|\btraits?\b|\bkind of person\b|\bconsidered\b", q):
        return "trait_or_identity"
    if re.search(r"\bprefer\b|\bfavorite\b|\blike\b|\benjoy\b|\binterest\b", q):
        return "preference"
    if re.search(r"\bhow many\b|\bnumber of\b|\btotal number\b|\blist\b|\bwhich\b", q):
        return "enumeration_or_selection"
    if re.search(r"\bwhen\b|\bbefore\b|\bafter\b|\bhow long\b|\bsoon\b|\brecent\b", q):
        return "temporal"
    if re.search(r"\bwhy\b|\bwhat made\b|\breason\b", q):
        return "causal_explanation"
    return "direct_lookup"


def is_insufficient(text: object) -> bool:
    return "insufficient" in str(text).lower()


def main() -> None:
    args = parse_args()
    data = load_jsonl_map(Path(args.data))
    preds = load_jsonl_map(Path(args.predictions))

    groups: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    examples: dict[tuple[str, str], list[str]] = defaultdict(list)

    for qid, pred in preds.items():
        sample = data.get(qid)
        if not sample:
            continue
        qtype = str(sample.get("meta", {}).get("locomo_category", sample.get("meta", {}).get("question_type", "")))
        if args.question_type and qtype != args.question_type:
            continue
        atype = answer_type(sample.get("question", ""))
        key = (qtype or "unknown", atype)
        stat = groups[key]
        stat["n"] += 1
        stat["judge_correct"] += float(pred.get("judge_correct", 0.0))
        stat["insufficient_pred"] += 1.0 if is_insufficient(pred.get("prediction", "")) else 0.0
        if float(pred.get("judge_correct", 0.0)) < 1.0 and len(examples[key]) < 5:
            examples[key].append(qid)

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "locomo_category",
                "answer_type",
                "n",
                "judge_accuracy",
                "insufficient_pred_rate",
                "wrong_example_qids",
            ],
        )
        writer.writeheader()
        for (qtype, atype), stat in sorted(groups.items(), key=lambda x: (-x[1]["n"], x[0])):
            n = stat["n"]
            writer.writerow(
                {
                    "locomo_category": qtype,
                    "answer_type": atype,
                    "n": int(n),
                    "judge_accuracy": f"{stat['judge_correct'] / n:.4f}" if n else "0.0000",
                    "insufficient_pred_rate": f"{stat['insufficient_pred'] / n:.4f}" if n else "0.0000",
                    "wrong_example_qids": " ".join(examples[(qtype, atype)]),
                }
            )

    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
