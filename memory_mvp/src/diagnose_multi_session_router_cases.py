from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose changed cases for multi-session operator routing.")
    parser.add_argument("--cases_csv", required=True, type=Path)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    return parser.parse_args()


def classify_question(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(which|what)\b.*\b(most|largest|highest|least|lowest|smallest)\b", q):
        return "argmax"
    if re.search(r"\b(how many|total number)\b.*\b(days?|hours?|weeks?|months?|years?)\b", q):
        return "duration_arithmetic"
    if re.search(r"\b(how long|how many years older|how many years will)\b", q):
        return "duration_arithmetic"
    if re.search(r"\b(how much|total amount|total money)\b", q):
        return "money_sum"
    if "how many" in q or "total number" in q:
        return "distinct_count"
    return "other"


def evidence_pattern(evidence: str) -> str:
    e = evidence.lower()
    if re.search(r"\bassistant:|recommend|suggest|notable museums|options|cost:", e):
        return "assistant_or_recommendation_noise"
    if re.search(r"\bday|days|hour|hours|year|years|week|weeks|month|months\b", e):
        return "temporal_quantity_noise"
    if re.search(r"\$\s*\d+|cost", e):
        return "money_noise"
    return "user_fact_like"


def route_recommendation(row: dict[str, str]) -> str:
    outcome = row["outcome"]
    qclass = classify_question(row["question"])
    epattern = evidence_pattern(row["operator_evidence"])
    if outcome == "win":
        return "keep_operator_pattern"
    if qclass in {"duration_arithmetic", "argmax"}:
        return f"route_to_future_{qclass}_operator"
    if epattern == "assistant_or_recommendation_noise":
        return "block_assistant_recommendation_evidence"
    if qclass == "money_sum" and epattern != "user_fact_like":
        return "block_money_noise"
    return "needs_better_evidence_grounding"


def main() -> None:
    args = parse_args()
    with args.cases_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    out_rows: list[dict[str, str]] = []
    for row in rows:
        qclass = classify_question(row["question"])
        epattern = evidence_pattern(row["operator_evidence"])
        out_rows.append(
            {
                **row,
                "question_class": qclass,
                "evidence_pattern": epattern,
                "router_recommendation": route_recommendation(row),
            }
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "outcome",
        "qid",
        "operator",
        "question_class",
        "evidence_pattern",
        "router_recommendation",
        "question",
        "gold",
        "base_prediction",
        "candidate_prediction",
        "operator_evidence",
    ]
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    counts: dict[str, int] = {}
    for row in out_rows:
        key = row["router_recommendation"]
        counts[key] = counts.get(key, 0) + 1

    lines = [
        "# Multi-Session Router Diagnosis",
        "",
        "Recommendation counts:",
        "",
        "| Recommendation | n |",
        "| --- | ---: |",
    ]
    for key, value in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {key} | {value} |")

    lines.extend(
        [
            "",
            "Cases:",
            "",
            "| Outcome | qid | Operator | Question Class | Evidence Pattern | Recommendation | Question | Base | Candidate |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in out_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["outcome"],
                    row["qid"],
                    row["operator"],
                    row["question_class"],
                    row["evidence_pattern"],
                    row["router_recommendation"],
                    row["question"].replace("|", "/")[:160],
                    row["base_prediction"].replace("|", "/")[:80],
                    row["candidate_prediction"].replace("|", "/")[:80],
                ]
            )
            + " |"
        )

    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")
    print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
