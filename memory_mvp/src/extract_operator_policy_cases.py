from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract wins/losses for a gated operator policy.")
    parser.add_argument("--base_judged", required=True, type=Path)
    parser.add_argument("--candidate_judged", required=True, type=Path)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=20)
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def is_correct(row: dict[str, Any] | None) -> bool:
    if not row:
        return False
    if "judge_correct" in row:
        return float(row.get("judge_correct") or 0.0) >= 0.5
    if "exact_match" in row:
        return float(row.get("exact_match") or 0.0) >= 0.5
    return str(row.get("judge_label", "")).lower() == "correct"


def one_line(value: Any, limit: int = 220) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


def operator_name(row: dict[str, Any]) -> str:
    info = row.get("multi_session_operator_info") or row.get("operator_info") or {}
    if isinstance(info, dict):
        return str(info.get("operator") or "")
    return ""


def operator_evidence(row: dict[str, Any]) -> str:
    info = row.get("multi_session_operator_info") or row.get("operator_info") or {}
    if not isinstance(info, dict):
        return ""
    evidence = info.get("evidence") or []
    if isinstance(evidence, list):
        return " ; ".join(one_line(x, 120) for x in evidence[:3])
    return one_line(evidence)


def main() -> None:
    args = parse_args()
    base = load_jsonl_map(args.base_judged)
    cand = load_jsonl_map(args.candidate_judged)

    rows: list[dict[str, Any]] = []
    counts = {"win": 0, "loss": 0, "same_correct": 0, "same_wrong": 0}
    for qid, cand_row in cand.items():
        if not cand_row.get("multi_session_operator_policy_used"):
            continue
        base_row = base.get(qid)
        base_ok = is_correct(base_row)
        cand_ok = is_correct(cand_row)
        if cand_ok and not base_ok:
            outcome = "win"
        elif base_ok and not cand_ok:
            outcome = "loss"
        elif cand_ok and base_ok:
            outcome = "same_correct"
        else:
            outcome = "same_wrong"
        counts[outcome] += 1
        rows.append(
            {
                "outcome": outcome,
                "qid": qid,
                "question_type": cand_row.get("question_type", ""),
                "operator": operator_name(cand_row),
                "question": one_line(cand_row.get("question")),
                "gold": one_line(cand_row.get("gold")),
                "base_prediction": one_line((base_row or {}).get("prediction")),
                "candidate_prediction": one_line(cand_row.get("prediction")),
                "operator_evidence": operator_evidence(cand_row),
            }
        )

    order = {"win": 0, "loss": 1, "same_correct": 2, "same_wrong": 3}
    rows.sort(key=lambda row: (order.get(str(row["outcome"]), 99), str(row["qid"])))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "outcome",
            "qid",
            "question_type",
            "operator",
            "question",
            "gold",
            "base_prediction",
            "candidate_prediction",
            "operator_evidence",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Operator Policy Cases",
        "",
        "Summary:",
        "",
        f"- wins: {counts['win']}",
        f"- losses: {counts['loss']}",
        f"- same_correct: {counts['same_correct']}",
        f"- same_wrong: {counts['same_wrong']}",
        "",
        "| Outcome | qid | Operator | Question | Gold | Base | Candidate | Evidence |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows[: args.limit]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["outcome"]),
                    str(row["qid"]),
                    str(row["operator"]),
                    str(row["question"]).replace("|", "/"),
                    str(row["gold"]).replace("|", "/"),
                    str(row["base_prediction"]).replace("|", "/"),
                    str(row["candidate_prediction"]).replace("|", "/"),
                    str(row["operator_evidence"]).replace("|", "/"),
                ]
            )
            + " |"
        )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")
    print(counts)


if __name__ == "__main__":
    main()
