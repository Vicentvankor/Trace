#!/usr/bin/env python3
"""Replay cached preference arbitration with a conservative no-gold guard."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.apply_preference_answer_arbitration import candidate_passes_conservative_guard


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay cached preference arbitration guard.")
    parser.add_argument("--fallback_predictions", required=True, type=Path)
    parser.add_argument("--candidate_predictions", required=True, type=Path)
    parser.add_argument("--arbitration_predictions", required=True, type=Path)
    parser.add_argument("--output_jsonl", required=True, type=Path)
    parser.add_argument("--summary_csv", required=True, type=Path)
    parser.add_argument("--comparison_md", required=True, type=Path)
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


def row_type(row: dict[str, Any]) -> str:
    return str(row.get("question_type") or (row.get("meta") or {}).get("question_type") or "unknown")


def row_context_tokens(row: dict[str, Any]) -> float:
    for key in ("rendered_memory_tokens", "selected_tokens", "input_tokens_est", "estimated_input_tokens"):
        value = row.get(key)
        if value in (None, ""):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def correct(row: dict[str, Any]) -> bool:
    return bool(float(row.get("judge_correct", 0) or 0))


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = ["overall"] + sorted({row_type(row) for row in rows})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group", "n", "judge_accuracy", "avg_ctx", "candidate_chosen"],
        )
        writer.writeheader()
        for group in groups:
            items = rows if group == "overall" else [row for row in rows if row_type(row) == group]
            if not items:
                continue
            writer.writerow(
                {
                    "group": group,
                    "n": len(items),
                    "judge_accuracy": round(sum(float(row.get("judge_correct", 0) or 0) for row in items) / len(items), 4),
                    "avg_ctx": round(sum(row_context_tokens(row) for row in items) / len(items), 3),
                    "candidate_chosen": sum(1 for row in items if row.get("preference_arbitration_used")),
                }
            )


def write_comparison(
    path: Path,
    *,
    fallback_path: Path,
    candidate_path: Path,
    arbitration_path: Path,
    examples: list[tuple[str, str, str, str, str, str, str]],
    fix: int,
    loss: int,
    tie: int,
    both_wrong: int,
    chosen: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Guarded Preference Arbitration Comparison",
        "",
        f"Fallback: `{fallback_path}`",
        f"Candidate: `{candidate_path}`",
        f"Cached arbitration: `{arbitration_path}`",
        "",
        f"Pairwise: fixes={fix}, losses={loss}, ties={tie}, both_wrong={both_wrong}, candidate_chosen={chosen}",
        "",
        "| outcome | qid | guard reason | question | fallback | selected | gold |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in examples:
        safe = [part.replace("|", "\\|").replace("\n", " ") for part in item]
        lines.append("| " + " | ".join(safe) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    fallback = load_jsonl_map(args.fallback_predictions)
    candidate = load_jsonl_map(args.candidate_predictions)
    arbitration = load_jsonl_map(args.arbitration_predictions)

    rows: list[dict[str, Any]] = []
    examples: list[tuple[str, str, str, str, str, str, str]] = []
    fix = loss = tie = both_wrong = chosen_count = 0
    for qid in fallback:
        base = fallback[qid]
        arb = arbitration.get(qid, base)
        cand = candidate.get(qid)
        reason = str(arb.get("preference_arbitration_reason", ""))
        raw_candidate = bool(arb.get("preference_arbitration_used")) and cand is not None
        use_candidate = raw_candidate and candidate_passes_conservative_guard(base.get("prediction"), reason)
        chosen = dict(cand if use_candidate and cand is not None else base)
        chosen["preference_arbitration_used"] = use_candidate
        chosen["preference_arbitration_choice"] = "candidate" if use_candidate else "fallback"
        chosen["preference_arbitration_raw_choice"] = "candidate" if raw_candidate else "fallback"
        chosen["preference_arbitration_guard_passed"] = use_candidate
        chosen["preference_arbitration_reason"] = reason
        chosen["preference_arbitration_fallback_prediction"] = base.get("prediction")
        chosen["preference_arbitration_candidate_prediction"] = cand.get("prediction") if cand else None
        rows.append(chosen)
        chosen_count += int(use_candidate)

        base_correct = correct(base)
        new_correct = correct(chosen)
        if new_correct and not base_correct:
            fix += 1
            examples.append(("fix", qid, reason, str(chosen.get("question")), str(base.get("prediction")), str(chosen.get("prediction")), str(chosen.get("gold"))))
        elif base_correct and not new_correct:
            loss += 1
            examples.append(("loss", qid, reason, str(chosen.get("question")), str(base.get("prediction")), str(chosen.get("prediction")), str(chosen.get("gold"))))
        elif base_correct and new_correct:
            tie += 1
        else:
            both_wrong += 1

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_summary(args.summary_csv, rows)
    write_comparison(
        args.comparison_md,
        fallback_path=args.fallback_predictions,
        candidate_path=args.candidate_predictions,
        arbitration_path=args.arbitration_predictions,
        examples=examples,
        fix=fix,
        loss=loss,
        tie=tie,
        both_wrong=both_wrong,
        chosen=chosen_count,
    )
    print(f"[saved] {args.output_jsonl}")
    print(f"[saved] {args.summary_csv}")
    print(f"pairwise fix={fix} loss={loss} tie={tie} both_wrong={both_wrong} candidate_chosen={chosen_count}")


if __name__ == "__main__":
    main()
