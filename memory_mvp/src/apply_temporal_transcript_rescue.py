#!/usr/bin/env python3
"""Apply a conservative high-rate temporal transcript decoder.

This is a paired-cached codebook composer: the low-rate TRACE row is kept by
default, and a high-rate temporal transcript row is used only when transparent
decoder-risk signals indicate that compression likely removed necessary
temporal evidence.  The script does not use gold answers or judge labels to
choose rows; existing judge labels are reused only to summarize paired results.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compose temporal transcript rescue over TRACE predictions.")
    parser.add_argument("--fallback_predictions", required=True, help="Cached judged TRACE predictions.")
    parser.add_argument("--transcript_predictions", required=True, help="Cached judged high-rate transcript predictions.")
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument("--comparison_md", default="")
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


def normalize(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def is_temporal(row: dict[str, Any]) -> bool:
    return (
        row.get("question_type") == "temporal-reasoning"
        or (row.get("meta") or {}).get("question_type") == "temporal-reasoning"
    )


def is_insufficient(text: Any) -> bool:
    value = normalize(text)
    return (
        not value
        or value.startswith("insufficient")
        or "not enough information" in value
        or "cannot determine" in value
        or "dont know" in value
    )


def is_exact_insufficient(text: Any) -> bool:
    return normalize(text) in {"insufficient", "not enough information", "cannot determine"}


def short_answer(text: Any, max_words: int = 16) -> bool:
    return len(str(text or "").split()) <= max_words


def confused_decoder_answer(text: Any) -> bool:
    value = str(text or "").lower()
    return len(value.split()) > 28 and (
        "however" in value
        or "therefore" in value
        or "no mention" in value
        or "question asks" in value
        or "insufficient" in value
    )


def ordered_set_question(question: str) -> bool:
    value = question.lower()
    return (
        ("first" in value and "second" in value and ("third" in value or "last" in value))
        or "order" in value
        or "among" in value
    )


def question_names(question: str) -> list[str]:
    names = re.findall(r"\b[A-Z][a-z]+\b", question)
    blocked = {"Who", "What", "When", "Where", "Which", "How", "Can", "Did", "The"}
    return [name for name in names if name not in blocked]


def candidate_covers_question_names(question: str, prediction: Any) -> bool:
    names = question_names(question)
    if len(names) < 2:
        return False
    pred = normalize(prediction)
    return all(name.lower() in pred for name in names)


def should_use_transcript(fallback: dict[str, Any], transcript: dict[str, Any]) -> tuple[bool, str]:
    if not is_temporal(fallback):
        return False, "non_temporal"
    transcript_prediction = transcript.get("prediction")
    if is_insufficient(transcript_prediction):
        return False, "transcript_abstains"
    if not short_answer(transcript_prediction):
        return False, "transcript_not_compact"

    fallback_prediction = fallback.get("prediction")
    selected_view = fallback.get("trace_rd_selected_view")
    question = str(fallback.get("question") or transcript.get("question") or "")

    if selected_view == "compact" and is_insufficient(fallback_prediction):
        return True, "compact_view_abstained"

    if (
        selected_view == "trace"
        and confused_decoder_answer(fallback_prediction)
        and not is_exact_insufficient(fallback_prediction)
        and ordered_set_question(question)
        and candidate_covers_question_names(question, transcript_prediction)
    ):
        return True, "ordered_set_decoder_confusion"

    return False, "no_rescue_condition"


def row_type(row: dict[str, Any]) -> str:
    return str(row.get("question_type") or (row.get("meta") or {}).get("question_type") or "unknown")


def row_context_tokens(row: dict[str, Any]) -> float:
    for key in ("rendered_memory_tokens", "selected_tokens", "input_tokens_est", "estimated_input_tokens"):
        value = row.get(key)
        if value not in (None, ""):
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    return 0.0


def main() -> None:
    args = parse_args()
    fallback = load_jsonl_map(Path(args.fallback_predictions))
    transcript = load_jsonl_map(Path(args.transcript_predictions))

    rows: list[dict[str, Any]] = []
    for qid, base in fallback.items():
        candidate = transcript.get(qid)
        use = False
        reason = "missing_transcript_candidate"
        if candidate is not None:
            use, reason = should_use_transcript(base, candidate)

        if use and candidate is not None:
            row = dict(candidate)
            row["trace_temporal_transcript_rescue_used"] = True
            row["trace_temporal_transcript_rescue_reason"] = reason
            row["trace_temporal_transcript_base_prediction"] = base.get("prediction")
            row["trace_temporal_transcript_base_view"] = base.get("trace_rd_selected_view")
            row["trace_temporal_transcript_base_correct"] = base.get("judge_correct")
        else:
            row = dict(base)
            row["trace_temporal_transcript_rescue_used"] = False
            row["trace_temporal_transcript_rescue_reason"] = reason
        rows.append(row)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    groups = ["overall"] + sorted({row_type(row) for row in rows})
    summary_rows: list[dict[str, Any]] = []
    for group in groups:
        items = rows if group == "overall" else [row for row in rows if row_type(row) == group]
        if not items:
            continue
        summary_rows.append(
            {
                "group": group,
                "n": len(items),
                "judge_accuracy": round(
                    sum(float(row.get("judge_correct", 0) or 0) for row in items) / len(items),
                    4,
                ),
                "avg_ctx": round(sum(row_context_tokens(row) for row in items) / len(items), 3),
                "transcript_rescue": sum(1 for row in items if row.get("trace_temporal_transcript_rescue_used")),
            }
        )

    summary_path = Path(args.summary_csv)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group", "n", "judge_accuracy", "avg_ctx", "transcript_rescue"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    fix = loss = tie = both_wrong = 0
    examples: list[tuple[str, str, str, str, str, str]] = []
    for row in rows:
        base = fallback[str(row["qid"])]
        base_correct = bool(float(base.get("judge_correct", 0) or 0))
        new_correct = bool(float(row.get("judge_correct", 0) or 0))
        if new_correct and not base_correct:
            fix += 1
            if row.get("trace_temporal_transcript_rescue_used"):
                examples.append(
                    (
                        "fix",
                        str(row["qid"]),
                        str(row.get("question")),
                        str(base.get("prediction")),
                        str(row.get("prediction")),
                        str(row.get("gold")),
                    )
                )
        elif base_correct and not new_correct:
            loss += 1
            if row.get("trace_temporal_transcript_rescue_used"):
                examples.append(
                    (
                        "loss",
                        str(row["qid"]),
                        str(row.get("question")),
                        str(base.get("prediction")),
                        str(row.get("prediction")),
                        str(row.get("gold")),
                    )
                )
        elif base_correct and new_correct:
            tie += 1
        else:
            both_wrong += 1

    if args.comparison_md:
        lines = [
            "# Temporal Transcript Rescue Comparison",
            "",
            f"Fallback: `{args.fallback_predictions}`",
            f"Transcript candidate: `{args.transcript_predictions}`",
            "",
            f"Pairwise: fixes={fix}, losses={loss}, ties={tie}, both_wrong={both_wrong}",
            "",
            "| outcome | qid | question | fallback | transcript | gold |",
            "|---|---|---|---|---|---|",
        ]
        for outcome, qid, question, old_pred, new_pred, gold in examples:
            safe = [x.replace("|", "\\|").replace("\n", " ") for x in (outcome, qid, question, old_pred, new_pred, gold)]
            lines.append("| " + " | ".join(safe) + " |")
        Path(args.comparison_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[saved] {out_path}")
    print(f"[saved] {summary_path}")
    print(f"pairwise fix={fix} loss={loss} tie={tie} both_wrong={both_wrong}")


if __name__ == "__main__":
    main()
