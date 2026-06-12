#!/usr/bin/env python3
"""Arbitrate between fallback and preference-profile answers.

This decoder is a conservative preference-specific physical view selector.  It
does not use gold answers, judge labels, or answer-source ids.  It asks an LLM
to decide whether the fallback answer or a preference-profile candidate better
matches the user's request and uses concrete remembered constraints rather than
generic or off-domain advice.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.deepseek_client import DeepSeekClient


ARBITER_PROMPT = """You are choosing between two answers to a user-preference memory question.

Question:
{question}

Fallback answer:
{fallback}

Preference-profile candidate:
{candidate}

Choose the answer that better satisfies the user's personalized preference request.

Selection rules:
- Prefer the answer that uses concrete user-specific preferences, constraints, devices, brands, prior plans, or disliked alternatives.
- Prefer the answer that stays in the same domain as the question.
- Penalize generic advice, off-domain memories, or answers that ignore the main requested preference.
- If both answers are similarly specific or the candidate is only a paraphrase, keep the fallback.
- If either answer says INSUFFICIENT, choose it only when the other answer is unsupported or generic.

Return JSON only:
{{"choice": "fallback" or "candidate", "reason": "short reason"}}"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply preference answer arbitration.")
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--candidate_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument("--comparison_md", default="")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--max_output_tokens", type=int, default=80)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def is_preference(row: dict[str, Any]) -> bool:
    return (
        row.get("question_type") == "single-session-preference"
        or (row.get("meta") or {}).get("question_type") == "single-session-preference"
    )


def normalize(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def parse_response(text: str) -> tuple[str, str]:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            obj = json.loads(text[start : end + 1])
        else:
            return "fallback", f"unparseable: {text[:120]}"
    choice = normalize(obj.get("choice"))
    if choice not in {"fallback", "candidate"}:
        choice = "fallback"
    return choice, str(obj.get("reason", "")).strip()


def is_insufficient_answer(text: Any) -> bool:
    norm = normalize(text)
    return norm in {"insufficient", "not enough information", "unknown"} or norm.startswith("insufficient ")


def candidate_passes_conservative_guard(fallback_prediction: Any, reason: str) -> bool:
    """Accept candidate only when fallback has a visible decoder-risk signal.

    The arbiter is useful for preference questions, but it can over-select
    candidates that merely add detail to an already-good answer.  This guard is
    deliberately asymmetric: a candidate must beat a risky fallback, not just
    sound more personalized.  It uses only the fallback text and arbiter reason,
    never gold answers, judge labels, or source ids.
    """

    if is_insufficient_answer(fallback_prediction):
        return True

    reason_l = normalize(reason)
    weak_rewrite_markers = (
        "only a paraphrase",
        "paraphrase",
        "similarly specific",
        "identical",
        "slightly",
        "marginally",
        "more natural",
        "adds more specific",
        "adds a concrete",
    )
    if any(marker in reason_l for marker in weak_rewrite_markers):
        return False

    truncation_markers = (
        "truncated",
        "cut off",
        "cuts off",
        "mid-sentence",
        "incomplete",
    )
    if any(marker in reason_l for marker in truncation_markers):
        return True

    fallback_risk_markers = (
        "fallback ignores",
        "fallback only",
        "fallback includes off-domain",
        "fallback is off-domain",
        "fallback's off-domain",
        "fallback recommends a",
        "fallback gives generic",
        "fallback is generic",
        "fallback unhelpful",
    )
    strong_error_markers = (
        "wrong",
        "off-domain",
        "off domain",
        "ignores",
        "drama",
        "generic",
        "main requested preference",
    )
    return any(marker in reason_l for marker in fallback_risk_markers) and any(
        marker in reason_l for marker in strong_error_markers
    )


def arbitrate_one(
    qid: str,
    fallback: dict[str, Any],
    candidate: dict[str, Any],
    client: DeepSeekClient,
    max_output_tokens: int,
) -> dict[str, Any]:
    if not is_preference(fallback):
        row = dict(fallback)
        row["preference_arbitration_used"] = False
        row["preference_arbitration_choice"] = "fallback"
        row["preference_arbitration_reason"] = "non_preference"
        return row

    if normalize(fallback.get("prediction")) == normalize(candidate.get("prediction")):
        row = dict(fallback)
        row["preference_arbitration_used"] = False
        row["preference_arbitration_choice"] = "fallback"
        row["preference_arbitration_reason"] = "same_prediction"
        return row

    prompt = ARBITER_PROMPT.format(
        question=fallback.get("question") or candidate.get("question") or "",
        fallback=fallback.get("prediction", ""),
        candidate=candidate.get("prediction", ""),
    )
    resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
    raw_choice, reason = parse_response(resp.answer)
    guard_passed = raw_choice == "candidate" and candidate_passes_conservative_guard(
        fallback.get("prediction"),
        reason,
    )
    choice = "candidate" if guard_passed else "fallback"
    chosen = candidate if choice == "candidate" else fallback
    row = dict(chosen)
    row["preference_arbitration_used"] = choice == "candidate"
    row["preference_arbitration_choice"] = choice
    row["preference_arbitration_raw_choice"] = raw_choice
    row["preference_arbitration_guard_passed"] = guard_passed
    row["preference_arbitration_reason"] = reason
    row["preference_arbitration_fallback_prediction"] = fallback.get("prediction")
    row["preference_arbitration_candidate_prediction"] = candidate.get("prediction")
    return row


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


def render_progress(done: int, total: int, width: int = 28) -> str:
    ratio = done / max(1, total)
    filled = int(width * ratio)
    return f"preference_arbitration [{'#' * filled}{'-' * (width-filled)}] {done}/{total} ({ratio*100:5.1f}%)"


def main() -> None:
    args = parse_args()
    fallback = load_jsonl_map(Path(args.fallback_predictions))
    candidate = load_jsonl_map(Path(args.candidate_predictions))
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and out_path.exists():
        out_path.unlink()

    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists() and not args.overwrite:
        existing = load_jsonl_map(out_path)

    pending = [
        qid
        for qid in fallback
        if qid not in existing and qid in candidate
    ]
    client = DeepSeekClient(
        model=args.model,
        max_retries=args.request_retries,
        retry_base_delay=args.request_retry_base,
    )

    started = time.perf_counter()
    done = len(existing)
    total = len(fallback)
    print(render_progress(done, total), end="\r", flush=True)
    new_rows: dict[str, dict[str, Any]] = {}
    with out_path.open("a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
            futures = {
                ex.submit(
                    arbitrate_one,
                    qid,
                    fallback[qid],
                    candidate[qid],
                    client,
                    args.max_output_tokens,
                ): qid
                for qid in pending
            }
            for fut in as_completed(futures):
                qid = futures[fut]
                try:
                    row = fut.result()
                except Exception as exc:
                    row = dict(fallback[qid])
                    row["preference_arbitration_used"] = False
                    row["preference_arbitration_choice"] = "fallback"
                    row["preference_arbitration_reason"] = "arbitration_error"
                    row["preference_arbitration_error"] = str(exc)
                new_rows[qid] = row
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
                done += 1
                print(render_progress(done, total), end="\r", flush=True)
    print(f"{render_progress(total, total)} elapsed={time.perf_counter()-started:.1f}s")

    all_rows = dict(existing)
    all_rows.update(new_rows)
    rows = [all_rows.get(qid, fallback[qid]) for qid in fallback]

    # Rewrite in fallback order for deterministic downstream diffs.
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary_path = Path(args.summary_csv)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    groups = ["overall"] + sorted({row_type(row) for row in rows})
    with summary_path.open("w", encoding="utf-8", newline="") as f:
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
                    "judge_accuracy": round(
                        sum(float(row.get("judge_correct", 0) or 0) for row in items) / len(items),
                        4,
                    ),
                    "avg_ctx": round(sum(row_context_tokens(row) for row in items) / len(items), 3),
                    "candidate_chosen": sum(1 for row in items if row.get("preference_arbitration_used")),
                }
            )

    fix = loss = tie = both_wrong = 0
    examples: list[tuple[str, str, str, str, str, str]] = []
    for row in rows:
        base = fallback[str(row["qid"])]
        base_correct = bool(float(base.get("judge_correct", 0) or 0))
        new_correct = bool(float(row.get("judge_correct", 0) or 0))
        if new_correct and not base_correct:
            fix += 1
            examples.append(("fix", str(row["qid"]), str(row.get("question")), str(base.get("prediction")), str(row.get("prediction")), str(row.get("gold"))))
        elif base_correct and not new_correct:
            loss += 1
            examples.append(("loss", str(row["qid"]), str(row.get("question")), str(base.get("prediction")), str(row.get("prediction")), str(row.get("gold"))))
        elif base_correct and new_correct:
            tie += 1
        else:
            both_wrong += 1

    if args.comparison_md:
        lines = [
            "# Preference Arbitration Comparison",
            "",
            f"Fallback: `{args.fallback_predictions}`",
            f"Candidate: `{args.candidate_predictions}`",
            "",
            f"Pairwise: fixes={fix}, losses={loss}, ties={tie}, both_wrong={both_wrong}",
            "",
            "| outcome | qid | question | fallback | selected | gold |",
            "|---|---|---|---|---|---|",
        ]
        for item in examples:
            safe = [part.replace("|", "\\|").replace("\n", " ") for part in item]
            lines.append("| " + " | ".join(safe) + " |")
        Path(args.comparison_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[saved] {out_path}")
    print(f"[saved] {summary_path}")
    print(f"pairwise fix={fix} loss={loss} tie={tie} both_wrong={both_wrong}")


if __name__ == "__main__":
    main()
