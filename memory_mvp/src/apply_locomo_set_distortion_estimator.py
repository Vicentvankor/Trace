#!/usr/bin/env python3
"""Choose between fallback and set-codeword answers with a distortion estimate.

The estimator is label-free: it sees the question, the fallback answer, the
set-codeword candidate, and the candidate evidence snippets, but not the gold
answer, judge label, benchmark category, or answer-source ids.  It is used only
for rows where the set codeword generated a supported alternative.
"""

from __future__ import annotations

import argparse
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


JUDGE_KEYS = {"judge_label", "judge_correct", "judge_reason", "judge_error"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--candidate_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--method", default="trace_locomo_set_distortion_estimator")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--max_output_tokens", type=int, default=180)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=0.5)
    parser.add_argument(
        "--guard_profile",
        choices=["standard", "event_safe"],
        default="standard",
        help="event_safe blocks set-codeword arbitration for event/time-focus questions where neighboring events are high-risk.",
    )
    return parser.parse_args()


def read_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def normalize(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def item_count(text: str) -> int:
    text = re.sub(r"\band\b", ",", text, flags=re.I)
    parts = [p.strip(" .;:") for p in re.split(r"[,/]|\\n|\\d+\\.", text) if p.strip(" .;:")]
    return len({normalize(p) for p in parts if normalize(p) and normalize(p) != "insufficient"})


def extract_json(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text.strip())
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def build_prompt(question: str, fallback: str, candidate: str, evidence: list[Any]) -> str:
    evidence_text = "\n".join(f"- {str(item)}" for item in evidence[:12])
    return f"""You are a rate-distortion gate for compressed conversational memory.

Choose the answer with lower expected semantic distortion for the question.
You do not see the gold answer. Use only the question and candidate evidence.

Decision rules:
1. Prefer the answer that satisfies every modifier in the question: person, time, relationship, purpose, event context, and requested property.
2. Do not prefer a shorter answer if it drops required items or the question's purpose.
3. Do not prefer a longer answer if it adds neighboring but unsupported values.
4. If fallback already directly answers the question and candidate is narrower, broader, or from a different event, choose fallback.
5. If candidate repairs an omitted exact value and is supported by evidence, choose candidate or merge.
6. If both are unsupported, choose insufficient.

Return JSON only:
{{
  "decision": "fallback|candidate|merge|insufficient",
  "answer": "final short answer",
  "reason": "short reason"
}}

Question:
{question}

Fallback answer:
{fallback}

Set-codeword candidate:
{candidate}

Candidate evidence:
{evidence_text}
"""


def parse_decision(raw: str, fallback: str, candidate: str) -> tuple[str, dict[str, Any]]:
    data = extract_json(raw)
    if not data:
        return fallback, {"parse_error": True, "raw_response": raw[:2000], "decision": "fallback"}
    decision = str(data.get("decision") or "fallback").strip().lower()
    answer = " ".join(str(data.get("answer") or "").split()).strip()
    if decision not in {"fallback", "candidate", "merge", "insufficient"}:
        decision = "fallback"
    if decision == "fallback":
        final = fallback
    elif decision == "candidate":
        final = candidate
    elif decision == "insufficient":
        final = "INSUFFICIENT"
    else:
        final = answer or candidate
    if not final:
        final = fallback or candidate or "INSUFFICIENT"
    return final, {"parse_error": False, **data, "raw_response": raw[:2000], "decision": decision}


EVENT_SAFE_BLOCK_RE = re.compile(
    r"\b("
    r"say about|said about|excited about|last weekend|last week|the weekend before|"
    r"the week before|before [a-z]+ \\d|after [a-z]+ \\d|recently|latest"
    r")\b",
    re.I,
)


def should_estimate(base: dict[str, Any], cand_row: dict[str, Any], guard_profile: str) -> tuple[bool, str]:
    info = cand_row.get("set_coverage_info") or {}
    candidate = str(info.get("candidate_prediction") or "").strip()
    fallback = str(base.get("prediction") or "").strip()
    question = str(base.get("question") or "")
    if guard_profile == "event_safe":
        if EVENT_SAFE_BLOCK_RE.search(question):
            return False, "event_safe_question_block"
        q = normalize(question)
        if "activities" in q and re.search(r"\b(partake|enjoy|do|done|does)\b", q) and item_count(fallback) >= 4:
            return False, "event_safe_broad_list_fallback"
    if not candidate:
        return False, "empty_candidate"
    if normalize(candidate) == normalize(fallback):
        return False, "same_answer"
    if str(info.get("confidence", "")).lower() not in {"high", "medium"}:
        return False, "low_confidence"
    if not info.get("evidence"):
        return False, "no_evidence"
    return True, "estimate"


def infer_one(
    qid: str,
    base: dict[str, Any],
    cand_row: dict[str, Any],
    model: str,
    max_output_tokens: int,
    request_retries: int,
    request_retry_base: float,
    guard_profile: str,
) -> dict[str, Any]:
    row = {k: v for k, v in base.items() if k not in JUDGE_KEYS}
    row.update(
        {
            "method": "trace_locomo_set_distortion_estimator",
            "set_distortion_estimator_used": False,
        }
    )
    estimate, reason = should_estimate(base, cand_row, guard_profile)
    info = cand_row.get("set_coverage_info") or {}
    row["set_coverage_info"] = info
    row["set_coverage_used"] = bool(cand_row.get("set_coverage_used"))
    if not estimate:
        row["set_distortion_info"] = {"reason": reason}
        row["set_distortion_guard_profile"] = guard_profile
        return row

    fallback = str(base.get("prediction") or "")
    candidate = str(info.get("candidate_prediction") or "")
    prompt = build_prompt(str(base.get("question") or ""), fallback, candidate, info.get("evidence") or [])
    started = time.perf_counter()
    try:
        client = DeepSeekClient(model=model, max_retries=request_retries, retry_base_delay=request_retry_base)
        resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
        final, parsed = parse_decision(resp.answer, fallback, candidate)
        latency_ms = round(resp.latency_ms, 3)
    except Exception as exc:
        final = fallback
        parsed = {"parse_error": True, "decision": "fallback", "operator_error": repr(exc)}
        latency_ms = round((time.perf_counter() - started) * 1000, 3)

    row["prediction"] = final
    row["set_distortion_estimator_used"] = normalize(final) != normalize(fallback)
    row["set_distortion_info"] = {
        "fallback_prediction": fallback,
        "candidate_prediction": candidate,
        "latency_ms": latency_ms,
        "guard_profile": guard_profile,
        **parsed,
    }
    return row


def progress(done: int, total: int, started: float) -> None:
    width = 28
    filled = int(width * done / max(1, total))
    elapsed = time.perf_counter() - started
    print(
        f"\rdistortion_gate [{'#' * filled}{'-' * (width - filled)}] {done}/{total} "
        f"({100*done/max(1,total):5.1f}%) elapsed={elapsed:.1f}s",
        end="",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    fallback = read_jsonl_map(Path(args.fallback_predictions))
    candidates = read_jsonl_map(Path(args.candidate_predictions))
    qids = list(fallback)
    out: list[dict[str, Any] | None] = [None] * len(qids)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
        futures = {
            ex.submit(
                infer_one,
                qid,
                fallback[qid],
                candidates.get(qid, fallback[qid]),
                args.model,
                args.max_output_tokens,
                args.request_retries,
                args.request_retry_base,
                args.guard_profile,
            ): idx
            for idx, qid in enumerate(qids)
        }
        done = 0
        progress(done, len(qids), started)
        for fut in as_completed(futures):
            idx = futures[fut]
            out[idx] = fut.result()
            done += 1
            if done == len(qids) or done % 5 == 0:
                progress(done, len(qids), started)
    print()
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    used = 0
    with output_path.open("w", encoding="utf-8") as f:
        for row in out:
            if row is None:
                continue
            row["method"] = args.method
            used += int(bool(row.get("set_distortion_estimator_used")))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {output_path}")
    print(f"rows={len(out)} estimator_changed={used}")


if __name__ == "__main__":
    main()
