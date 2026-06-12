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
from prompt.template import format_composed_memories
from retrieval.selectors import select_multi_session_chain_evidence_token_budget
from src.dataset_loader import MemoryItem, Sample, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-assisted duration arithmetic operator for multi-session QA.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--max_output_tokens", type=int, default=256)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def memory_by_id(sample: Sample) -> dict[str, MemoryItem]:
    return {memory.id: memory for memory in sample.memory_bank}


def selected_memories_from_fallback(
    sample: Sample,
    fallback_row: dict[str, Any] | None,
    budget: int,
) -> list[MemoryItem]:
    by_id = memory_by_id(sample)
    ids: list[str] = []
    if fallback_row:
        raw_ids = fallback_row.get("composed_memory_ids") or fallback_row.get("selected_memory_ids") or []
        ids = [str(x) for x in raw_ids if str(x) in by_id]
    if ids:
        return [by_id[x] for x in ids]
    return select_multi_session_chain_evidence_token_budget(sample.memory_bank, sample.question, budget)


def operation_type(question: str) -> str:
    q = question.lower()
    if re.search(
        r"\b(?:how many|what is the total number of|what was the total number of|total number of)\s+"
        r"(?:days?|hours?|weeks?|months?|years?)\b",
        q,
    ):
        return "duration_arithmetic"
    if re.search(r"\b(how long|how many years older|how many years will)\b", q):
        return "duration_arithmetic"
    return "unsupported"


def build_prompt(sample: Sample, selected: list[MemoryItem]) -> str:
    evidence = format_composed_memories(selected, sample.question, mode="multi_session_evidence_chain")
    return f"""You are a duration arithmetic operator for a long-term memory benchmark.

Task:
1. Use only user-specific evidence from the candidate memories.
2. Ignore assistant recommendations, generic lists, cost tables, examples, and unrelated numbers.
3. Answer only when the duration can be computed or directly supported.
4. If evidence is incomplete or ambiguous, return supported=false.
5. Return JSON only.

JSON schema:
{{
  "supported": true,
  "answer": "short answer with unit, e.g. 5 days",
  "unit": "days|hours|weeks|months|years",
  "calculation": "brief arithmetic, e.g. Jan 15 to Jan 20 = 5 days",
  "evidence": ["brief supporting phrase 1", "brief supporting phrase 2"],
  "confidence": "high|medium|low"
}}

If unsupported:
{{
  "supported": false,
  "answer": "",
  "unit": "",
  "calculation": "",
  "evidence": [],
  "confidence": "low"
}}

Question:
{sample.question}

Candidate evidence:
{evidence}
"""


def extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def first_number(text: Any) -> float | None:
    match = re.search(r"\d+(?:\.\d+)?", str(text or ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def normalize_answer(answer: Any, unit: Any) -> str:
    text = " ".join(str(answer or "").split()).strip()
    unit_text = str(unit or "").strip().lower()
    if not text:
        return ""
    if unit_text and unit_text not in text.lower():
        text = f"{text} {unit_text}"
    return text


def parse_response(raw: str) -> tuple[str | None, dict[str, Any]]:
    data = extract_json(raw)
    if not data:
        return None, {"parse_error": True, "raw_response": raw[:2000]}
    supported = bool(data.get("supported"))
    confidence = str(data.get("confidence", "")).lower()
    answer = normalize_answer(data.get("answer"), data.get("unit"))
    number = first_number(answer)
    evidence = data.get("evidence") if isinstance(data.get("evidence"), list) else []
    if not supported or confidence not in {"high", "medium"} or number is None or not evidence:
        return None, {"parse_error": False, **data, "raw_response": raw[:2000]}
    if number < 0 or number > 3650:
        return None, {"parse_error": False, **data, "reason": "implausible_duration", "raw_response": raw[:2000]}
    return answer, {"parse_error": False, **data, "raw_response": raw[:2000]}


def should_override(prediction: str | None, fallback_row: dict[str, Any] | None) -> bool:
    if not prediction:
        return False
    base = "" if not fallback_row else str(fallback_row.get("prediction", ""))
    if not base or base.strip().upper() == "INSUFFICIENT":
        return True
    base_num = first_number(base)
    pred_num = first_number(prediction)
    if base_num is None or pred_num is None:
        return False
    # Recover likely under-counting only. Do not overwrite a plausible larger
    # duration answer with another numeric answer.
    return base_num <= 1 and pred_num > base_num


def infer_one(
    sample: Sample,
    fallback_row: dict[str, Any] | None,
    budget: int,
    model: str,
    max_output_tokens: int,
    request_retries: int,
    request_retry_base: float,
) -> dict[str, Any]:
    base = dict(fallback_row or {})
    question_type = str(sample.meta.get("question_type", ""))
    op = operation_type(sample.question)
    if question_type != "multi-session" or op == "unsupported":
        return {
            **base,
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "multi_session_duration_operator",
            "duration_operator_used": False,
            "duration_operator_info": {"operator": "unsupported"},
            "question_type": question_type,
        }

    selected = selected_memories_from_fallback(sample, fallback_row, budget)
    prompt = build_prompt(sample, selected)
    client = DeepSeekClient(model=model, max_retries=request_retries, retry_base_delay=request_retry_base)
    resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
    prediction, info = parse_response(resp.answer)
    use_operator = should_override(prediction, fallback_row)
    row = {
        **base,
        "qid": sample.qid,
        "question": sample.question,
        "gold": sample.answer,
        "method": "multi_session_duration_operator",
        "budget": str(budget),
        "budget_mode": "token",
        "selected_memory_ids": [m.id for m in selected],
        "num_selected": len(selected),
        "selected_memory_tokens": sum(m.tokens for m in selected),
        "raw_selected_memory_tokens": sum(m.tokens for m in selected),
        "duration_operator_used": use_operator,
        "duration_operator_info": {
            **info,
            "operator": op,
            "latency_ms": round(resp.latency_ms, 3),
            "candidate_prediction": prediction or "",
        },
        "question_type": question_type,
    }
    if use_operator and prediction:
        row["prediction"] = prediction
    return row


def progress(prefix: str, done: int, total: int, start: float) -> None:
    width = 28
    filled = int(width * done / max(1, total))
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.perf_counter() - start
    print(f"\r{prefix} [{bar}] {done}/{total} ({100*done/max(1,total):5.1f}%) elapsed={elapsed:.1f}s", end="", flush=True)


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    if args.limit is not None:
        samples = samples[: args.limit]
    fallback = load_jsonl_map(Path(args.fallback_predictions))
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(samples)
    rows: list[dict[str, Any] | None] = [None] * total
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
        futures = {
            ex.submit(
                infer_one,
                sample,
                fallback.get(sample.qid),
                args.budget,
                args.model,
                args.max_output_tokens,
                args.request_retries,
                args.request_retry_base,
            ): idx
            for idx, sample in enumerate(samples)
        }
        done = 0
        progress("duration_operator", done, total, started)
        for fut in as_completed(futures):
            idx = futures[fut]
            rows[idx] = fut.result()
            done += 1
            progress("duration_operator", done, total, started)
    print()

    used = sum(1 for row in rows if row and row.get("duration_operator_used"))
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            if row is not None:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {output_path}")
    print(f"operator_used={used} total={total}")


if __name__ == "__main__":
    main()
