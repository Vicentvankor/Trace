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
    parser = argparse.ArgumentParser(description="LLM-assisted argmax operator for multi-session QA.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--max_output_tokens", type=int, default=256)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--only_used", action="store_true", help="Write only rows where the argmax operator was used.")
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


def is_supported_argmax(question: str) -> bool:
    q = question.lower()
    if not re.search(r"\b(which|what)\b", q):
        return False
    if not re.search(r"\b(most|largest|highest|least|lowest|smallest)\b", q):
        return False
    # Exclude composition questions that ask for a total after selecting a
    # max item. They need a separate select-then-sum operator.
    if re.search(r"\btotal number of\b", q):
        return False
    return True


def build_prompt(sample: Sample, selected: list[MemoryItem]) -> str:
    evidence = format_composed_memories(selected, sample.question, mode="multi_session_evidence_chain")
    return f"""You are an argmax evidence operator for a long-term memory benchmark.

Task:
1. Use only user-specific evidence from the candidate memories.
2. Compare the relevant quantities across candidate entities.
3. Ignore assistant recommendations, generic examples, price tables, and unrelated numbers.
4. Return the entity with the largest/highest/most value only when evidence supports the comparison.
5. Return JSON only.

JSON schema:
{{
  "supported": true,
  "answer": "short entity answer",
  "criterion": "what was maximized",
  "comparisons": [
    {{"entity": "name", "value": "quantity", "evidence": "brief support"}}
  ],
  "confidence": "high|medium|low"
}}

If unsupported:
{{
  "supported": false,
  "answer": "",
  "criterion": "",
  "comparisons": [],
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


def number_from_value(value: Any) -> float | None:
    text = str(value or "").replace(",", "")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def numeric_argmax_from_comparisons(
    question: str,
    comparisons: Any,
) -> tuple[str | None, dict[str, Any]]:
    if not isinstance(comparisons, list) or len(comparisons) < 2:
        return None, {"numeric_check": "not_enough_comparisons"}

    parsed: list[tuple[str, float, dict[str, Any]]] = []
    for comparison in comparisons:
        if not isinstance(comparison, dict):
            continue
        entity = " ".join(str(comparison.get("entity") or "").split()).strip()
        value = number_from_value(comparison.get("value"))
        if entity and value is not None:
            parsed.append((entity, value, comparison))
    if len(parsed) < 2:
        return None, {"numeric_check": "not_enough_numeric_values"}

    q = question.lower()
    minimize = bool(re.search(r"\b(least|lowest|smallest)\b", q))
    winner = min(parsed, key=lambda item: item[1]) if minimize else max(parsed, key=lambda item: item[1])
    return winner[0], {
        "numeric_check": "used",
        "numeric_direction": "min" if minimize else "max",
        "numeric_winner_value": winner[1],
        "numeric_candidates": [{"entity": entity, "value": value} for entity, value, _ in parsed],
    }


def parse_response(question: str, raw: str) -> tuple[str | None, dict[str, Any]]:
    data = extract_json(raw)
    if not data:
        return None, {"parse_error": True, "raw_response": raw[:2000]}
    answer = " ".join(str(data.get("answer") or "").split()).strip()
    comparisons = data.get("comparisons")
    confidence = str(data.get("confidence", "")).lower()
    supported = bool(data.get("supported"))
    if not supported or confidence != "high" or not answer:
        return None, {"parse_error": False, **data, "raw_response": raw[:2000]}
    if not isinstance(comparisons, list) or len(comparisons) < 2:
        return None, {"parse_error": False, **data, "reason": "not_enough_comparisons", "raw_response": raw[:2000]}
    numeric_prediction, numeric_info = numeric_argmax_from_comparisons(question, comparisons)
    prediction = numeric_prediction or answer
    return prediction, {
        "parse_error": False,
        **data,
        **numeric_info,
        "model_answer": answer,
        "raw_response": raw[:2000],
    }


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
    if question_type != "multi-session" or not is_supported_argmax(sample.question):
        return {
            **base,
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "multi_session_argmax_operator",
            "argmax_operator_used": False,
            "argmax_operator_info": {"operator": "unsupported"},
            "question_type": question_type,
        }

    selected = selected_memories_from_fallback(sample, fallback_row, budget)
    prompt = build_prompt(sample, selected)
    client = DeepSeekClient(model=model, max_retries=request_retries, retry_base_delay=request_retry_base)
    resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
    prediction, info = parse_response(sample.question, resp.answer)
    use_operator = bool(prediction)
    row = {
        **base,
        "qid": sample.qid,
        "question": sample.question,
        "gold": sample.answer,
        "method": "multi_session_argmax_operator",
        "budget": str(budget),
        "budget_mode": "token",
        "selected_memory_ids": [m.id for m in selected],
        "num_selected": len(selected),
        "selected_memory_tokens": sum(m.tokens for m in selected),
        "raw_selected_memory_tokens": sum(m.tokens for m in selected),
        "argmax_operator_used": use_operator,
        "argmax_operator_info": {
            **info,
            "operator": "argmax",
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
        progress("argmax_operator", done, total, started)
        for fut in as_completed(futures):
            idx = futures[fut]
            rows[idx] = fut.result()
            done += 1
            progress("argmax_operator", done, total, started)
    print()

    used = sum(1 for row in rows if row and row.get("argmax_operator_used"))
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            if row is not None:
                if args.only_used and not row.get("argmax_operator_used"):
                    continue
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {output_path}")
    print(f"operator_used={used} total={total}")


if __name__ == "__main__":
    main()
