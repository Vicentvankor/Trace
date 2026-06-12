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
    parser = argparse.ArgumentParser(description="LLM-assisted money arithmetic operator for multi-session QA.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--max_output_tokens", type=int, default=320)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--only_used", action="store_true")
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
    if not re.search(r"\b(how much|total amount|total money|difference in price|how much more)\b", q):
        return "unsupported"
    if not re.search(r"\b(money|spent|paid|cost|price|earned|raised|donated|dollars?|\$|pay)\b", q):
        return "unsupported"
    if re.search(r"\b(difference|how much more)\b", q):
        return "money_difference"
    return "money_sum"


def build_prompt(sample: Sample, selected: list[MemoryItem], op: str) -> str:
    evidence = format_composed_memories(selected, sample.question, mode="multi_session_evidence_chain")
    return f"""You are a money arithmetic operator for a long-term memory benchmark.

Task:
1. Use only user-specific evidence from the candidate memories.
2. Ignore assistant recommendations, generic examples, price tables, and unrelated numbers.
3. Extract only money amounts that answer the question.
4. For total questions, include all relevant user-specific amounts.
5. For difference questions, compare the two relevant amounts.
6. Return JSON only.

JSON schema:
{{
  "supported": true,
  "operation": "{op}",
  "answer": "short answer such as $185 or $750",
  "line_items": [
    {{"label": "brief item", "amount": 120, "evidence": "brief support"}}
  ],
  "calculation": "brief arithmetic",
  "confidence": "high|medium|low"
}}

If unsupported:
{{
  "supported": false,
  "operation": "{op}",
  "answer": "",
  "line_items": [],
  "calculation": "",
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


def money_number(value: Any) -> float | None:
    text = str(value or "").replace(",", "")
    match = re.search(r"[-+]?\$?\s*(\d+(?:\.\d+)?)", text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def format_money(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return f"${int(round(value)):,}"
    return f"${value:,.2f}"


def deterministic_answer(op: str, data: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    line_items = data.get("line_items")
    if not isinstance(line_items, list):
        return None, {"numeric_check": "missing_line_items"}
    amounts: list[float] = []
    parsed_items: list[dict[str, Any]] = []
    for item in line_items:
        if not isinstance(item, dict):
            continue
        amount = money_number(item.get("amount"))
        if amount is None:
            continue
        amounts.append(amount)
        parsed_items.append({"label": item.get("label", ""), "amount": amount})
    if op == "money_sum":
        if len(amounts) < 1:
            return None, {"numeric_check": "not_enough_amounts"}
        return format_money(sum(amounts)), {"numeric_check": "sum", "numeric_items": parsed_items}
    if op == "money_difference":
        if len(amounts) < 2:
            return None, {"numeric_check": "not_enough_amounts"}
        return format_money(max(amounts) - min(amounts)), {"numeric_check": "difference", "numeric_items": parsed_items}
    return None, {"numeric_check": "unsupported_op"}


def parse_response(op: str, raw: str) -> tuple[str | None, dict[str, Any]]:
    data = extract_json(raw)
    if not data:
        return None, {"parse_error": True, "raw_response": raw[:2000]}
    supported = bool(data.get("supported"))
    confidence = str(data.get("confidence", "")).lower()
    if not supported or confidence != "high":
        return None, {"parse_error": False, **data, "raw_response": raw[:2000]}
    prediction, numeric_info = deterministic_answer(op, data)
    if not prediction:
        return None, {"parse_error": False, **data, **numeric_info, "raw_response": raw[:2000]}
    return prediction, {"parse_error": False, **data, **numeric_info, "raw_response": raw[:2000]}


def normalized(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def should_override(prediction: str | None, fallback_row: dict[str, Any] | None) -> bool:
    if not prediction:
        return False
    base = "" if not fallback_row else str(fallback_row.get("prediction", ""))
    if normalized(base) == normalized(prediction):
        return False
    if not base or base.strip().upper() == "INSUFFICIENT":
        return True
    return money_number(prediction) is not None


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
            "method": "multi_session_money_operator",
            "money_operator_used": False,
            "money_operator_info": {"operator": "unsupported"},
            "question_type": question_type,
        }

    selected = selected_memories_from_fallback(sample, fallback_row, budget)
    prompt = build_prompt(sample, selected, op)
    client = DeepSeekClient(model=model, max_retries=request_retries, retry_base_delay=request_retry_base)
    resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
    prediction, info = parse_response(op, resp.answer)
    use_operator = should_override(prediction, fallback_row)
    row = {
        **base,
        "qid": sample.qid,
        "question": sample.question,
        "gold": sample.answer,
        "method": "multi_session_money_operator",
        "budget": str(budget),
        "budget_mode": "token",
        "selected_memory_ids": [m.id for m in selected],
        "num_selected": len(selected),
        "selected_memory_tokens": sum(m.tokens for m in selected),
        "raw_selected_memory_tokens": sum(m.tokens for m in selected),
        "money_operator_used": use_operator,
        "money_operator_info": {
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
        progress("money_operator", done, total, started)
        for fut in as_completed(futures):
            idx = futures[fut]
            rows[idx] = fut.result()
            done += 1
            progress("money_operator", done, total, started)
    print()

    used = sum(1 for row in rows if row and row.get("money_operator_used"))
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            if row is None:
                continue
            if args.only_used and not row.get("money_operator_used"):
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {output_path}")
    print(f"operator_used={used} total={total}")


if __name__ == "__main__":
    main()
