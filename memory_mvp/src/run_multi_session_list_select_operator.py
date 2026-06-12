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
    parser = argparse.ArgumentParser(description="LLM-assisted list/select operator for multi-session QA.")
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


def is_supported_list_select(question: str) -> bool:
    q = question.lower()
    if re.search(r"\b(which|what)\b", q) and re.search(
        r"\b(most|largest|highest|least|lowest|smallest)\b", q
    ):
        return False
    if re.search(
        r"\b(how many|number of|total number|how much|total amount|total money|difference|how long)\b",
        q,
    ):
        return False
    if re.search(r"\b(when|what date|date|what time)\b", q):
        return False
    return bool(re.search(r"\b(list|what are|which)\b", q))


def build_prompt(sample: Sample, selected: list[MemoryItem]) -> str:
    evidence = format_composed_memories(selected, sample.question, mode="multi_session_evidence_chain")
    return f"""You are a list/select evidence operator for a long-term memory benchmark.

Task:
1. Use only user-specific evidence from candidate memories.
2. Return only items directly supported by evidence.
3. Ignore assistant recommendations, generic examples, and unrelated lists.
4. If the question asks for one item, return one concise item.
5. If the question asks for multiple items, return a comma-separated short list.
6. Return JSON only.

JSON schema:
{{
  "supported": true,
  "answer": "short answer or comma-separated list",
  "items": ["item 1", "item 2"],
  "evidence": ["brief support 1", "brief support 2"],
  "confidence": "high|medium|low"
}}

If unsupported:
{{
  "supported": false,
  "answer": "",
  "items": [],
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


def normalized(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def parse_response(raw: str) -> tuple[str | None, dict[str, Any]]:
    data = extract_json(raw)
    if not data:
        return None, {"parse_error": True, "raw_response": raw[:2000]}
    supported = bool(data.get("supported"))
    confidence = str(data.get("confidence", "")).lower()
    evidence = data.get("evidence") if isinstance(data.get("evidence"), list) else []
    answer = " ".join(str(data.get("answer") or "").split()).strip()
    items = data.get("items") if isinstance(data.get("items"), list) else []
    if not answer and items:
        answer = ", ".join(" ".join(str(x).split()).strip() for x in items if str(x).strip())
    if not supported or confidence != "high" or not answer or not evidence:
        return None, {"parse_error": False, **data, "raw_response": raw[:2000]}
    if len(answer) > 240:
        return None, {"parse_error": False, **data, "reason": "answer_too_long", "raw_response": raw[:2000]}
    return answer, {"parse_error": False, **data, "raw_response": raw[:2000]}


def should_override(prediction: str | None, fallback_row: dict[str, Any] | None) -> bool:
    if not prediction:
        return False
    base = "" if not fallback_row else str(fallback_row.get("prediction", ""))
    if normalized(base) == normalized(prediction):
        return False
    if not base or base.strip().upper() == "INSUFFICIENT":
        return True
    # Conservative: only overwrite generic or very long reader answers. This
    # operator is meant to recover structured list/select readout, not to
    # aggressively rewrite already concise answers.
    return len(base) > 160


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
    if question_type != "multi-session" or not is_supported_list_select(sample.question):
        return {
            **base,
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "multi_session_list_select_operator",
            "list_select_operator_used": False,
            "list_select_operator_info": {"operator": "unsupported"},
            "question_type": question_type,
        }

    selected = selected_memories_from_fallback(sample, fallback_row, budget)
    prompt = build_prompt(sample, selected)
    try:
        client = DeepSeekClient(model=model, max_retries=request_retries, retry_base_delay=request_retry_base)
        resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
        prediction, info = parse_response(resp.answer)
        latency_ms = round(resp.latency_ms, 3)
    except Exception as exc:  # keep long ablation runs from dying on one request
        prediction = None
        info = {"parse_error": True, "operator_error": repr(exc)}
        latency_ms = 0.0
    use_operator = should_override(prediction, fallback_row)
    row = {
        **base,
        "qid": sample.qid,
        "question": sample.question,
        "gold": sample.answer,
        "method": "multi_session_list_select_operator",
        "budget": str(budget),
        "budget_mode": "token",
        "selected_memory_ids": [m.id for m in selected],
        "num_selected": len(selected),
        "selected_memory_tokens": sum(m.tokens for m in selected),
        "raw_selected_memory_tokens": sum(m.tokens for m in selected),
        "list_select_operator_used": use_operator,
        "list_select_operator_info": {
            **info,
            "operator": "list_select",
            "latency_ms": latency_ms,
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
        progress("list_select_operator", done, total, started)
        for fut in as_completed(futures):
            idx = futures[fut]
            rows[idx] = fut.result()
            done += 1
            progress("list_select_operator", done, total, started)
    print()

    used = sum(1 for row in rows if row and row.get("list_select_operator_used"))
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            if row is None:
                continue
            if args.only_used and not row.get("list_select_operator_used"):
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {output_path}")
    print(f"operator_used={used} total={total}")


if __name__ == "__main__":
    main()
