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
    parser = argparse.ArgumentParser(
        description="LLM-assisted atomic claim extractor for multi-session count questions."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--max_output_tokens", type=int, default=384)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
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


def op_type(question: str) -> str:
    q = question.lower()
    if "how many" in q or "total number" in q:
        return "count"
    return "unsupported"


def memory_by_id(sample: Sample) -> dict[str, MemoryItem]:
    return {m.id: m for m in sample.memory_bank}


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


def build_prompt(sample: Sample, selected: list[MemoryItem]) -> str:
    evidence = format_composed_memories(selected, sample.question, mode="multi_session_evidence_chain")
    return f"""You are extracting countable evidence for a long-term memory question.

Task:
1. Read the question and candidate evidence rows.
2. Identify the distinct user-specific items/events that directly answer the question.
3. Ignore examples, recommendations, assistant suggestions, list numbers, dates, years, prices, and distractors.
4. Merge duplicate mentions of the same item/event.
5. Return JSON only.

JSON schema:
{{
  "items": [
    {{"canonical": "short normalized item/event name", "evidence": "brief supporting phrase"}}
  ]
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


_JUNK_CANONICAL_RE = re.compile(
    r"^(?:unknown|none|n/a|insufficient|item|event|appointment|thing|source|\d+)$",
    flags=re.IGNORECASE,
)


def canonicalize(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"[^a-z0-9\s'-]", " ", text)
    text = re.sub(r"\b(?:the|a|an|my|i|me|to|from|store|item|items)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -'")
    return text


def parse_items(raw: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    data = extract_json(raw)
    if not data:
        return [], {"parse_error": True, "raw": raw[:1000]}

    items_raw = data.get("items")
    if not isinstance(items_raw, list):
        return [], {"parse_error": True, "reason": "items_not_list", "raw": raw[:1000]}

    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for item in items_raw:
        if isinstance(item, dict):
            canonical = canonicalize(item.get("canonical") or item.get("item") or item.get("name"))
            evidence = str(item.get("evidence") or "")[:300]
        else:
            canonical = canonicalize(item)
            evidence = ""
        if not canonical or _JUNK_CANONICAL_RE.match(canonical):
            continue
        if canonical in seen:
            continue
        seen.add(canonical)
        items.append({"canonical": canonical, "evidence": evidence})
    return items, {"parse_error": False, "raw_item_count": len(items_raw)}


def first_number(text: Any) -> float | None:
    match = re.search(r"\d+(?:\.\d+)?", str(text or ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def should_override(items: list[dict[str, str]], fallback_row: dict[str, Any] | None = None) -> bool:
    # Keep the operator conservative. Very large counts usually mean the model
    # copied distractors from a recommendation/list instead of extracting user facts.
    if not (1 <= len(items) <= 20):
        return False

    fallback_prediction = "" if not fallback_row else str(fallback_row.get("prediction", ""))
    if not fallback_prediction or fallback_prediction.strip().upper() == "INSUFFICIENT":
        return True

    fallback_num = first_number(fallback_prediction)
    if fallback_num is None:
        return False

    # This extractor is designed to recover missed distinct items, not replace
    # arithmetic answers such as 190 pages, 15 hours, or 8 total meals.
    return fallback_num <= 1 and len(items) > fallback_num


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
    if question_type != "multi-session" or op_type(sample.question) != "count":
        return {
            **base,
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "count_claim_operator_used": False,
            "count_claim_operator_info": {"operator": "unsupported"},
            "method": "count_claim_operator",
        }

    selected = selected_memories_from_fallback(sample, fallback_row, budget)
    prompt = build_prompt(sample, selected)
    client = DeepSeekClient(model=model, max_retries=request_retries, retry_base_delay=request_retry_base)
    resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
    items, info = parse_items(resp.answer)
    use_operator = should_override(items, fallback_row)

    row = {
        **base,
        "qid": sample.qid,
        "question": sample.question,
        "gold": sample.answer,
        "method": "count_claim_operator",
        "budget": str(budget),
        "budget_mode": "token",
        "selected_memory_ids": [m.id for m in selected],
        "num_selected": len(selected),
        "selected_memory_tokens": sum(m.tokens for m in selected),
        "raw_selected_memory_tokens": sum(m.tokens for m in selected),
        "rendered_memory_tokens": max(1, len(format_composed_memories(selected, sample.question, mode="multi_session_evidence_chain").split())),
        "count_claim_operator_used": use_operator,
        "count_claim_operator_info": {
            **info,
            "items": items,
            "item_count": len(items),
            "latency_ms": round(resp.latency_ms, 3),
            "raw_response": resp.answer[:2000],
        },
        "question_type": sample.meta.get("question_type", "multi-session"),
    }
    if use_operator:
        row["prediction"] = str(len(items))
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
        progress("count_claim_operator", done, total, started)
        for fut in as_completed(futures):
            idx = futures[fut]
            rows[idx] = fut.result()
            done += 1
            progress("count_claim_operator", done, total, started)
    print()

    used = sum(1 for row in rows if row and row.get("count_claim_operator_used"))
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            if row is None:
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {output_path}")
    print(f"operator_used={used} total={total}")


if __name__ == "__main__":
    main()
