from __future__ import annotations

import argparse
import json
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


PROMPT = """You are a precise evidence-table reader for a long-term memory benchmark.

The memories below have been compiled into an operator-aware multi-session table.
Use the table to answer the question.

Rules:
1. For count, total, duration, argmax, or list questions, reason over the table rows before answering.
2. Include only rows that exactly match the requested object and scope.
3. Ignore generic assistant suggestions, examples, unrelated numbers, and distractors.
4. If evidence is partial but enough to answer, give the best supported short answer.
5. Only answer INSUFFICIENT when the table has no usable evidence.

[Compiled Evidence Table]
{evidence}

[Question]
{question}

Answer with a short final answer only."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM reader over a multi-session chain/table evidence schema.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--selection", default="chain", choices=["chain", "fallback"])
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--max_output_tokens", type=int, default=96)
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


def selected_from_fallback(sample: Sample, fallback_row: dict[str, Any] | None) -> list[MemoryItem]:
    if not fallback_row:
        return []
    by_id = memory_by_id(sample)
    ids = [str(x) for x in fallback_row.get("composed_memory_ids") or fallback_row.get("selected_memory_ids") or []]
    return [by_id[mid] for mid in ids if mid in by_id]


def select_memories(sample: Sample, fallback_row: dict[str, Any] | None, budget: int, selection: str) -> list[MemoryItem]:
    if selection == "fallback":
        selected = selected_from_fallback(sample, fallback_row)
        if selected:
            return selected
    return select_multi_session_chain_evidence_token_budget(sample.memory_bank, sample.question, budget)


def build_prompt(sample: Sample, selected: list[MemoryItem]) -> str:
    evidence = format_composed_memories(selected, sample.question, mode="multi_session_operator_table")
    return PROMPT.format(evidence=evidence, question=sample.question)


def infer_one(
    sample: Sample,
    fallback_row: dict[str, Any] | None,
    budget: int,
    selection: str,
    model: str,
    max_output_tokens: int,
    request_retries: int,
    request_retry_base: float,
) -> dict[str, Any]:
    base = dict(fallback_row or {})
    question_type = str(sample.meta.get("question_type", ""))
    if question_type != "multi-session":
        return {
            **base,
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "multi_session_chain_table_reader",
            "chain_table_reader_used": False,
            "chain_table_reader_info": {"reason": "unsupported_question_type"},
            "question_type": question_type,
        }

    selected = select_memories(sample, fallback_row, budget, selection)
    prompt = build_prompt(sample, selected)
    client = DeepSeekClient(model=model, max_retries=request_retries, retry_base_delay=request_retry_base)
    started = time.perf_counter()
    try:
        resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
        prediction = resp.answer.strip()
        error = ""
    except Exception as exc:  # Keep long sweeps alive under transient API/DNS failures.
        prediction = str(base.get("prediction", "__ERROR__"))
        error = repr(exc)
    latency_ms = (time.perf_counter() - started) * 1000.0
    rendered_tokens = max(1, len(format_composed_memories(selected, sample.question, mode="multi_session_operator_table").split()))
    return {
        **base,
        "qid": sample.qid,
        "question": sample.question,
        "gold": sample.answer,
        "prediction": prediction,
        "method": "multi_session_chain_table_reader",
        "budget": str(budget),
        "budget_mode": "token",
        "selected_memory_ids": [memory.id for memory in selected],
        "num_selected": len(selected),
        "selected_memory_tokens": sum(memory.tokens for memory in selected),
        "raw_selected_memory_tokens": sum(memory.tokens for memory in selected),
        "rendered_memory_tokens": rendered_tokens,
        "estimated_input_tokens": rendered_tokens + max(1, len(sample.question.split())) + 120,
        "latency_ms": round(latency_ms, 3),
        "model": model,
        "question_type": question_type,
        "chain_table_reader_used": True,
        "chain_table_reader_info": {
            "selection": selection,
            "composition_mode": "multi_session_operator_table",
            "prompt_tokens_approx": rendered_tokens,
            "error": error,
        },
    }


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

    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    total = len(samples)
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futures = [
            ex.submit(
                infer_one,
                sample,
                fallback.get(sample.qid),
                args.budget,
                args.selection,
                args.model,
                args.max_output_tokens,
                args.request_retries,
                args.request_retry_base,
            )
            for sample in samples
        ]
        done = 0
        progress("multi_session_chain_table", done, total, started)
        for fut in as_completed(futures):
            rows.append(fut.result())
            done += 1
            progress("multi_session_chain_table", done, total, started)
    print()

    rows.sort(key=lambda row: str(row.get("qid", "")))
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    used = sum(1 for row in rows if row.get("chain_table_reader_used"))
    print(f"[saved] {output_path}")
    print(f"used={used} total={len(rows)} selection={args.selection}")


if __name__ == "__main__":
    main()
