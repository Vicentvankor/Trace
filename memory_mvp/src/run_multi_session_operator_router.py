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

from prompt.template import format_composed_memories
from retrieval.selectors import select_multi_session_chain_evidence_token_budget
from src.dataset_loader import MemoryItem, Sample, load_dataset
from src.run_multi_session_aggregation_operator import run_operator as run_aggregation_operator
from src.run_multi_session_argmax_operator import infer_one as infer_argmax
from src.run_multi_session_list_select_operator import infer_one as infer_list_select
from src.run_multi_session_money_operator import infer_one as infer_money
from src.run_multi_session_duration_operator import infer_one as infer_duration
from src.apply_multi_session_operator_policy import should_use_operator as should_use_aggregation
from src.apply_multi_session_duration_policy import should_use_high_confidence as should_use_duration
from src.apply_multi_session_duration_policy import candidate_prediction as duration_candidate_prediction


ALL_OPERATORS = ("count", "money", "duration", "argmax", "list_select")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route multi-session questions to typed readout operators.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--operators", nargs="+", default=list(ALL_OPERATORS), choices=list(ALL_OPERATORS))
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--max_output_tokens", type=int, default=320)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument(
        "--safety_policy",
        default="conservative",
        choices=["conservative", "experimental"],
        help="conservative only uses operators with low observed regression risk; experimental allows all operator overrides.",
    )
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


def classify_operator(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(which|what)\b", q) and re.search(
        r"\b(most|largest|highest|least|lowest|smallest)\b", q
    ):
        return "argmax"
    if re.search(
        r"\b(how many|what is the total number of|what was the total number of|total number of)\s+"
        r"(?:days?|hours?|weeks?|months?|years?)\b",
        q,
    ):
        return "duration"
    if re.search(r"\b(how long|how many years older|how many years will)\b", q):
        return "duration"
    if re.search(
        r"\b(how much|total amount|total money|difference in price|how much more)\b",
        q,
    ) and re.search(r"\b(money|spent|paid|cost|price|earned|raised|donated|dollars?|\$|pay)\b", q):
        return "money"
    if re.search(r"\b(how many|number of|total number)\b", q):
        return "count"
    if re.search(r"\b(when|what date|date|what time)\b", q):
        return "unsupported"
    if re.search(r"\b(list|what are|which)\b", q):
        return "list_select"
    return "unsupported"


def base_row(sample: Sample, fallback_row: dict[str, Any] | None, operator: str, enabled: bool) -> dict[str, Any]:
    return {
        **dict(fallback_row or {}),
        "qid": sample.qid,
        "question": sample.question,
        "gold": sample.answer,
        "method": "multi_session_operator_router",
        "router_operator": operator,
        "router_operator_enabled": enabled,
        "router_operator_used": False,
        "question_type": sample.meta.get("question_type", ""),
    }


def count_row(sample: Sample, fallback_row: dict[str, Any] | None, budget: int) -> dict[str, Any]:
    pred, info, selected = run_aggregation_operator(sample, fallback_row, budget)
    candidate = {
        **dict(fallback_row or {}),
        "qid": sample.qid,
        "question": sample.question,
        "gold": sample.answer,
        "prediction": pred or "",
        "method": "multi_session_operator_router",
        "budget": str(budget),
        "budget_mode": "token",
        "selected_memory_ids": [m.id for m in selected],
        "num_selected": len(selected),
        "selected_memory_tokens": sum(m.tokens for m in selected),
        "raw_selected_memory_tokens": sum(m.tokens for m in selected),
        "operator_used": pred is not None,
        "operator_info": info,
        "question_type": sample.meta.get("question_type", "multi-session"),
    }
    # A typed missing-evidence/abstention branch is more specific than generic
    # counting. Do not let a count heuristic convert "no supported evidence"
    # into a positive count.
    if fallback_row and fallback_row.get("abstention_slot_policy_used"):
        use_operator = False
    else:
        use_operator = should_use_aggregation(candidate, fallback_row)
    out = dict(candidate if use_operator else (fallback_row or {}))
    out.update(
        {
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "multi_session_operator_router",
            "router_operator": "count",
            "router_operator_enabled": True,
            "router_operator_used": use_operator,
            "router_operator_info": info,
            "question_type": sample.meta.get("question_type", "multi-session"),
        }
    )
    return out


def duration_row(
    sample: Sample,
    fallback_row: dict[str, Any] | None,
    budget: int,
    model: str,
    max_output_tokens: int,
    request_retries: int,
    request_retry_base: float,
    safety_policy: str,
) -> dict[str, Any]:
    candidate = infer_duration(
        sample,
        fallback_row,
        budget,
        model,
        max_output_tokens,
        request_retries,
        request_retry_base,
    )
    if safety_policy == "experimental":
        use_operator = should_use_duration(candidate, fallback_row)
    else:
        info = candidate.get("duration_operator_info") or {}
        confidence = str(info.get("confidence", "")).lower() if isinstance(info, dict) else ""
        use_operator = (
            bool(candidate.get("duration_operator_used"))
            and confidence == "high"
            and not bool(fallback_row and fallback_row.get("abstention_slot_policy_used"))
        )
    out = dict(candidate if use_operator else (fallback_row or {}))
    if use_operator:
        out["prediction"] = duration_candidate_prediction(candidate)
    out.update(
        {
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "multi_session_operator_router",
            "router_operator": "duration",
            "router_operator_enabled": True,
            "router_operator_used": use_operator,
            "router_operator_info": candidate.get("duration_operator_info"),
            "question_type": sample.meta.get("question_type", "multi-session"),
        }
    )
    return out


def routed_one(
    sample: Sample,
    fallback_row: dict[str, Any] | None,
    budget: int,
    enabled_operators: set[str],
    model: str,
    max_output_tokens: int,
    request_retries: int,
    request_retry_base: float,
    safety_policy: str,
) -> dict[str, Any]:
    question_type = str(sample.meta.get("question_type", ""))
    operator = classify_operator(sample.question) if question_type == "multi-session" else "unsupported"
    if operator not in enabled_operators:
        return base_row(sample, fallback_row, operator, False)
    try:
        if operator == "count":
            return count_row(sample, fallback_row, budget)
        if operator == "money":
            row = infer_money(sample, fallback_row, budget, model, max_output_tokens, request_retries, request_retry_base)
            used = bool(row.get("money_operator_used")) and safety_policy == "experimental"
            out = dict(row if used else (fallback_row or {}))
            out.update({"router_operator_info": row.get("money_operator_info"), "router_operator_used": used})
        elif operator == "duration":
            return duration_row(
                sample,
                fallback_row,
                budget,
                model,
                max_output_tokens,
                request_retries,
                request_retry_base,
                safety_policy,
            )
        elif operator == "argmax":
            row = infer_argmax(sample, fallback_row, budget, model, max_output_tokens, request_retries, request_retry_base)
            used = bool(row.get("argmax_operator_used"))
            out = dict(row if used else (fallback_row or {}))
            out.update({"router_operator_info": row.get("argmax_operator_info"), "router_operator_used": used})
        elif operator == "list_select":
            row = infer_list_select(sample, fallback_row, budget, model, max_output_tokens, request_retries, request_retry_base)
            used = bool(row.get("list_select_operator_used"))
            out = dict(row if used else (fallback_row or {}))
            out.update({"router_operator_info": row.get("list_select_operator_info"), "router_operator_used": used})
        else:
            return base_row(sample, fallback_row, operator, False)
    except Exception as exc:
        out = dict(fallback_row or {})
        out["router_operator_error"] = repr(exc)
        out["router_operator_used"] = False
        out["router_operator_info"] = {"operator_error": repr(exc)}

    out.update(
        {
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "multi_session_operator_router",
            "router_operator": operator,
            "router_operator_enabled": True,
            "question_type": sample.meta.get("question_type", "multi-session"),
        }
    )
    return out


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
    enabled_operators = set(args.operators)

    total = len(samples)
    rows: list[dict[str, Any] | None] = [None] * total
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
        futures = {
            ex.submit(
                routed_one,
                sample,
                fallback.get(sample.qid),
                args.budget,
                enabled_operators,
                args.model,
                args.max_output_tokens,
                args.request_retries,
                args.request_retry_base,
                args.safety_policy,
            ): idx
            for idx, sample in enumerate(samples)
        }
        done = 0
        progress("multi_session_router", done, total, started)
        for fut in as_completed(futures):
            idx = futures[fut]
            rows[idx] = fut.result()
            done += 1
            progress("multi_session_router", done, total, started)
    print()

    used = sum(1 for row in rows if row and row.get("router_operator_used"))
    by_operator: dict[str, int] = {}
    for row in rows:
        if row and row.get("router_operator_used"):
            op = str(row.get("router_operator", "unknown"))
            by_operator[op] = by_operator.get(op, 0) + 1

    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            if row is None:
                continue
            if args.only_used and not row.get("router_operator_used"):
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {output_path}")
    print(f"operator_used={used} total={total} by_operator={by_operator}")


if __name__ == "__main__":
    main()
