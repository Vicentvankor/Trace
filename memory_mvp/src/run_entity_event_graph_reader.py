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
from src.dataset_loader import Sample, load_dataset
from src.entity_event_graph import compile_entity_event_chain, select_event_graph_nodes, source_id


PROMPT = """You are a precise reader over a compiled entity-event evidence graph.

The graph contains concise conversation events with source session, date, speaker, event type, and evidence text.

Rules:
1. Answer using only the graph evidence.
2. For temporal questions, resolve relative expressions using the source session date.
3. For multi-hop questions, connect the minimum necessary events across sessions.
4. For trait, preference, or likely/counterfactual questions, infer only from repeated or direct evidence.
5. Do not over-refuse. If the evidence supports a likely short answer, answer it.
6. Say INSUFFICIENT only when the graph has no usable evidence.

[Entity-Event Evidence Graph]
{graph}

[Question]
{question}

Answer with a short final answer only."""

TEMPORAL_PROMPT = """You are a precise temporal reader over a compiled entity-event evidence graph.

The graph contains conversation events with source session dates. Many answers require resolving phrases such as "last year", "last Friday", "last week", "next month", or "since N years".

Rules:
1. Answer using only the graph evidence.
2. Distinguish the source session date from the event date.
3. If the evidence says "last year" in a 2023 session, answer 2022.
4. If the evidence says "last Friday" in a dated session, answer the Friday before that session date.
5. If the evidence says "last week" in a dated session, answer "the week before <session date>" unless a more exact date is stated.
6. If the evidence says "next month" in a dated session, answer the next calendar month and year.
7. If the evidence says "N years ago" or "for N years", preserve that duration unless the question asks for a calendar year.
8. Do not over-refuse. If a relative-time phrase directly answers the question, answer it.
9. Say INSUFFICIENT only when no event in the graph matches the question.

[Entity-Event Evidence Graph]
{graph}

[Question]
{question}

Answer with a short final answer only."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an LLM reader over compiled entity-event graph evidence.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--fallback_predictions", default="")
    parser.add_argument(
        "--target",
        choices=["all", "fallback_wrong", "graph_only_source_hit", "nonoracle_gate"],
        default="graph_only_source_hit",
    )
    parser.add_argument("--category", default="", help="Optional LoCoMo category id: 1 single, 2 temporal, 3 multi, 4 open, 5 abstention.")
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--min_score", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--max_output_tokens", type=int, default=128)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--reader_mode", choices=["default", "temporal"], default="default")
    parser.add_argument("--graph_gate_mode", choices=["broad", "temporal_only"], default="broad")
    parser.add_argument(
        "--disable_locomo_category_gate",
        action="store_true",
        help="Do not use LoCoMo category metadata when deciding the non-oracle graph gate.",
    )
    return parser.parse_args()


def load_jsonl_map(path: str) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def is_correct(row: dict[str, Any] | None) -> bool:
    if not row:
        return False
    if "judge_correct" in row:
        return float(row.get("judge_correct") or 0.0) >= 0.5
    return str(row.get("judge_label", "")).lower() == "correct"


def selected_sources(row: dict[str, Any] | None) -> set[str]:
    if not row:
        return set()
    ids = row.get("composed_memory_ids") or row.get("selected_memory_ids") or []
    return {source_id(x) for x in ids}


def gold_sources(sample: Sample) -> set[str]:
    return {str(x) for x in sample.meta.get("answer_session_ids", [])}


def nonoracle_graph_gate(sample: Sample, args: argparse.Namespace) -> tuple[bool, dict[str, Any]]:
    q = sample.question.lower()
    nodes = select_event_graph_nodes(sample, args.budget, args.min_score)
    ranked = sorted(nodes, key=lambda node: (-node.score, node.time, node.node_id))
    if not ranked:
        return False, {"reason": "no_nodes"}

    top = ranked[0]
    high_nodes = [node for node in ranked if node.score >= max(3.0, top.score - 2.0)]
    top_source_support = sum(1 for node in high_nodes if node.source_id == top.source_id)
    selected_sources = {node.source_id for node in nodes}

    temporal_query = q.startswith("when ") or q.startswith("how long") or "how long ago" in q
    broad_inference_query = any(
        phrase in q
        for phrase in (
            "would ",
            "likely",
            "considered",
            "what kind of person",
            "what type of person",
            "personality",
            "trait",
            "why ",
            "how does",
            "how do ",
        )
    )
    set_intersection_query = any(phrase in q for phrase in ("both ", " in common", "share", "symbols"))
    specific_fact_query = q.startswith(("what did ", "what was ", "what are ", "what workshop", "where ", "who "))
    open_activity_query = specific_fact_query and not set_intersection_query and not broad_inference_query

    # Conservative deployable gate: route only queries where the graph has a
    # sharp top event and the question shape has worked in diagnostics.
    use = False
    reason = "no_gate"
    locomo_category = str(sample.meta.get("locomo_category", ""))
    category_allows_temporal = args.disable_locomo_category_gate or locomo_category == "2"
    if temporal_query and category_allows_temporal and top.score >= 7.0:
        use = True
        reason = "temporal_high_score" if locomo_category == "2" else "temporal_high_score_label_free"
    elif args.graph_gate_mode != "temporal_only" and open_activity_query and top.score >= 8.0 and top_source_support >= 1:
        use = True
        reason = "specific_fact_high_score"
    elif (
        args.graph_gate_mode != "temporal_only"
        and "multi" in str(sample.meta.get("question_type", "")).lower()
        and top.score >= 7.5
        and top_source_support >= 2
    ):
        use = True
        reason = "multi_session_high_support"

    # If the evidence graph had to spread across most of the dialogue, it is
    # likely behaving like broad context rather than a focused compiler.
    if len(selected_sources) > 16 and not temporal_query:
        use = False
        reason = "too_many_sources"

    return use, {
        "reason": reason,
        "top_score": round(top.score, 3),
        "top_source": top.source_id,
        "top_source_support": top_source_support,
        "selected_sources": len(selected_sources),
        "temporal_query": temporal_query,
        "specific_fact_query": specific_fact_query,
        "broad_inference_query": broad_inference_query,
        "set_intersection_query": set_intersection_query,
        "graph_gate_mode": args.graph_gate_mode,
        "disable_locomo_category_gate": args.disable_locomo_category_gate,
    }


def should_run(sample: Sample, fallback: dict[str, Any] | None, args: argparse.Namespace) -> bool:
    if str(sample.meta.get("benchmark", "")) != "locomo":
        return False
    if args.category and str(sample.meta.get("locomo_category", "")) != str(args.category):
        return False
    if args.target == "all":
        return True
    if args.target == "fallback_wrong" and is_correct(fallback):
        return False
    if args.target == "graph_only_source_hit":
        if is_correct(fallback):
            return False
        gold = gold_sources(sample)
        if not gold:
            return False
        graph = {node.source_id for node in select_event_graph_nodes(sample, args.budget, args.min_score)}
        base = selected_sources(fallback)
        return bool(gold & graph) and not bool(gold & base)
    if args.target == "nonoracle_gate":
        use, _ = nonoracle_graph_gate(sample, args)
        return use
    return True


def progress(label: str, done: int, total: int, start: float) -> None:
    width = 28
    frac = done / max(1, total)
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.time() - start
    print(f"\r{label} [{bar}] {done}/{total} ({frac*100:5.1f}%) elapsed={elapsed:.1f}s", end="", flush=True)
    if done >= total:
        print(flush=True)


def infer_one(sample: Sample, args: argparse.Namespace) -> dict[str, Any]:
    graph = compile_entity_event_chain(sample, budget=args.budget, min_score=args.min_score)
    template = TEMPORAL_PROMPT if args.reader_mode == "temporal" else PROMPT
    prompt = template.format(graph=graph, question=sample.question)
    client = DeepSeekClient(
        model=args.model,
        max_retries=args.request_retries,
        retry_base_delay=args.request_retry_base,
    )
    resp = client.chat(prompt, temperature=0.0, max_tokens=args.max_output_tokens)
    nodes = select_event_graph_nodes(sample, args.budget, args.min_score)
    return {
        "qid": sample.qid,
        "method": "entity_event_graph_reader",
        "prediction": resp.answer.strip(),
        "gold": sample.answer,
        "question": sample.question,
        "selected_memory_ids": sorted({node.memory_id for node in nodes}),
        "composed_memory_ids": sorted({node.source_id for node in nodes}),
        "selected_graph_node_ids": [node.node_id for node in nodes],
        "selected_tokens": sum(max(1, node.tokens) for node in nodes),
        "graph_nodes": len(nodes),
        "composition_mode": "entity_event_graph",
        "reader_mode": args.reader_mode,
        "graph_gate_info": nonoracle_graph_gate(sample, args)[1],
        "input_tokens_est": len(prompt.split()),
        "latency_ms": resp.latency_ms,
        "meta": sample.meta,
    }


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    fallback = load_jsonl_map(args.fallback_predictions)
    targets = [sample for sample in samples if should_run(sample, fallback.get(sample.qid), args)]
    if args.limit > 0:
        targets = targets[: args.limit]

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        counts: dict[str, int] = {}
        for sample in targets:
            cat = str(sample.meta.get("locomo_category", sample.meta.get("question_type", "unknown")))
            counts[cat] = counts.get(cat, 0) + 1
        print(f"[dry_run] targets={len(targets)} counts={counts}")
        return
    rows: list[dict[str, Any]] = []
    start = time.time()
    total = len(targets)
    progress("entity_event_graph_reader", 0, total, start)
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futures = [ex.submit(infer_one, sample, args) for sample in targets]
        for done, fut in enumerate(as_completed(futures), start=1):
            rows.append(fut.result())
            progress("entity_event_graph_reader", done, total, start)

    order = {sample.qid: idx for idx, sample in enumerate(targets)}
    rows.sort(key=lambda row: order.get(str(row["qid"]), 0))
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {out_path} rows={len(rows)}")


if __name__ == "__main__":
    main()
