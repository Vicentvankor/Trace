from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.deepseek_client import DeepSeekClient
from eval.metrics import classify_error, exact_match, simple_f1
from prompt.template import build_prompt, format_composed_memories
from src.dataset_loader import MemoryItem, Sample, load_dataset


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "i", "in",
    "is", "it", "me", "my", "of", "on", "or", "the", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "with", "you",
}

TEMPORAL_TERMS = {
    "when", "before", "after", "first", "last", "earlier", "later", "order",
    "ago", "days", "weeks", "months", "recently", "then", "latest",
}

UPDATE_TERMS = {"current", "latest", "now", "new", "updated", "changed", "recent"}
COUNT_TERMS = {"how", "many", "total", "count", "different", "times", "number"}


PRISM_COMPRESSION_PROMPT = """You are adapting a graph-structured long-term memory retriever to a downstream reader.

Question:
{question}

Retrieved memory bundle:
{memories}

Compile the retrieved bundle into reader-usable evidence. Use only the memories.

Return exactly these sections:
[SUPPORT]
- Direct answer-supporting facts with source ids, dates, numbers, and values.

[SUPPRESS]
- Stale, conflicting, redundant, or topical-but-not-answer memories. If none, write "none".

[MISSING]
- Required evidence that is missing. If enough evidence is present, write "none".

[ORDER_OR_AGGREGATION]
- Temporal order, latest-value choice, comparison, or count rows when relevant. Otherwise write "none".

Keep the evidence compact and do not include a final answer."""


COMPACT_ANSWER_PROMPT = """Answer the question using only the compiled evidence.
Only answer "INSUFFICIENT" if the evidence says required information is missing.

[Compiled Evidence]
{evidence}

[Question]
{question}

Answer with a short final answer only."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LongMemEval adapters for external memory-system baselines.")
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["mem0_style", "mem0g_style", "magma_style", "prism_adapted"],
        choices=["mem0_style", "mem0g_style", "magma_style", "prism_adapted"],
    )
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--max_output_tokens", type=int, default=96)
    parser.add_argument("--compression_max_tokens", type=int, default=700)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 and t not in STOPWORDS}


def numbers_dates(text: str) -> set[str]:
    return set(re.findall(r"\b(?:\d+(?:\.\d+)?|jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\w*\b", str(text).lower()))


def estimate_text_tokens(text: str) -> int:
    return max(1, len(str(text).split()))


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if abs(hi - lo) < 1e-9:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def tfidf_scores(question: str, memories: list[MemoryItem]) -> list[float]:
    docs = [question] + [m.text for m in memories]
    try:
        matrix = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        ).fit_transform(docs)
        sims = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
        return [float(x) for x in sims]
    except Exception:
        return [0.0 for _ in memories]


def bm25_scores(question: str, memories: list[MemoryItem]) -> list[float]:
    tokenized = [tokenize(m.text) for m in memories]
    if not tokenized:
        return []
    try:
        scores = BM25Okapi(tokenized).get_scores(tokenize(question))
        return [float(x) for x in scores]
    except Exception:
        return [0.0 for _ in memories]


def feature_rows(sample: Sample) -> list[dict[str, Any]]:
    memories = sample.memory_bank
    q_terms = content_tokens(sample.question)
    q_num_date = numbers_dates(sample.question)
    bm25 = minmax(bm25_scores(sample.question, memories))
    dense = minmax(tfidf_scores(sample.question, memories))
    max_time = max((m.time for m in memories), default=1)
    rows: list[dict[str, Any]] = []
    for i, memory in enumerate(memories):
        m_terms = content_tokens(memory.text)
        m_num_date = numbers_dates(memory.text)
        overlap = len(q_terms & m_terms)
        entity_overlap = overlap / max(1, len(q_terms))
        numeric_overlap = len(q_num_date & m_num_date)
        recency = memory.time / max(1, max_time)
        temporal_anchor = 1.0 if numbers_dates(memory.text) else 0.0
        old_marker = 1.0 if is_old_marker(memory.text) else 0.0
        rows.append(
            {
                "memory": memory,
                "bm25": bm25[i] if i < len(bm25) else 0.0,
                "dense": dense[i] if i < len(dense) else 0.0,
                "entity_overlap": entity_overlap,
                "overlap_count": overlap,
                "numeric_overlap": numeric_overlap,
                "recency": recency,
                "temporal_anchor": temporal_anchor,
                "old_marker": old_marker,
                "tokens": max(1, int(memory.tokens)),
            }
        )
    return rows


def is_old_marker(text: str) -> bool:
    normalized = " ".join(str(text).lower().split())
    markers = (
        "earlier record for this preference or fact:",
        "older note about this question:",
        "previous memory related to this:",
        "before my latest update",
        "outdated profile note",
        "old saved value",
    )
    return any(marker in normalized for marker in markers)


def query_profile(question: str) -> dict[str, bool]:
    q = set(tokenize(question))
    return {
        "temporal": bool(q & TEMPORAL_TERMS),
        "update": bool(q & UPDATE_TERMS),
        "count": bool(q & COUNT_TERMS),
    }


def score_rows(method: str, sample: Sample) -> list[tuple[float, MemoryItem]]:
    rows = feature_rows(sample)
    profile = query_profile(sample.question)
    seed_order: list[MemoryItem] = []
    if method in {"mem0g_style", "magma_style", "prism_adapted"}:
        seed_order = [r["memory"] for r in sorted(rows, key=lambda r: r["bm25"] + r["dense"], reverse=True)[:6]]
    seed_terms = set().union(*(content_tokens(m.text) for m in seed_order)) if seed_order else set()

    scored: list[tuple[float, MemoryItem]] = []
    for r in rows:
        m_terms = content_tokens(r["memory"].text)
        neighbor_boost = len(seed_terms & m_terms) / max(1, len(content_tokens(sample.question) | seed_terms))
        if method == "mem0_style":
            score = 0.48 * r["bm25"] + 0.42 * r["dense"] + 0.06 * r["entity_overlap"] + 0.04 * r["recency"]
        elif method == "mem0g_style":
            score = (
                0.40 * r["bm25"]
                + 0.32 * r["dense"]
                + 0.16 * r["entity_overlap"]
                + 0.08 * neighbor_boost
                + 0.04 * r["recency"]
            )
        elif method == "magma_style":
            temporal_weight = 0.16 if profile["temporal"] else 0.04
            recency_weight = 0.16 if profile["update"] else 0.06
            count_weight = 0.10 if profile["count"] else 0.02
            score = (
                0.32 * r["bm25"]
                + 0.28 * r["dense"]
                + 0.14 * r["entity_overlap"]
                + temporal_weight * r["temporal_anchor"]
                + recency_weight * r["recency"]
                + count_weight * min(1.0, r["numeric_overlap"])
                - 0.08 * r["old_marker"]
            )
        else:
            path_bonus = 0.12 * neighbor_boost + 0.10 * r["entity_overlap"]
            intent_bonus = 0.0
            if profile["temporal"]:
                intent_bonus += 0.12 * r["temporal_anchor"]
            if profile["update"]:
                intent_bonus += 0.12 * r["recency"] - 0.06 * r["old_marker"]
            if profile["count"]:
                intent_bonus += 0.08 * min(1.0, r["numeric_overlap"])
            score = 0.34 * r["bm25"] + 0.30 * r["dense"] + path_bonus + intent_bonus
        scored.append((float(score), r["memory"]))
    return sorted(scored, key=lambda x: (-x[0], x[1].time, x[1].id))


def select_under_budget(method: str, sample: Sample, budget: int) -> list[MemoryItem]:
    selected: list[MemoryItem] = []
    used = 0
    seen: set[str] = set()
    for score, memory in score_rows(method, sample):
        if score <= 0 and selected:
            continue
        cost = max(1, int(memory.tokens))
        if selected and used + cost > budget:
            continue
        if memory.id in seen:
            continue
        selected.append(memory)
        seen.add(memory.id)
        used += cost
        if used >= budget:
            break
    if not selected and sample.memory_bank:
        selected = [max(sample.memory_bank, key=lambda m: m.time)]
    return sorted(selected, key=lambda m: (m.time, m.id))


def prompt_answer(client: DeepSeekClient | None, sample: Sample, selected: list[MemoryItem], max_output_tokens: int, mock: bool) -> tuple[str, float, str]:
    rendered = format_composed_memories(selected, sample.question, mode="chronological")
    prompt = build_prompt(selected, sample.question, mode="strict_answer", composition_mode="chronological")
    if mock:
        return sample.answer if abs(hash(sample.qid)) % 10 < 3 else "INSUFFICIENT", 1.0, rendered
    if client is None:
        raise RuntimeError("DeepSeek client is required unless --mock is used.")
    t0 = time.perf_counter()
    resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
    return resp.answer, (time.perf_counter() - t0) * 1000.0, rendered


def compile_then_answer(
    client: DeepSeekClient | None,
    sample: Sample,
    selected: list[MemoryItem],
    compression_max_tokens: int,
    max_output_tokens: int,
    mock: bool,
) -> tuple[str, float, str]:
    raw = format_composed_memories(selected, sample.question, mode="chronological")
    if mock:
        return sample.answer if abs(hash(sample.qid)) % 10 < 4 else "INSUFFICIENT", 1.0, raw[:1000]
    if client is None:
        raise RuntimeError("DeepSeek client is required unless --mock is used.")
    t0 = time.perf_counter()
    evidence_prompt = PRISM_COMPRESSION_PROMPT.format(question=sample.question, memories=raw)
    evidence = client.chat(evidence_prompt, temperature=0.0, max_tokens=compression_max_tokens).answer.strip()
    answer_prompt = COMPACT_ANSWER_PROMPT.format(evidence=evidence, question=sample.question)
    answer = client.chat(answer_prompt, temperature=0.0, max_tokens=max_output_tokens).answer.strip()
    return answer, (time.perf_counter() - t0) * 1000.0, evidence


def infer_one(
    sample: Sample,
    method: str,
    budget: int,
    client: DeepSeekClient | None,
    max_output_tokens: int,
    compression_max_tokens: int,
    model: str,
    mock: bool,
) -> dict[str, Any]:
    selected = select_under_budget(method, sample, budget)
    if method == "prism_adapted":
        pred, latency_ms, rendered = compile_then_answer(
            client, sample, selected, compression_max_tokens, max_output_tokens, mock
        )
        effective_composition = "graph_bundle_compiled_evidence"
    else:
        pred, latency_ms, rendered = prompt_answer(client, sample, selected, max_output_tokens, mock)
        effective_composition = "chronological_raw_bundle"

    em = exact_match(pred, sample.answer)
    return {
        "qid": sample.qid,
        "method": method,
        "budget": str(budget),
        "budget_mode": "token",
        "question": sample.question,
        "gold": sample.answer,
        "prediction": pred,
        "selected_memory_ids": [m.id for m in selected],
        "composed_memory_ids": [m.id for m in selected],
        "num_selected": len(selected),
        "num_composed": len(selected),
        "selected_memory_tokens": sum(max(1, int(m.tokens)) for m in selected),
        "raw_selected_memory_tokens": sum(max(1, int(m.tokens)) for m in selected),
        "rendered_memory_tokens": estimate_text_tokens(rendered),
        "estimated_input_tokens": estimate_text_tokens(rendered) + estimate_text_tokens(sample.question) + 48,
        "latency_ms": round(latency_ms, 3),
        "exact_match": em,
        "f1": round(simple_f1(pred, sample.answer), 4),
        "error_type": classify_error(sample.answer, pred),
        "model": model,
        "composition_mode": method,
        "effective_composition_mode": effective_composition,
        "prompt_mode": "strict_answer" if method != "prism_adapted" else "compiled_evidence_answer",
        "question_type": sample.meta.get("question_type", ""),
        "external_adapter_note": (
            "LongMemEval adapter/reimplementation; not an official author-provided run."
        ),
    }


def load_existing(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("request_error") or row.get("prediction") == "__ERROR__":
                    continue
                rows[str(row.get("qid"))] = row
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    by_type: dict[str, list[float]] = {}
    scores = []
    for row in rows:
        score = 1.0 if float(row.get("exact_match", 0.0)) >= 0.5 else 0.0
        scores.append(score)
        qtype = str(row.get("question_type", "unknown"))
        by_type.setdefault(qtype, []).append(score)
    out: dict[str, Any] = {
        "n": len(rows),
        "accuracy_em": sum(scores) / len(scores),
        "avg_rendered_memory_tokens": sum(float(r.get("rendered_memory_tokens", 0)) for r in rows) / len(rows),
        "avg_raw_selected_memory_tokens": sum(float(r.get("raw_selected_memory_tokens", 0)) for r in rows) / len(rows),
        "request_errors": sum(1 for r in rows if r.get("request_error") or r.get("prediction") == "__ERROR__"),
    }
    for qtype, values in sorted(by_type.items()):
        out[f"acc_{qtype}"] = sum(values) / len(values)
    return out


def run_method(args: argparse.Namespace, method: str, samples: list[Sample], client: DeepSeekClient | None) -> dict[str, Any]:
    output_path = Path(args.output_dir) / f"predictions_{method}_k{args.budget}.jsonl"
    existing = load_existing(output_path)
    rows_by_qid = dict(existing)
    pending = [s for s in samples if s.qid not in rows_by_qid]

    if pending:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {
                executor.submit(
                    infer_one,
                    sample,
                    method,
                    args.budget,
                    client,
                    args.max_output_tokens,
                    args.compression_max_tokens,
                    args.model,
                    args.mock,
                ): sample.qid
                for sample in pending
            }
            done = 0
            total = len(futures)
            for future in as_completed(futures):
                qid = futures[future]
                try:
                    rows_by_qid[qid] = future.result()
                except Exception as e:
                    sample = next(s for s in samples if s.qid == qid)
                    rows_by_qid[qid] = {
                        "qid": sample.qid,
                        "method": method,
                        "budget": args.budget,
                        "question": sample.question,
                        "gold": sample.answer,
                        "prediction": "__ERROR__",
                        "selected_memory_ids": [],
                        "num_selected": 0,
                        "rendered_context": "",
                        "rendered_memory_tokens": 0,
                        "raw_selected_memory_tokens": 0,
                        "latency_ms": 0.0,
                        "exact_match": 0.0,
                        "f1": 0.0,
                        "error_type": "request_error",
                        "request_error": str(e),
                        "model": args.model,
                        "question_type": sample.meta.get("question_type", ""),
                        "external_adapter_note": (
                            "LongMemEval adapter/reimplementation; not an official author-provided run."
                        ),
                    }
                done += 1
                if done % 10 == 0 or done == total:
                    print(f"{method}: {done}/{total}", flush=True)
                if done % 25 == 0:
                    ordered = [rows_by_qid[s.qid] for s in samples if s.qid in rows_by_qid]
                    write_jsonl(output_path, ordered)

    ordered_rows = [rows_by_qid[s.qid] for s in samples if s.qid in rows_by_qid]
    write_jsonl(output_path, ordered_rows)
    summary = {"method": method, "budget": args.budget, **summarize(ordered_rows)}
    print(f"[done] {method} n={summary.get('n')} em={summary.get('accuracy_em', 0):.4f}", flush=True)
    return summary


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = None if args.mock else DeepSeekClient(
        model=args.model,
        max_retries=args.request_retries,
        retry_base_delay=args.request_retry_base,
    )

    summaries = []
    for method in args.methods:
        summaries.append(run_method(args, method, samples, client))

    summary_path = output_dir / "summary.csv"
    fieldnames = sorted({key for row in summaries for key in row.keys()})
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
