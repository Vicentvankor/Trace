from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_loader import MemoryItem, Sample, estimate_tokens, load_dataset

try:
    from rank_bm25 import BM25Okapi
except Exception:  # pragma: no cover - optional dependency in some local envs.
    BM25Okapi = None  # type: ignore[assignment]


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "can",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
    "you",
    "your",
}

TEMPORAL_TERMS = {
    "after",
    "ago",
    "before",
    "date",
    "day",
    "days",
    "duration",
    "earlier",
    "first",
    "last",
    "later",
    "latest",
    "month",
    "months",
    "oldest",
    "order",
    "recent",
    "recently",
    "since",
    "then",
    "time",
    "week",
    "weeks",
    "when",
}
UPDATE_TERMS = {"changed", "current", "currently", "latest", "new", "now", "recent", "updated"}
AGG_TERMS = {"all", "count", "different", "every", "how", "list", "many", "number", "sum", "times", "total"}
PREFERENCE_TERMS = {"advice", "avoid", "favorite", "like", "prefer", "recommend", "suggest"}
ASSISTANT_TERMS = {"assistant", "you", "your", "said", "tell", "told", "suggested", "recommended"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate candidate-union access paths by answer-source recall without API calls."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dataset_name", default="")
    parser.add_argument("--trace_artifact", default="")
    parser.add_argument("--top_per_signal", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--caps", nargs="+", type=int, default=[8, 16, 32, 64, 128])
    parser.add_argument(
        "--feature_chars",
        type=int,
        default=1800,
        help="Use only this many leading characters per memory for feature extraction; rate still uses metadata tokens.",
    )
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def tokenize(text: object) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_tokens(text: object) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 and t not in STOPWORDS}


def source_id(memory_id: object) -> str:
    mid = str(memory_id)
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def answer_sources(sample: Sample) -> set[str]:
    return {source_id(x) for x in sample.meta.get("answer_session_ids", [])}


def date_number_terms(text: object) -> set[str]:
    return set(
        re.findall(
            r"\b(?:\d+(?:\.\d+)?|jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|"
            r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
            r"today|yesterday|tomorrow|morning|afternoon|evening|night)\w*\b",
            str(text).lower(),
        )
    )


def entity_terms(text: object) -> set[str]:
    raw = str(text)
    out: set[str] = set()
    for phrase in re.findall(r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*){0,3}\b", raw):
        norm = " ".join(phrase.lower().split())
        if norm and norm not in STOPWORDS:
            out.add(norm)
    for tok in content_tokens(raw):
        if len(tok) >= 5 or tok.isdigit():
            out.add(tok)
    return out


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if abs(hi - lo) < 1e-12:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def memory_feature_text(memory: MemoryItem, feature_chars: int) -> str:
    if feature_chars <= 0:
        return memory.text
    return memory.text[:feature_chars]


def bm25_scores(question: str, memory_texts: list[str]) -> list[float]:
    if BM25Okapi is None or not memory_texts:
        return [0.0 for _ in memory_texts]
    try:
        bm25 = BM25Okapi([tokenize(text) for text in memory_texts])
        return minmax([float(x) for x in bm25.get_scores(tokenize(question))])
    except Exception:
        return [0.0 for _ in memory_texts]


def tfidf_scores(question: str, memory_texts: list[str]) -> list[float]:
    if not memory_texts:
        return []
    try:
        matrix = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        ).fit_transform([question] + memory_texts)
        return minmax([float(x) for x in cosine_similarity(matrix[0:1], matrix[1:]).ravel()])
    except Exception:
        return [0.0 for _ in memory_texts]


def query_profile(question: str) -> dict[str, bool]:
    q = set(tokenize(question))
    return {
        "temporal": bool(q & TEMPORAL_TERMS),
        "update": bool(q & UPDATE_TERMS),
        "aggregation": bool(q & AGG_TERMS),
        "preference": bool(q & PREFERENCE_TERMS),
        "assistant": bool(q & ASSISTANT_TERMS),
    }


def signal_scores(sample: Sample, feature_chars: int) -> dict[str, list[float]]:
    memories = sample.memory_bank
    memory_texts = [memory_feature_text(memory, feature_chars) for memory in memories]
    q_terms = content_tokens(sample.question)
    q_entities = entity_terms(sample.question)
    q_dates = date_number_terms(sample.question)
    profile = query_profile(sample.question)
    max_time = max((m.time for m in memories), default=1)

    lexical = []
    entity = []
    date_numeric = []
    temporal_anchor = []
    recency = []
    assistant_role = []
    for memory, text in zip(memories, memory_texts):
        m_terms = content_tokens(text)
        m_entities = entity_terms(text)
        m_dates = date_number_terms(text)
        text_l = text.lower()
        lexical.append(jaccard(q_terms, m_terms))
        entity.append(jaccard(q_entities | q_terms, m_entities | m_terms))
        date_numeric.append(len(q_dates & m_dates) / max(1, len(q_dates)) if q_dates else float(bool(m_dates)))
        temporal_anchor.append(float(bool(m_dates or (set(tokenize(memory.date)) & TEMPORAL_TERMS))))
        recency.append(memory.time / max(1, max_time))
        assistant_role.append(float("assistant:" in text_l or "assistant (" in text_l))

    bm25 = bm25_scores(sample.question, memory_texts)
    tfidf = tfidf_scores(sample.question, memory_texts)
    recency_w = recency if profile["update"] else [0.35 * x for x in recency]
    temporal_w = temporal_anchor if profile["temporal"] else [0.20 * x for x in temporal_anchor]
    assistant_w = assistant_role if profile["assistant"] else [0.10 * x for x in assistant_role]
    aggregate = []
    for i in range(len(memories)):
        retrieval = max(lexical[i], bm25[i], tfidf[i])
        structured = 0.45 * entity[i] + 0.35 * date_numeric[i] + 0.25 * temporal_w[i] + 0.20 * recency_w[i] + 0.15 * assistant_w[i]
        if profile["aggregation"]:
            structured += 0.15 * entity[i] + 0.10 * date_numeric[i]
        if profile["preference"]:
            structured += 0.20 * entity[i]
        aggregate.append(retrieval + structured)

    return {
        "lexical": minmax(lexical),
        "bm25": bm25,
        "tfidf": tfidf,
        "entity": minmax(entity),
        "date_numeric": minmax(date_numeric),
        "temporal_anchor": minmax(temporal_w),
        "recency": minmax(recency_w),
        "assistant_role": minmax(assistant_w),
        "rd_union_score": minmax(aggregate),
    }


def rank_indices(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def select_single_signal(sample: Sample, scores: dict[str, list[float]], signal: str, cap: int) -> list[MemoryItem]:
    ranked = rank_indices(scores[signal])[:cap]
    return [sample.memory_bank[i] for i in ranked]


def select_union(sample: Sample, scores: dict[str, list[float]], top_per_signal: int, cap: int) -> list[MemoryItem]:
    candidate: set[int] = set()
    signals = [
        "lexical",
        "bm25",
        "tfidf",
        "entity",
        "date_numeric",
        "temporal_anchor",
        "recency",
        "assistant_role",
    ]
    for signal in signals:
        candidate.update(rank_indices(scores[signal])[:top_per_signal])
    ranked = sorted(candidate, key=lambda i: (-scores["rd_union_score"][i], i))[:cap]
    return [sample.memory_bank[i] for i in ranked]


def load_artifact(path: str) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row.get("qid"))] = row
    return rows


def load_samples(path: str, limit: int = 0) -> list[Sample]:
    """Load samples with early stopping for smoke tests.

    The shared loader is fine for ordinary splits, but LongMemEval-M500 is a
    multi-GB JSONL. Early stopping keeps local diagnostics responsive.
    """
    if limit <= 0:
        return load_dataset(path)
    samples: list[Sample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            memory_bank = [
                MemoryItem(
                    id=str(m["id"]),
                    time=int(m["time"]),
                    text=str(m["text"]),
                    tokens=int(m.get("tokens", estimate_tokens(str(m["text"])))),
                    date=str(m.get("date", "")),
                )
                for m in raw["memory_bank"]
            ]
            samples.append(
                Sample(
                    qid=str(raw["qid"]),
                    question=str(raw["question"]),
                    answer=str(raw["answer"]),
                    memory_bank=memory_bank,
                    meta=dict(raw.get("meta", {})),
                )
            )
            if len(samples) >= limit:
                break
    return samples


def artifact_selected_ids(row: dict[str, Any], field: str) -> list[str]:
    raw = row.get(field) or []
    return [source_id(x) for x in raw]


def selected_stats(selected_ids: Iterable[object], gold: set[str]) -> dict[str, float]:
    selected = {source_id(x) for x in selected_ids}
    overlap = selected & gold
    return {
        "hit_any": 1.0 if overlap else 0.0,
        "full_cover": 1.0 if gold and gold <= selected else 0.0,
        "source_recall": len(overlap) / len(gold) if gold else 0.0,
        "covered": float(len(overlap)),
        "gold": float(len(gold)),
        "source_miss": 1.0 if gold and not overlap else 0.0,
    }


def memory_stats(selected: list[MemoryItem]) -> dict[str, float]:
    return {
        "pool_size": float(len(selected)),
        "pool_tokens": float(sum(max(1, int(m.tokens)) for m in selected)),
    }


def summarize(records: list[dict[str, float]]) -> dict[str, float]:
    n = max(1, len(records))
    gold_total = sum(r["gold"] for r in records)
    covered_total = sum(r["covered"] for r in records)
    return {
        "n": float(len(records)),
        "hit_any_rate": sum(r["hit_any"] for r in records) / n,
        "full_cover_rate": sum(r["full_cover"] for r in records) / n,
        "mean_source_recall": sum(r["source_recall"] for r in records) / n,
        "micro_source_recall": covered_total / gold_total if gold_total else 0.0,
        "source_miss_count": sum(r["source_miss"] for r in records),
        "avg_pool_size": mean([r["pool_size"] for r in records]) if records else 0.0,
        "avg_pool_tokens": mean([r["pool_tokens"] for r in records]) if records else 0.0,
    }


def evaluate_dataset(
    samples: list[Sample],
    artifact: dict[str, dict[str, Any]],
    top_per_signal_values: list[int],
    caps: list[int],
    feature_chars: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records_by_method: dict[tuple[str, str, int, int], list[dict[str, float]]] = {}
    per_example: list[dict[str, Any]] = []

    for idx, sample in enumerate(samples, 1):
        gold = answer_sources(sample)
        scores = signal_scores(sample, feature_chars=feature_chars)
        qtype = str(sample.meta.get("question_type", "unknown"))
        source_to_memory: dict[str, MemoryItem] = {}
        for memory in sample.memory_bank:
            source_to_memory.setdefault(source_id(memory.id), memory)

        def add(method: str, family: str, top_per_signal: int, cap: int, selected: list[MemoryItem] | list[str]) -> None:
            if selected and isinstance(selected[0], MemoryItem):  # type: ignore[index]
                memories = selected  # type: ignore[assignment]
                ids = [m.id for m in memories]  # type: ignore[union-attr]
                stats = selected_stats(ids, gold)
                stats.update(memory_stats(memories))  # type: ignore[arg-type]
            else:
                ids = [source_id(x) for x in selected]  # type: ignore[arg-type]
                stats = selected_stats(ids, gold)
                memories = [source_to_memory[mid] for mid in sorted(set(ids)) if mid in source_to_memory]
                token_by_source = {
                    source_id(memory.id): max(1, int(memory.tokens))
                    for memory in memories
                }
                stats.update(
                    {
                        "pool_size": float(len(set(ids))),
                        "pool_tokens": float(sum(token_by_source.values())),
                    }
                )

            key = (method, family, top_per_signal, cap)
            records_by_method.setdefault(key, []).append(stats)
            per_example.append(
                {
                    "qid": sample.qid,
                    "question_type": qtype,
                    "method": method,
                    "family": family,
                    "top_per_signal": top_per_signal,
                    "cap": cap,
                    "hit_any": stats["hit_any"],
                    "full_cover": stats["full_cover"],
                    "source_recall": stats["source_recall"],
                    "pool_size": stats["pool_size"],
                    "pool_tokens": stats["pool_tokens"],
                    "gold_sources": ";".join(sorted(gold)),
                    "selected_sources": ";".join(sorted({source_id(x) for x in ids})),
                }
            )

        if sample.qid in artifact:
            row = artifact[sample.qid]
            add("TRACE_composed", "artifact", 0, 0, artifact_selected_ids(row, "composed_memory_ids"))
            add("TRACE_selected", "artifact", 0, 0, artifact_selected_ids(row, "selected_memory_ids"))

        for cap in caps:
            for signal in ["lexical", "bm25", "tfidf", "entity", "date_numeric", "temporal_anchor", "recency", "assistant_role", "rd_union_score"]:
                add(f"top_{signal}", "single_signal", cap, cap, select_single_signal(sample, scores, signal, cap))

        for top_per_signal in top_per_signal_values:
            for cap in caps:
                add(
                    "candidate_union",
                    "union",
                    top_per_signal,
                    cap,
                    select_union(sample, scores, top_per_signal=top_per_signal, cap=cap),
                )

        if idx % 50 == 0 or idx == len(samples):
            print(f"[progress] {idx}/{len(samples)}", flush=True)

    summary_rows: list[dict[str, Any]] = []
    for (method, family, top_per_signal, cap), records in sorted(records_by_method.items()):
        summary = summarize(records)
        summary_rows.append(
            {
                "method": method,
                "family": family,
                "top_per_signal": top_per_signal,
                "cap": cap,
                **{k: round(v, 4) for k, v in summary.items()},
            }
        )
    summary_rows.sort(
        key=lambda r: (
            str(r["family"]),
            -float(r["mean_source_recall"]),
            float(r["avg_pool_tokens"]),
            str(r["method"]),
        )
    )
    return summary_rows, per_example


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, dataset_name: str, summary_rows: list[dict[str, Any]]) -> None:
    best_by_family: dict[str, dict[str, Any]] = {}
    for row in summary_rows:
        family = str(row["family"])
        current = best_by_family.get(family)
        if current is None or (
            float(row["mean_source_recall"]),
            -float(row["avg_pool_tokens"]),
        ) > (
            float(current["mean_source_recall"]),
            -float(current["avg_pool_tokens"]),
        ):
            best_by_family[family] = row

    lines = [
        f"# Candidate-Union Access-Path Recall: {dataset_name}",
        "",
        "This diagnostic does not call a reader or judge. It measures whether an access path supplies the answer-source sessions to the TRACE evidence compiler.",
        "",
        "| Family | Method | Top/signal | Cap | Hit-any | Full cover | Mean recall | Micro recall | Source misses | Avg pool | Avg tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family in ["artifact", "single_signal", "union"]:
        row = best_by_family.get(family)
        if not row:
            continue
        lines.append(
            f"| {family} | {row['method']} | {row['top_per_signal']} | {row['cap']} | "
            f"{float(row['hit_any_rate']):.4f} | {float(row['full_cover_rate']):.4f} | "
            f"{float(row['mean_source_recall']):.4f} | {float(row['micro_source_recall']):.4f} | "
            f"{float(row['source_miss_count']):.0f} | {float(row['avg_pool_size']):.1f} | {float(row['avg_pool_tokens']):.1f} |"
        )
    lines.extend(
        [
            "",
            "Top union rows:",
            "",
            "| Method | Top/signal | Cap | Hit-any | Full cover | Mean recall | Avg pool | Avg tokens |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    union_rows = [r for r in summary_rows if r["family"] == "union"][:12]
    for row in union_rows:
        lines.append(
            f"| {row['method']} | {row['top_per_signal']} | {row['cap']} | "
            f"{float(row['hit_any_rate']):.4f} | {float(row['full_cover_rate']):.4f} | "
            f"{float(row['mean_source_recall']):.4f} | {float(row['avg_pool_size']):.1f} | "
            f"{float(row['avg_pool_tokens']):.1f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    samples = load_samples(args.data, limit=args.limit)
    artifact = load_artifact(args.trace_artifact)
    dataset_name = args.dataset_name or Path(args.data).stem
    out_dir = Path(args.output_dir)
    print(
        f"[start] dataset={dataset_name} samples={len(samples)} artifact_rows={len(artifact)} "
        f"top_per_signal={args.top_per_signal} caps={args.caps}",
        flush=True,
    )
    summary_rows, per_example = evaluate_dataset(
        samples,
        artifact,
        args.top_per_signal,
        args.caps,
        feature_chars=args.feature_chars,
    )
    write_csv(out_dir / f"{dataset_name}_access_path_summary.csv", summary_rows)
    write_csv(out_dir / f"{dataset_name}_access_path_examples.csv", per_example)
    write_markdown(out_dir / f"{dataset_name}_access_path_summary.md", dataset_name, summary_rows)
    best_union = next((r for r in summary_rows if r["family"] == "union"), None)
    if best_union:
        print(
            "[done] "
            f"{dataset_name} best_union recall={best_union['mean_source_recall']} "
            f"hit={best_union['hit_any_rate']} tokens={best_union['avg_pool_tokens']}",
            flush=True,
        )
    else:
        print(f"[done] {dataset_name}", flush=True)


if __name__ == "__main__":
    main()
