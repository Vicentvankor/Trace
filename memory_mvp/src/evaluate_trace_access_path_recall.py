#!/usr/bin/env python3
"""Evaluate label-free access-path candidate union recall for TRACE.

This is a no-LLM systems diagnostic.  It measures whether a candidate access
path can expose answer-source records before TRACE materializes the reader-facing
evidence code.  It does not use answers or answer-source ids for selection; those
ids are used only for recall measurement.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_loader import MemoryItem, Sample, load_dataset


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "i", "in",
    "is", "it", "me", "my", "of", "on", "or", "the", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "with", "you", "your",
}

TEMPORAL_TERMS = {
    "when", "before", "after", "first", "last", "earlier", "later", "order",
    "ago", "days", "weeks", "months", "recently", "then", "latest", "oldest",
}
COUNT_TERMS = {"how", "many", "total", "count", "different", "times", "number", "sum"}
PREF_TERMS = {"suggest", "recommend", "prefer", "like", "dislike", "avoid", "favorite", "advice"}
UPDATE_TERMS = {"current", "latest", "now", "new", "updated", "changed", "recent", "currently"}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 and t not in STOPWORDS}


def norm_id(x: object) -> str:
    text = str(x)
    if "__chunk_" in text:
        return text.split("__chunk_", 1)[0]
    return text


def date_number_hits(text: str) -> set[str]:
    return set(re.findall(
        r"\b(?:\d+(?:\.\d+)?|jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|"
        r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|yesterday|tomorrow|"
        r"week|month|year|am|pm)\w*\b",
        str(text).lower(),
    ))


def entity_terms(text: str) -> set[str]:
    terms: set[str] = set()
    raw = str(text)
    for phrase in re.findall(r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*){0,3}\b", raw):
        norm = " ".join(phrase.lower().split())
        if norm and norm not in STOPWORDS:
            terms.add(norm)
    for tok in content_tokens(raw):
        if len(tok) >= 5 or tok.isdigit():
            terms.add(tok)
    return terms


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if abs(hi - lo) < 1e-12:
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
        return [float(x) for x in cosine_similarity(matrix[0:1], matrix[1:]).ravel()]
    except Exception:
        return [0.0 for _ in memories]


def bm25_like_scores(question: str, memories: list[MemoryItem]) -> list[float]:
    # A dependency-light BM25-style score.  It is sufficient for access-path
    # recall diagnostics and avoids requiring rank_bm25 in every environment.
    q = [t for t in tokenize(question) if t not in STOPWORDS]
    if not q:
        return [0.0 for _ in memories]
    docs = [tokenize(m.text) for m in memories]
    n_docs = max(1, len(docs))
    df: dict[str, int] = defaultdict(int)
    for doc in docs:
        for tok in set(doc):
            df[tok] += 1
    avgdl = sum(len(d) for d in docs) / n_docs
    k1, b = 1.2, 0.75
    scores: list[float] = []
    for doc in docs:
        tf: dict[str, int] = defaultdict(int)
        for tok in doc:
            tf[tok] += 1
        dl = max(1, len(doc))
        score = 0.0
        for tok in q:
            freq = tf.get(tok, 0)
            if not freq:
                continue
            idf = math.log(1.0 + (n_docs - df.get(tok, 0) + 0.5) / (df.get(tok, 0) + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / max(1e-9, avgdl))
            score += idf * (freq * (k1 + 1.0)) / denom
        scores.append(score)
    return scores


def query_profile(question: str) -> dict[str, bool]:
    toks = set(tokenize(question))
    return {
        "temporal": bool(toks & TEMPORAL_TERMS),
        "count": bool(toks & COUNT_TERMS),
        "preference": bool(toks & PREF_TERMS),
        "update": bool(toks & UPDATE_TERMS),
    }


def score_maps(sample: Sample) -> dict[str, list[float]]:
    memories = sample.memory_bank
    q_terms = content_tokens(sample.question)
    q_entities = entity_terms(sample.question)
    q_dates = date_number_hits(sample.question)
    max_time = max((m.time for m in memories), default=1)
    profile = query_profile(sample.question)

    lexical: list[float] = []
    entity: list[float] = []
    date_num: list[float] = []
    recency: list[float] = []
    temporal_anchor: list[float] = []
    preference_anchor: list[float] = []
    update_anchor: list[float] = []

    for m in memories:
        mtoks = content_tokens(m.text)
        ents = entity_terms(m.text)
        dates = date_number_hits(m.text)
        lexical.append(len(q_terms & mtoks) / max(1, len(q_terms | mtoks)))
        entity.append(len((q_entities | q_terms) & (ents | mtoks)) / max(1, len(q_entities | q_terms)))
        date_num.append(float(len(q_dates & dates)) + (0.25 if dates and profile["temporal"] else 0.0))
        recency.append(float(m.time) / max(1.0, float(max_time)))
        temporal_anchor.append(1.0 if profile["temporal"] and dates else 0.0)
        preference_anchor.append(1.0 if profile["preference"] and (set(tokenize(m.text)) & PREF_TERMS) else 0.0)
        update_anchor.append(1.0 if profile["update"] and (set(tokenize(m.text)) & UPDATE_TERMS) else 0.0)

    return {
        "lexical": minmax(lexical),
        "bm25": minmax(bm25_like_scores(sample.question, memories)),
        "tfidf": minmax(tfidf_scores(sample.question, memories)),
        "entity": minmax(entity),
        "date_numeric": minmax(date_num),
        "recency": minmax(recency),
        "temporal_anchor": temporal_anchor,
        "preference_anchor": preference_anchor,
        "update_anchor": update_anchor,
    }


def ranked_indices(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (scores[i], i), reverse=True)


def access_union(sample: Sample, top_per_signal: int, pool_size: int) -> list[MemoryItem]:
    memories = sample.memory_bank
    scores = score_maps(sample)
    union: set[int] = set()
    for signal, values in scores.items():
        if signal in {"temporal_anchor", "preference_anchor", "update_anchor"} and max(values or [0.0]) <= 0.0:
            continue
        union.update(ranked_indices(values)[:top_per_signal])
    if not union:
        union.update(range(min(pool_size, len(memories))))

    combined: list[tuple[float, int, int]] = []
    for i in union:
        total = (
            0.35 * scores["bm25"][i]
            + 0.25 * scores["tfidf"][i]
            + 0.20 * scores["entity"][i]
            + 0.10 * scores["date_numeric"][i]
            + 0.05 * scores["recency"][i]
            + 0.05 * max(scores["temporal_anchor"][i], scores["preference_anchor"][i], scores["update_anchor"][i])
        )
        combined.append((total, memories[i].time, i))
    combined.sort(key=lambda x: (x[0], x[1]), reverse=True)
    selected = [memories[i] for _, _, i in combined[:pool_size]]
    return selected


def single_signal(sample: Sample, signal: str, pool_size: int) -> list[MemoryItem]:
    scores = score_maps(sample)
    return [sample.memory_bank[i] for i in ranked_indices(scores[signal])[:pool_size]]


def load_answer_sources(data: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for row in load_jsonl(data):
        meta = row.get("meta", {}) or {}
        out[str(row.get("qid", ""))] = {norm_id(x) for x in meta.get("answer_session_ids", [])}
    return out


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_trace_selected(path: Path | None) -> dict[str, list[str]]:
    if not path:
        return {}
    out: dict[str, list[str]] = {}
    for row in load_jsonl(path):
        ids = [norm_id(x) for x in row.get("selected_memory_ids", [])]
        ids += [norm_id(x) for x in row.get("composed_memory_ids", [])]
        out[str(row.get("qid", ""))] = list(dict.fromkeys(ids))
    return out


def recall_for_ids(selected_ids: list[str], gold_ids: set[str]) -> dict[str, float]:
    if not gold_ids:
        return {"hit_any": 0.0, "full_cover": 0.0, "recall": 0.0, "covered": 0.0, "gold": 0.0}
    selected = {norm_id(x) for x in selected_ids}
    overlap = selected & gold_ids
    return {
        "hit_any": 1.0 if overlap else 0.0,
        "full_cover": 1.0 if gold_ids <= selected else 0.0,
        "recall": len(overlap) / len(gold_ids),
        "covered": float(len(overlap)),
        "gold": float(len(gold_ids)),
    }


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    rows = [r for r in rows if r["gold"] > 0]
    n = len(rows)
    gold_total = sum(r["gold"] for r in rows)
    return {
        "n_with_sources": n,
        "hit_any": sum(r["hit_any"] for r in rows) / n if n else 0.0,
        "full_cover": sum(r["full_cover"] for r in rows) / n if n else 0.0,
        "mean_recall": sum(r["recall"] for r in rows) / n if n else 0.0,
        "micro_recall": sum(r["covered"] for r in rows) / gold_total if gold_total else 0.0,
        "source_miss": int(sum(1 for r in rows if r["hit_any"] == 0.0)),
    }


def evaluate_dataset(
    name: str,
    data: Path,
    final_artifact: Path | None,
    pool_sizes: list[int],
    top_per_signal_values: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    samples = load_dataset(str(data))
    sources = load_answer_sources(data)
    trace_selected = load_trace_selected(final_artifact)
    summary_rows: list[dict[str, Any]] = []
    per_case_rows: list[dict[str, Any]] = []

    def add_summary(method: str, pool_size: int | str, top_per_signal: int | str, recalls: list[dict[str, float]], avg_pool_tokens: float, avg_pool_items: float) -> None:
        s = summarize(recalls)
        summary_rows.append({
            "dataset": name,
            "method": method,
            "pool_size": pool_size,
            "top_per_signal": top_per_signal,
            "avg_pool_items": round(avg_pool_items, 2),
            "avg_pool_tokens": round(avg_pool_tokens, 2),
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()},
        })

    if trace_selected:
        recalls = []
        toks = []
        items = []
        by_qid = {s.qid: s for s in samples}
        for qid, ids in trace_selected.items():
            sample = by_qid.get(qid)
            gold = sources.get(qid, set())
            recalls.append(recall_for_ids(ids, gold))
            memory_by_id = {norm_id(m.id): m for m in sample.memory_bank} if sample else {}
            toks.append(sum(memory_by_id[x].tokens for x in ids if x in memory_by_id))
            items.append(len(ids))
        add_summary("trace_final_selected", "final", "final", recalls, sum(toks) / max(1, len(toks)), sum(items) / max(1, len(items)))

    for pool_size in pool_sizes:
        for signal in ["bm25", "tfidf", "lexical", "entity", "date_numeric", "recency"]:
            recalls = []
            toks = []
            items = []
            for sample in samples:
                selected = single_signal(sample, signal, pool_size)
                ids = [norm_id(m.id) for m in selected]
                gold = sources.get(sample.qid, set())
                rec = recall_for_ids(ids, gold)
                recalls.append(rec)
                toks.append(sum(m.tokens for m in selected))
                items.append(len(selected))
            add_summary(signal, pool_size, "", recalls, sum(toks) / len(toks), sum(items) / len(items))

        for top_per_signal in top_per_signal_values:
            recalls = []
            toks = []
            items = []
            for sample in samples:
                selected = access_union(sample, top_per_signal=top_per_signal, pool_size=pool_size)
                ids = [norm_id(m.id) for m in selected]
                gold = sources.get(sample.qid, set())
                rec = recall_for_ids(ids, gold)
                recalls.append(rec)
                toks.append(sum(m.tokens for m in selected))
                items.append(len(selected))
                if rec["hit_any"] == 0.0 and gold:
                    per_case_rows.append({
                        "dataset": name,
                        "method": "candidate_union",
                        "pool_size": pool_size,
                        "top_per_signal": top_per_signal,
                        "qid": sample.qid,
                        "question_type": sample.meta.get("question_type", sample.meta.get("locomo_category", "")),
                        "question": sample.question,
                        "gold_sources": " ".join(sorted(gold)),
                        "selected_ids": " ".join(ids[:20]),
                    })
            add_summary("candidate_union", pool_size, top_per_signal, recalls, sum(toks) / len(toks), sum(items) / len(items))
    return summary_rows, per_case_rows


def parse_named_path(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("Use NAME=PATH")
    name, path = text.split("=", 1)
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", action="append", required=True, type=parse_named_path)
    parser.add_argument("--artifact", action="append", default=[], type=parse_named_path)
    parser.add_argument("--pool_sizes", nargs="+", type=int, default=[8, 16, 32, 64, 128])
    parser.add_argument("--top_per_signal", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--output_dir", required=True, type=Path)
    args = parser.parse_args()

    artifact_by_name = dict(args.artifact)
    all_summary: list[dict[str, Any]] = []
    all_cases: list[dict[str, Any]] = []
    for name, data in args.data:
        summary, cases = evaluate_dataset(
            name=name,
            data=data,
            final_artifact=artifact_by_name.get(name),
            pool_sizes=args.pool_sizes,
            top_per_signal_values=args.top_per_signal,
        )
        all_summary.extend(summary)
        all_cases.extend(cases)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "access_path_recall_summary.csv"
    cases_path = args.output_dir / "candidate_union_source_misses.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_summary[0].keys()))
        writer.writeheader()
        writer.writerows(all_summary)
    if all_cases:
        with cases_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_cases[0].keys()))
            writer.writeheader()
            writer.writerows(all_cases)
    else:
        cases_path.write_text("", encoding="utf-8")

    # Markdown table with the strongest candidate-union row per dataset.
    best: dict[str, dict[str, Any]] = {}
    for row in all_summary:
        if row["method"] != "candidate_union":
            continue
        key = str(row["dataset"])
        old = best.get(key)
        if old is None or (float(row["hit_any"]), float(row["mean_recall"]), -float(row["avg_pool_items"])) > (
            float(old["hit_any"]),
            float(old["mean_recall"]),
            -float(old["avg_pool_items"]),
        ):
            best[key] = row
    lines = [
        "# TRACE Access-Path Candidate Recall",
        "",
        "| Dataset | Pool | Top/signal | Hit any | Full cover | Mean recall | Source miss | Avg items | Avg tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in sorted(best):
        row = best[dataset]
        lines.append(
            f"| {dataset} | {row['pool_size']} | {row['top_per_signal']} | {row['hit_any']:.4f} | "
            f"{row['full_cover']:.4f} | {row['mean_recall']:.4f} | {row['source_miss']} | "
            f"{row['avg_pool_items']} | {row['avg_pool_tokens']} |"
        )
    (args.output_dir / "access_path_recall_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {summary_path}")
    print(f"[saved] {cases_path}")
    print(f"[saved] {args.output_dir / 'access_path_recall_report.md'}")


if __name__ == "__main__":
    main()
