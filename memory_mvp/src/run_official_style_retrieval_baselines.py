from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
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
UPDATE_TERMS = {"current", "latest", "now", "new", "updated", "changed", "recent", "currently"}
COUNT_TERMS = {"how", "many", "total", "count", "different", "times", "number", "sum"}
PREF_TERMS = {"suggest", "recommend", "prefer", "like", "dislike", "avoid", "favorite", "advice"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build official-code-inspired retrieval contexts for LongMemEval baselines."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--methods", nargs="+", default=[
        "mem0_vector",
        "mem0_graph",
        "magma_query_aware",
        "prism_core",
    ])
    parser.add_argument("--embedding_model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--top_candidates",
        type=int,
        default=0,
        help="Optional retrieval prefilter. The default scores every memory item for fairness.",
    )
    parser.add_argument("--top_k", type=int, default=30)
    parser.add_argument(
        "--selection_cost_mode",
        choices=["truncated", "full"],
        default="truncated",
        help="Use full memory token cost for budgeted selection, or the v2 truncated rendering cost.",
    )
    parser.add_argument(
        "--render_mode",
        choices=["truncated", "full"],
        default="truncated",
        help="Render full memories or the v2 truncated snippets for answer-side reading.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no_sentence_transformer", action="store_true")
    return parser.parse_args()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 and t not in STOPWORDS}


def estimate_text_tokens(text: str) -> int:
    return max(1, len(str(text).split()))


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if abs(hi - lo) < 1e-9:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def date_number_hits(text: str) -> set[str]:
    return set(re.findall(
        r"\b(?:\d+(?:\.\d+)?|jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|"
        r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|yesterday|tomorrow)\w*\b",
        str(text).lower(),
    ))


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", str(text))
    return [p.strip() for p in parts if len(p.strip()) > 8]


def entity_terms(text: str) -> set[str]:
    terms = set()
    raw = str(text)
    for phrase in re.findall(r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*){0,3}\b", raw):
        norm = " ".join(phrase.lower().split())
        if norm and norm not in STOPWORDS:
            terms.add(norm)
    toks = content_tokens(raw)
    for tok in toks:
        if len(tok) >= 5 or tok.isdigit():
            terms.add(tok)
    return terms


def query_profile(question: str) -> dict[str, bool]:
    q = set(tokenize(question))
    return {
        "temporal": bool(q & TEMPORAL_TERMS),
        "update": bool(q & UPDATE_TERMS),
        "count": bool(q & COUNT_TERMS),
        "preference": bool(q & PREF_TERMS),
    }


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


def bm25_scores(question: str, memories: list[MemoryItem]) -> list[float]:
    tokenized = [tokenize(m.text) for m in memories]
    if not tokenized:
        return []
    try:
        return [float(x) for x in BM25Okapi(tokenized).get_scores(tokenize(question))]
    except Exception:
        return [0.0 for _ in memories]


class Embedder:
    def __init__(self, model_name: str, device: str, batch_size: int, disabled: bool = False) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.disabled = disabled
        self.model = None
        self.cache: dict[str, np.ndarray] = {}

    def _load(self) -> None:
        if self.disabled or self.model is not None:
            return
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(self.model_name, device=self.device)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()

    def encode(self, texts: list[str]) -> np.ndarray | None:
        if self.disabled:
            return None
        self._load()
        assert self.model is not None
        out: list[np.ndarray | None] = []
        missing: list[str] = []
        missing_keys: list[str] = []
        for text in texts:
            key = self._key(text)
            if key in self.cache:
                out.append(self.cache[key])
            else:
                out.append(None)
                missing.append(text)
                missing_keys.append(key)
        if missing:
            vecs = self.model.encode(
                missing,
                normalize_embeddings=True,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
            for key, vec in zip(missing_keys, vecs):
                self.cache[key] = np.asarray(vec, dtype=np.float32)
        final = [self.cache[self._key(text)] for text in texts]
        return np.vstack(final).astype(np.float32)


@dataclass
class RetrievalRow:
    memory: MemoryItem
    dense: float
    bm25: float
    tfidf: float
    entity_overlap: float
    recency: float
    temporal_anchor: float
    numeric_overlap: float
    graph_overlap: float = 0.0
    path_score: float = 0.0


def build_rows(sample: Sample, embedder: Embedder, top_candidates: int) -> list[RetrievalRow]:
    memories = sample.memory_bank
    q_terms = content_tokens(sample.question)
    q_entities = entity_terms(sample.question)
    q_dates = date_number_hits(sample.question)
    bm25 = minmax(bm25_scores(sample.question, memories))
    tfidf = minmax(tfidf_scores(sample.question, memories))

    dense = [0.0 for _ in memories]
    vecs = embedder.encode([sample.question] + [m.text for m in memories])
    if vecs is not None and len(memories) > 0:
        sims = np.dot(vecs[1:], vecs[0])
        dense = minmax([float(x) for x in sims])

    max_time = max((m.time for m in memories), default=1)
    seed_indices = sorted(range(len(memories)), key=lambda i: dense[i] + bm25[i] + tfidf[i], reverse=True)[:8]
    seed_entities = set().union(*(entity_terms(memories[i].text) for i in seed_indices)) if seed_indices else set()

    rows: list[RetrievalRow] = []
    for i, memory in enumerate(memories):
        ents = entity_terms(memory.text)
        dates = date_number_hits(memory.text)
        graph_overlap = len((ents | content_tokens(memory.text)) & (seed_entities | q_entities)) / max(
            1, len(seed_entities | q_entities)
        )
        rows.append(
            RetrievalRow(
                memory=memory,
                dense=dense[i],
                bm25=bm25[i] if i < len(bm25) else 0.0,
                tfidf=tfidf[i] if i < len(tfidf) else 0.0,
                entity_overlap=len((q_terms | q_entities) & (content_tokens(memory.text) | ents)) / max(1, len(q_terms | q_entities)),
                recency=memory.time / max(1, max_time),
                temporal_anchor=1.0 if dates else 0.0,
                numeric_overlap=float(len(q_dates & dates)),
                graph_overlap=graph_overlap,
            )
        )
    if top_candidates <= 0 or len(rows) <= top_candidates:
        return rows
    prefilter = sorted(
        rows,
        key=lambda r: r.dense + r.bm25 + r.tfidf + 0.25 * r.entity_overlap + 0.10 * r.recency,
        reverse=True,
    )
    return prefilter[:top_candidates]


def score_mem0_vector(row: RetrievalRow, profile: dict[str, bool]) -> float:
    return 0.72 * row.dense + 0.18 * row.bm25 + 0.06 * row.entity_overlap + 0.04 * row.recency


def score_mem0_graph(row: RetrievalRow, profile: dict[str, bool]) -> float:
    return (
        0.52 * row.dense
        + 0.15 * row.bm25
        + 0.14 * row.entity_overlap
        + 0.13 * row.graph_overlap
        + 0.06 * row.recency
    )


def score_magma(row: RetrievalRow, profile: dict[str, bool]) -> float:
    temporal = 0.14 * row.temporal_anchor if profile["temporal"] else 0.03 * row.temporal_anchor
    update = 0.14 * row.recency if profile["update"] else 0.04 * row.recency
    count = 0.10 * min(1.0, row.numeric_overlap) if profile["count"] else 0.02 * min(1.0, row.numeric_overlap)
    pref = 0.08 * row.entity_overlap if profile["preference"] else 0.0
    return 0.42 * row.dense + 0.20 * row.bm25 + 0.14 * row.tfidf + temporal + update + count + pref


def score_prism(row: RetrievalRow, profile: dict[str, bool]) -> float:
    edge_discount = 1.0
    if profile["temporal"] and row.temporal_anchor:
        edge_discount *= 1.25
    if profile["update"]:
        edge_discount *= 1.0 + 0.20 * row.recency
    if profile["count"] and row.numeric_overlap:
        edge_discount *= 1.12
    relation_path = 0.18 * row.graph_overlap + 0.10 * row.entity_overlap + 0.08 * row.temporal_anchor
    return (0.40 * row.dense + 0.18 * row.bm25 + 0.12 * row.tfidf + relation_path) * edge_discount


SCORERS = {
    "mem0_vector": score_mem0_vector,
    "mem0_graph": score_mem0_graph,
    "magma_query_aware": score_magma,
    "prism_core": score_prism,
}


def selection_cost(memory: MemoryItem, method: str, cost_mode: str) -> int:
    if cost_mode == "full":
        return max(1, int(memory.tokens))
    if method == "prism_core":
        snippets = split_sentences(memory.text)
        rendered = " ".join(snippets[:2]) if snippets else memory.text
        return estimate_text_tokens(rendered[:900]) + 10
    return estimate_text_tokens(memory.text[:1400]) + 10


def select_rows(
    sample: Sample,
    method: str,
    rows: list[RetrievalRow],
    budget: int,
    top_k: int,
    cost_mode: str,
) -> list[MemoryItem]:
    profile = query_profile(sample.question)
    scorer = SCORERS[method]
    ranked = sorted(rows, key=lambda r: (-scorer(r, profile), r.memory.time, r.memory.id))

    if method == "prism_core":
        ranked = prism_compress(sample, ranked, budget=budget, top_k=top_k)

    selected: list[MemoryItem] = []
    used = 0
    seen: set[str] = set()
    for row in ranked:
        memory = row.memory
        if memory.id in seen:
            continue
        cost = selection_cost(memory, method, cost_mode)
        if selected and used + cost > budget:
            continue
        selected.append(memory)
        seen.add(memory.id)
        used += cost
        if len(selected) >= top_k or used >= budget:
            break
    if not selected and sample.memory_bank:
        selected = [max(sample.memory_bank, key=lambda m: m.time)]
    return sorted(selected, key=lambda m: (m.time, m.id))


def prism_compress(sample: Sample, ranked: list[RetrievalRow], budget: int, top_k: int) -> list[RetrievalRow]:
    """PRISM-inspired N3: compact relation-aware evidence before reader input.

    Official PRISM uses a content-only LLM reranker/compressor. Here we keep the
    same retrieval-side role but make it deterministic for same-protocol use:
    retain high-scoring relation/diversity coverage and cap reader-side context.
    """
    profile = query_profile(sample.question)
    selected: list[RetrievalRow] = []
    seen_entities: set[str] = set()
    used = 0
    target_budget = min(budget, 3200)
    for row in ranked:
        ents = entity_terms(row.memory.text)
        novelty = len(ents - seen_entities)
        must_keep = (
            (profile["temporal"] and row.temporal_anchor)
            or (profile["count"] and row.numeric_overlap)
            or (profile["update"] and row.recency > 0.65)
        )
        if selected and novelty == 0 and not must_keep and len(selected) >= max(12, top_k // 2):
            continue
        snippets = split_sentences(row.memory.text)
        rendered = " ".join(snippets[:2]) if snippets else row.memory.text
        cost = estimate_text_tokens(rendered[:900]) + 10
        if selected and used + cost > target_budget:
            continue
        selected.append(row)
        seen_entities |= ents
        used += cost
        if len(selected) >= top_k:
            break
    return selected or ranked[:top_k]


def render_memory_text(method: str, memory: MemoryItem, render_mode: str) -> str:
    if render_mode == "full":
        return memory.text
    if method == "prism_core":
        snippets = split_sentences(memory.text)
        snippet = " ".join(snippets[:2]) if snippets else memory.text
        return snippet[:900]
    return memory.text[:1400]


def render_context(method: str, sample: Sample, memories: list[MemoryItem], render_mode: str) -> str:
    if method == "prism_core":
        lines = [
            "[PRISM-core retrieved evidence]",
            "The bundle is relation/path-ranked and deterministically compressed before answer-side reading.",
        ]
        for i, memory in enumerate(memories, 1):
            snippet = render_memory_text(method, memory, render_mode)
            lines.append(f"{i}. source={memory.id} | t={memory.time} | {snippet[:900]}")
        return "\n".join(lines)

    header = {
        "mem0_vector": "[Mem0 official-style vector memory search]",
        "mem0_graph": "[Mem0g official-style graph/profile memory search]",
        "magma_query_aware": "[MAGMA official-style query-aware memory aggregation]",
    }[method]
    lines = [header]
    for i, memory in enumerate(memories, 1):
        lines.append(f"{i}. source={memory.id} | t={memory.time} | {render_memory_text(method, memory, render_mode)}")
    return "\n".join(lines)


def run_method(args: argparse.Namespace, method: str, samples: list[Sample], embedder: Embedder) -> dict[str, Any]:
    out_path = Path(args.output_dir) / f"retrieval_{method}_k{args.budget}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    existing[str(row.get("qid"))] = row

    rows_out: list[dict[str, Any]] = []
    start = time.perf_counter()
    print(
        f"[start] method={method} n={len(samples)} budget={args.budget} "
        f"top_k={args.top_k} top_candidates={args.top_candidates or 'all'}",
        flush=True,
    )
    for idx, sample in enumerate(samples, 1):
        if sample.qid in existing:
            rows_out.append(existing[sample.qid])
            continue
        rows = build_rows(sample, embedder, args.top_candidates)
        selected = select_rows(
            sample,
            method,
            rows,
            args.budget,
            args.top_k,
            args.selection_cost_mode,
        )
        context = render_context(method, sample, selected, args.render_mode)
        out = {
            "qid": sample.qid,
            "method": method,
            "budget": args.budget,
            "question": sample.question,
            "gold": sample.answer,
            "prediction": "__PENDING__",
            "retrieved_context": context,
            "selected_memory_ids": [m.id for m in selected],
            "composed_memory_ids": [m.id for m in selected],
            "num_selected": len(selected),
            "raw_selected_memory_tokens": sum(max(1, int(m.tokens)) for m in selected),
            "rendered_memory_tokens": estimate_text_tokens(context),
            "estimated_input_tokens": estimate_text_tokens(context) + estimate_text_tokens(sample.question) + 48,
            "question_type": sample.meta.get("question_type", ""),
            "official_style_note": OFFICIAL_NOTES[method],
            "selection_cost_mode": args.selection_cost_mode,
            "render_mode": args.render_mode,
        }
        rows_out.append(out)
        if idx % 10 == 0 or idx == len(samples):
            elapsed = time.perf_counter() - start
            print(f"{method} [{idx}/{len(samples)}] elapsed={elapsed:.1f}s", flush=True)
        if idx % 50 == 0:
            with out_path.open("w", encoding="utf-8") as f:
                for row in rows_out:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = summarize(rows_out, method, args.budget)
    print(f"[done] {method} n={summary['n']} ctx={summary['avg_rendered_memory_tokens']:.1f}", flush=True)
    return summary


OFFICIAL_NOTES = {
    "mem0_vector": "Official-style Mem0 vector-store search over LongMemEval memory items; same split/reader protocol, not Mem0 Cloud.",
    "mem0_graph": "Official-style Mem0g graph/profile expansion using dense seeds and entity-neighborhood expansion; same split/reader protocol, not Mem0 Cloud.",
    "magma_query_aware": "MAGMA-style query-aware aggregation with dense retrieval plus intent-specific temporal/update/count scoring; same split/reader protocol.",
    "prism_core": "PRISM-core-inspired hierarchical bundle/path retrieval plus deterministic N3 compression; same split/reader protocol, not an official PRISM LoCoMo run.",
}


def summarize(rows: list[dict[str, Any]], method: str, budget: int) -> dict[str, Any]:
    by_type: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_type.setdefault(str(row.get("question_type", "unknown")), []).append(row)
    out: dict[str, Any] = {
        "method": method,
        "budget": budget,
        "n": len(rows),
        "avg_rendered_memory_tokens": sum(float(r.get("rendered_memory_tokens", 0)) for r in rows) / max(1, len(rows)),
        "avg_raw_selected_memory_tokens": sum(float(r.get("raw_selected_memory_tokens", 0)) for r in rows) / max(1, len(rows)),
        "avg_selected": sum(float(r.get("num_selected", 0)) for r in rows) / max(1, len(rows)),
    }
    for qtype, vals in sorted(by_type.items()):
        out[f"n_{qtype}"] = len(vals)
        out[f"ctx_{qtype}"] = sum(float(r.get("rendered_memory_tokens", 0)) for r in vals) / max(1, len(vals))
    return out


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    if args.limit > 0:
        samples = samples[: args.limit]
    missing = [m for m in args.methods if m not in SCORERS]
    if missing:
        raise ValueError(f"Unknown methods: {missing}")

    embedder = Embedder(
        model_name=args.embedding_model,
        device=args.device,
        batch_size=args.batch_size,
        disabled=args.no_sentence_transformer,
    )
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    summaries = []
    for method in args.methods:
        summaries.append(run_method(args, method, samples, embedder))

    summary_path = Path(args.output_dir) / "retrieval_summary.csv"
    fieldnames = sorted({k for row in summaries for k in row})
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
