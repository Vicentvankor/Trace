from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prompt.template import format_composed_memories
from retrieval.selectors import (
    _trace_rd_candidate_pool,
    select_trace_rate_distortion_code_token_budget,
)
from src.dataset_loader import MemoryItem, Sample, load_dataset
from src.run_baselines import contract_route_v9, estimate_rendered_memory_tokens


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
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
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "TRACE index-interaction benchmark. Times no-index scan versus an "
            "in-memory inverted access path feeding the same TRACE RD selector."
        )
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dataset_name", default="")
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--sample_limit", type=int, default=60)
    parser.add_argument("--memory_sizes", nargs="+", type=int, default=[100, 500, 2500, 10000])
    parser.add_argument("--candidate_cap", type=int, default=64)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def timed_ms(fn):
    start = now_ms()
    result = fn()
    return result, now_ms() - start


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1}


def source_id(memory_id: object) -> str:
    mid = str(memory_id)
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def answer_sources(sample: Sample) -> set[str]:
    return {source_id(x) for x in sample.meta.get("answer_session_ids", [])}


def source_recall(memories: Iterable[MemoryItem], gold: set[str]) -> tuple[float, float]:
    if not gold:
        return 0.0, 0.0
    found = {source_id(m.id) for m in memories} & gold
    return (1.0 if found else 0.0), len(found) / len(gold)


def stable_seed(*parts: object) -> int:
    text = "||".join(str(part) for part in parts)
    return int(hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:16], 16)


def collect_global_memories(samples: list[Sample]) -> list[MemoryItem]:
    memories: list[MemoryItem] = []
    seen: set[str] = set()
    for sample in samples:
        for memory in sample.memory_bank:
            mid = str(memory.id)
            if mid in seen:
                continue
            memories.append(memory)
            seen.add(mid)
    return memories


def build_scaled_bank(
    sample: Sample,
    global_memories: list[MemoryItem],
    target_size: int,
    rng: random.Random,
) -> list[MemoryItem]:
    """Build deterministic distractor-expanded stores while preserving gold sources."""
    gold = answer_sources(sample)
    selected: list[MemoryItem] = []
    seen: set[str] = set()
    for memory in sample.memory_bank:
        if source_id(memory.id) in gold and str(memory.id) not in seen:
            selected.append(memory)
            seen.add(str(memory.id))
    for memory in sample.memory_bank:
        if len(selected) >= min(target_size, len(sample.memory_bank)):
            break
        if str(memory.id) in seen:
            continue
        selected.append(memory)
        seen.add(str(memory.id))
    if len(selected) < target_size and global_memories:
        start = rng.randrange(len(global_memories))
        for offset in range(len(global_memories)):
            memory = global_memories[(start + offset) % len(global_memories)]
            if str(memory.id) in seen:
                continue
            selected.append(memory)
            seen.add(str(memory.id))
            if len(selected) >= target_size:
                break
    return sorted(selected[:target_size], key=lambda m: (m.time, m.id))


class InvertedMemoryIndex:
    """Minimal in-memory inverted access path for TRACE candidate proposals."""

    def __init__(self, memories: list[MemoryItem]) -> None:
        self.memories = list(memories)
        self.by_id = {str(m.id): m for m in self.memories}
        self.postings: dict[str, set[str]] = defaultdict(set)
        for memory in self.memories:
            self._add_to_postings(memory)

    def _add_to_postings(self, memory: MemoryItem) -> None:
        mid = str(memory.id)
        for token in content_tokens(memory.text):
            self.postings[token].add(mid)

    def append(self, memory: MemoryItem) -> None:
        self.memories.append(memory)
        self.by_id[str(memory.id)] = memory
        self._add_to_postings(memory)

    def query(self, question: str, route_label: str, cap: int) -> list[MemoryItem]:
        q_tokens = content_tokens(question)
        scores: dict[str, float] = defaultdict(float)
        for token in q_tokens:
            for mid in self.postings.get(token, ()):
                scores[mid] += 1.0
        if route_label == "temporal-reasoning":
            for token in ("date", "day", "week", "month", "year", "before", "after", "first", "last"):
                for mid in self.postings.get(token, ()):
                    scores[mid] += 0.35
        elif route_label == "assistant-recall":
            for token in ("assistant", "recommended", "suggested", "told", "mentioned", "provided"):
                for mid in self.postings.get(token, ()):
                    scores[mid] += 0.45
        elif route_label == "multi-session":
            for token in ("total", "spent", "bought", "ordered", "visited", "many", "much"):
                for mid in self.postings.get(token, ()):
                    scores[mid] += 0.35
        elif route_label == "single-session-preference":
            for token in ("prefer", "preference", "like", "favorite", "recommend", "suggest"):
                for mid in self.postings.get(token, ()):
                    scores[mid] += 0.35

        # Recency tail preserves the common memory-system design of mixing exact
        # query hits with recent records.
        recent = sorted(self.memories, key=lambda m: m.time, reverse=True)[: min(10, len(self.memories))]
        for memory in recent:
            scores[str(memory.id)] += 0.10

        ranked = sorted(
            (self.by_id[mid] for mid in scores),
            key=lambda m: (scores[str(m.id)], m.time),
            reverse=True,
        )
        return ranked[:cap]


def composition_mode_for_route(route_label: str) -> str:
    if route_label == "assistant-recall":
        return "assistant_recall_evidence_table"
    if route_label == "knowledge-update":
        return "personal_fact_evidence_table"
    if route_label == "single-session-preference":
        return "preference_profile_composition"
    if route_label == "multi-session":
        return "multi_session_evidence_chain"
    if route_label == "temporal-reasoning":
        return "temporal_fact_snippet_table"
    return "chronological"


def run_one(sample: Sample, memory_bank: list[MemoryItem], budget: int, cap: int) -> list[dict[str, Any]]:
    scaled_sample = replace(sample, memory_bank=memory_bank)
    gold = answer_sources(sample)
    (route_label, _), route_ms = timed_ms(lambda: contract_route_v9(scaled_sample))

    index, index_build_ms = timed_ms(lambda: InvertedMemoryIndex(memory_bank))

    outputs: list[dict[str, Any]] = []
    for access_path in ("no_index_scan", "inverted_index"):
        if access_path == "no_index_scan":
            candidate_pool, access_ms = timed_ms(
                lambda: _trace_rd_candidate_pool(
                    memory_bank,
                    sample.question,
                    budget,
                    route_label,
                    question_date=str(sample.meta.get("question_date", "")),
                )[:cap]
            )
            build_ms = 0.0
        else:
            candidate_pool, access_ms = timed_ms(lambda: index.query(sample.question, route_label, cap))
            build_ms = index_build_ms

        selection, selection_ms = timed_ms(
            lambda: select_trace_rate_distortion_code_token_budget(
                memory_bank,
                sample.question,
                budget,
                route_label=route_label,
                question_date=str(sample.meta.get("question_date", "")),
                candidate_pool=candidate_pool,
            )
        )
        rendered, render_ms = timed_ms(
            lambda: format_composed_memories(
                selection.selected,
                sample.question,
                mode=composition_mode_for_route(route_label),
            )
        )
        synthetic_update = MemoryItem(
            id=f"synthetic_update_{sample.qid}_{access_path}",
            time=(max((m.time for m in memory_bank), default=0) + 1),
            text=f"user: synthetic append-only update for {sample.qid}.",
            tokens=8,
            date=str(sample.meta.get("question_date", "")),
        )
        if access_path == "no_index_scan":
            _, update_ms = timed_ms(lambda: memory_bank + [synthetic_update])
        else:
            _, update_ms = timed_ms(lambda: index.append(synthetic_update))

        pool_hit, pool_recall = source_recall(candidate_pool, gold)
        selected_hit, selected_recall = source_recall(selection.selected, gold)
        outputs.append(
            {
                "qid": sample.qid,
                "question_type": sample.meta.get("question_type", ""),
                "memory_size": len(memory_bank),
                "route_label": route_label,
                "access_path": access_path,
                "candidate_cap": cap,
                "index_build_ms": build_ms,
                "route_ms": route_ms,
                "access_ms": access_ms,
                "rd_selection_ms": selection_ms,
                "render_ms": render_ms,
                "append_update_ms": update_ms,
                "total_compile_ms_excluding_build": route_ms + access_ms + selection_ms + render_ms,
                "total_compile_ms_including_build": route_ms + build_ms + access_ms + selection_ms + render_ms,
                "candidate_pool_size": len(candidate_pool),
                "selected_count": len(selection.selected),
                "pool_hit_any": pool_hit,
                "pool_source_recall": pool_recall,
                "selected_hit_any": selected_hit,
                "selected_source_recall": selected_recall,
                "rendered_tokens": estimate_rendered_memory_tokens(rendered),
                "trace_rate": int(selection.trace.get("total_rate", 0)),
            }
        )
    return outputs


def summarize(rows: list[dict[str, Any]], group_fields: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    metrics = [
        "index_build_ms",
        "route_ms",
        "access_ms",
        "rd_selection_ms",
        "render_ms",
        "append_update_ms",
        "total_compile_ms_excluding_build",
        "total_compile_ms_including_build",
        "candidate_pool_size",
        "selected_count",
        "pool_hit_any",
        "pool_source_recall",
        "selected_hit_any",
        "selected_source_recall",
        "rendered_tokens",
        "trace_rate",
    ]
    out: list[dict[str, Any]] = []
    for key, vals in sorted(groups.items()):
        row = {field: value for field, value in zip(group_fields, key)}
        row["n"] = len(vals)
        for metric in metrics:
            row[f"avg_{metric}"] = round(mean(float(v.get(metric, 0.0)) for v in vals), 4)
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, dataset_name: str, by_path: list[dict[str, Any]]) -> None:
    lines = [
        f"# TRACE Index Interaction Benchmark: {dataset_name}",
        "",
        "This no-API benchmark compares TRACE above two access paths: the deployed no-index scan and a lightweight in-memory inverted index. Both feed candidates into the same TRACE rate-distortion selector and renderer.",
        "",
        "| Memory records | Access path | n | Build ms | Access ms | RD select ms | Render ms | Update ms | Total ms excl. build | Pool recall | Selected recall | Rendered tokens |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in by_path:
        lines.append(
            f"| {row['memory_size']} | {row['access_path']} | {row['n']} | "
            f"{float(row['avg_index_build_ms']):.2f} | {float(row['avg_access_ms']):.2f} | "
            f"{float(row['avg_rd_selection_ms']):.2f} | {float(row['avg_render_ms']):.2f} | "
            f"{float(row['avg_append_update_ms']):.4f} | "
            f"{float(row['avg_total_compile_ms_excluding_build']):.2f} | "
            f"{float(row['avg_pool_source_recall']):.4f} | "
            f"{float(row['avg_selected_source_recall']):.4f} | "
            f"{float(row['avg_rendered_tokens']):.1f} |"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- `Build ms` is one-time in-memory index construction; `Update ms` is append-only insertion.",
            "- `Total ms excl. build` is query-time route + access + TRACE RD selection + rendering.",
            "- The indexed path tests TRACE's systems boundary: backend access path changes source availability and latency, while TRACE's evidence-code selector and renderer remain unchanged.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    limited = samples[: args.sample_limit] if args.sample_limit > 0 else samples
    global_memories = collect_global_memories(samples)
    dataset_name = args.dataset_name or Path(args.data).stem
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[start] dataset={dataset_name} samples={len(limited)} global_memories={len(global_memories)} "
        f"sizes={args.memory_sizes} cap={args.candidate_cap}",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    total = len(limited) * len(args.memory_sizes)
    done = 0
    for sample in limited:
        for size in args.memory_sizes:
            rng = random.Random(stable_seed(args.seed, sample.qid, size))
            bank = build_scaled_bank(sample, global_memories, size, rng)
            rows.extend(run_one(sample, bank, args.budget, args.candidate_cap))
            done += 1
        if done == 1 or done % 10 == 0 or done == total:
            print(f"[progress] runs={done}/{total}", flush=True)

    by_path = summarize(rows, ["memory_size", "access_path"])
    detail_path = out_dir / f"{dataset_name}_trace_index_interaction_details.csv"
    summary_path = out_dir / f"{dataset_name}_trace_index_interaction_summary.csv"
    md_path = out_dir / f"{dataset_name}_trace_index_interaction.md"
    write_csv(detail_path, rows)
    write_csv(summary_path, by_path)
    write_markdown(md_path, dataset_name, by_path)
    print(f"[saved] {detail_path}")
    print(f"[saved] {summary_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    main()
