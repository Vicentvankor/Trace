from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ICDE systems benchmark for TRACE access path, RD selection, rendering, and append-only update cost."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dataset_name", default="")
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--sample_limit", type=int, default=100)
    parser.add_argument("--memory_sizes", nargs="+", type=int, default=[50, 100, 250, 500, 1000, 2500, 5000])
    parser.add_argument("--candidate_caps", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def source_id(memory_id: object) -> str:
    mid = str(memory_id)
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def answer_sources(sample: Sample) -> set[str]:
    return {source_id(x) for x in sample.meta.get("answer_session_ids", [])}


def selected_source_recall(selected: Iterable[MemoryItem], gold_sources: set[str]) -> tuple[float, float, float]:
    selected_sources = {source_id(memory.id) for memory in selected}
    overlap = selected_sources & gold_sources
    hit_any = 1.0 if overlap else 0.0
    full_cover = 1.0 if gold_sources and gold_sources <= selected_sources else 0.0
    recall = len(overlap) / len(gold_sources) if gold_sources else 0.0
    return hit_any, full_cover, recall


def load_samples_with_limit(path: str, limit: int) -> list[Sample]:
    samples = load_dataset(path)
    return samples[:limit] if limit > 0 else samples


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
    """Build a deterministic scaled memory bank while preserving gold sources."""
    gold = answer_sources(sample)
    selected: list[MemoryItem] = []
    seen: set[str] = set()

    for memory in sample.memory_bank:
        sid = source_id(memory.id)
        if sid in gold and str(memory.id) not in seen:
            selected.append(memory)
            seen.add(str(memory.id))

    for memory in sample.memory_bank:
        if len(selected) >= min(target_size, len(sample.memory_bank)):
            break
        if str(memory.id) in seen:
            continue
        selected.append(memory)
        seen.add(str(memory.id))

    if len(selected) < target_size:
        start = rng.randrange(max(1, len(global_memories)))
        for offset in range(len(global_memories)):
            memory = global_memories[(start + offset) % len(global_memories)]
            mid = str(memory.id)
            if mid in seen:
                continue
            selected.append(memory)
            seen.add(mid)
            if len(selected) >= target_size:
                break

    return sorted(selected[:target_size], key=lambda m: (m.time, m.id))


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


def timed_ms(fn):
    start = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - start) * 1000.0


def stable_seed(*parts: object) -> int:
    text = "||".join(str(part) for part in parts)
    return int(hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:16], 16)


def run_one(sample: Sample, memory_bank: list[MemoryItem], budget: int, cap: int) -> dict[str, Any]:
    scaled_sample = replace(sample, memory_bank=memory_bank)
    gold = answer_sources(sample)

    (route_label, route_reason), route_ms = timed_ms(lambda: contract_route_v9(scaled_sample))
    candidate_pool, access_ms = timed_ms(
        lambda: _trace_rd_candidate_pool(
            memory_bank,
            sample.question,
            budget,
            route_label,
            question_date=str(sample.meta.get("question_date", "")),
        )[:cap]
    )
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
        id=f"synthetic_update_{sample.qid}",
        time=(max((m.time for m in memory_bank), default=0) + 1),
        text=f"user: synthetic append-only update for {sample.qid}.",
        tokens=8,
        date=str(sample.meta.get("question_date", "")),
    )
    _, update_ms = timed_ms(lambda: memory_bank + [synthetic_update])

    hit_any, full_cover, recall = selected_source_recall(selection.selected, gold)
    pool_hit, pool_full, pool_recall = selected_source_recall(candidate_pool, gold)
    trace = selection.trace
    return {
        "qid": sample.qid,
        "question_type": sample.meta.get("question_type", ""),
        "memory_size": len(memory_bank),
        "candidate_cap": cap,
        "route_label": route_label,
        "route_reason": route_reason,
        "route_ms": route_ms,
        "access_path_ms": access_ms,
        "rd_selection_ms": selection_ms,
        "render_ms": render_ms,
        "append_update_ms": update_ms,
        "total_compile_ms": route_ms + access_ms + selection_ms + render_ms,
        "candidate_pool_size": len(candidate_pool),
        "selected_count": len(selection.selected),
        "candidate_raw_tokens": sum(max(1, int(m.tokens)) for m in candidate_pool),
        "selected_raw_tokens": sum(max(1, int(m.tokens)) for m in selection.selected),
        "rendered_tokens": estimate_rendered_memory_tokens(rendered),
        "trace_rate": int(trace.get("total_rate", 0)),
        "trace_expected_distortion_reduction": float(trace.get("total_expected_distortion_reduction", 0.0)),
        "pool_hit_any": pool_hit,
        "pool_full_cover": pool_full,
        "pool_source_recall": pool_recall,
        "selected_hit_any": hit_any,
        "selected_full_cover": full_cover,
        "selected_source_recall": recall,
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def summarize(rows: list[dict[str, Any]], group_fields: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)

    metrics = [
        "route_ms",
        "access_path_ms",
        "rd_selection_ms",
        "render_ms",
        "append_update_ms",
        "total_compile_ms",
        "candidate_pool_size",
        "selected_count",
        "candidate_raw_tokens",
        "selected_raw_tokens",
        "rendered_tokens",
        "trace_rate",
        "trace_expected_distortion_reduction",
        "pool_hit_any",
        "pool_full_cover",
        "pool_source_recall",
        "selected_hit_any",
        "selected_full_cover",
        "selected_source_recall",
    ]
    out: list[dict[str, Any]] = []
    for key, vals in sorted(groups.items()):
        row = {field: value for field, value in zip(group_fields, key)}
        row["n"] = len(vals)
        for metric in metrics:
            series = [float(v.get(metric, 0.0)) for v in vals]
            row[f"avg_{metric}"] = round(mean(series), 4)
            if metric.endswith("_ms") or metric == "total_compile_ms":
                row[f"p95_{metric}"] = round(percentile(series, 0.95), 4)
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, dataset_name: str, by_size: list[dict[str, Any]], by_cap: list[dict[str, Any]]) -> None:
    lines = [
        f"# TRACE System Scaling Benchmark: {dataset_name}",
        "",
        "This benchmark does not call the answer reader or semantic judge. It times the deployed TRACE contract policy, candidate access path, rate-distortion selection over the candidate pool, rendering, and append-only update insertion.",
        "",
        "## Memory-Size Scaling",
        "",
        "| Memory records | Candidate cap | n | Total compile ms | Access ms | RD select ms | Render ms | Update ms | Selected recall | Rendered tokens |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in by_size:
        lines.append(
            f"| {row['memory_size']} | {row['candidate_cap']} | {row['n']} | "
            f"{float(row['avg_total_compile_ms']):.2f} | {float(row['avg_access_path_ms']):.2f} | "
            f"{float(row['avg_rd_selection_ms']):.2f} | {float(row['avg_render_ms']):.2f} | "
            f"{float(row['avg_append_update_ms']):.4f} | {float(row['avg_selected_source_recall']):.4f} | "
            f"{float(row['avg_rendered_tokens']):.1f} |"
        )
    lines.extend(
        [
            "",
            "## Candidate-Cap Scaling",
            "",
            "| Candidate cap | n | Total compile ms | Pool recall | Selected recall | Rendered tokens | Trace rate |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in by_cap:
        lines.append(
            f"| {row['candidate_cap']} | {row['n']} | {float(row['avg_total_compile_ms']):.2f} | "
            f"{float(row['avg_pool_source_recall']):.4f} | {float(row['avg_selected_source_recall']):.4f} | "
            f"{float(row['avg_rendered_tokens']):.1f} | {float(row['avg_trace_rate']):.1f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    samples = load_samples_with_limit(args.data, args.sample_limit)
    global_memories = collect_global_memories(load_dataset(args.data))
    dataset_name = args.dataset_name or Path(args.data).stem
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[start] dataset={dataset_name} samples={len(samples)} global_memories={len(global_memories)} "
        f"sizes={args.memory_sizes} caps={args.candidate_caps}",
        flush=True,
    )
    detail_rows: list[dict[str, Any]] = []
    total = len(samples) * len(args.memory_sizes) * len(args.candidate_caps)
    done = 0
    for sample_idx, sample in enumerate(samples, start=1):
        for size in args.memory_sizes:
            bank_rng = random.Random(stable_seed(args.seed, sample.qid, size))
            bank = build_scaled_bank(sample, global_memories, size, bank_rng)
            for cap in args.candidate_caps:
                row = run_one(sample, bank, args.budget, cap)
                detail_rows.append(row)
                done += 1
        if sample_idx == 1 or sample_idx % 5 == 0 or sample_idx == len(samples):
            print(f"[progress] samples={sample_idx}/{len(samples)} runs={done}/{total}", flush=True)

    by_size = summarize(detail_rows, ["memory_size", "candidate_cap"])
    # For a compact cap table, use the largest memory size only.
    largest_size = max(args.memory_sizes)
    by_cap = summarize([r for r in detail_rows if int(r["memory_size"]) == largest_size], ["candidate_cap"])

    detail_path = out_dir / f"{dataset_name}_trace_system_scaling_details.csv"
    by_size_path = out_dir / f"{dataset_name}_trace_system_scaling_by_size.csv"
    by_cap_path = out_dir / f"{dataset_name}_trace_system_scaling_by_candidate_cap.csv"
    md_path = out_dir / f"{dataset_name}_trace_system_scaling.md"
    write_csv(detail_path, detail_rows)
    write_csv(by_size_path, by_size)
    write_csv(by_cap_path, by_cap)
    write_markdown(md_path, dataset_name, by_size, by_cap)
    print(f"[saved] {detail_path}")
    print(f"[saved] {by_size_path}")
    print(f"[saved] {by_cap_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    main()
