from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.selectors import _trace_rd_candidate_pool, select_trace_rate_distortion_code_token_budget
from src.dataset_loader import Sample, load_dataset
from src.run_baselines import contract_route_v9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "No-API sensitivity diagnostic for TRACE's rate-distortion physical "
            "cost model. It perturbs optimizer constants while keeping the "
            "contract policy, dataset, and budget fixed."
        )
    )
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--variant_set", choices=["compact", "full"], default="full")
    parser.add_argument("--datasets", nargs="*", default=[])
    parser.add_argument("--no_progress", action="store_true")
    return parser.parse_args()


def source_id(memory_id: object) -> str:
    mid = str(memory_id)
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def answer_sources(sample: Sample) -> set[str]:
    return {source_id(x) for x in (sample.meta or {}).get("answer_session_ids", [])}


def variant_grid(variant_set: str) -> list[dict[str, Any]]:
    """Single-factor perturbations around the deployed physical cost model."""
    compact = [
        {"variant": "deployed"},
        {"variant": "eta_low", "rate_exponent": 0.25},
        {"variant": "eta_high", "rate_exponent": 0.50},
        {"variant": "cutoff_high", "min_value": 0.030},
        {"variant": "support_floor_low", "support_floor_scale": 0.50},
        {"variant": "support_floor_high", "support_floor_scale": 1.50},
        {"variant": "pool_cap_24", "internal_pool_cap": 24},
        {"variant": "pool_cap_64", "internal_pool_cap": 64},
        {"variant": "coverage_low", "rd_weights": {"coverage": 0.75}},
        {"variant": "coverage_high", "rd_weights": {"coverage": 1.35}},
        {"variant": "risk_high", "rd_weights": {"redundancy": 0.75, "staleness": 1.20}},
    ]
    if variant_set == "compact":
        return compact
    return [
        *compact[:3],
        {"variant": "cutoff_low", "min_value": 0.005},
        *compact[3:],
        {"variant": "information_low", "rd_weights": {"information": 0.50}},
        {"variant": "information_high", "rd_weights": {"information": 1.00}},
        {"variant": "risk_low", "rd_weights": {"redundancy": 0.20, "staleness": 0.45}},
        {"variant": "decoder_support_low", "rd_weights": {"decoder_support": 0.65}},
        {"variant": "decoder_support_high", "rd_weights": {"decoder_support": 1.35}},
    ]


def dataset_specs(args: argparse.Namespace) -> list[tuple[str, Path]]:
    if args.datasets:
        specs: list[tuple[str, Path]] = []
        for item in args.datasets:
            if "=" in item:
                name, path = item.split("=", 1)
            else:
                path_obj = Path(item)
                name = path_obj.stem
                path = item
            specs.append((name, Path(path)))
        return specs
    return [
        ("S500", ROOT / "data/processed/longmemeval_s_500.jsonl"),
        ("M500", ROOT / "data/processed/longmemeval_m_500.jsonl"),
        ("O500", ROOT / "data/processed/longmemeval_o_500.jsonl"),
    ]


def evaluate_variant(
    *,
    dataset_name: str,
    prepared_samples: list[dict[str, Any]],
    variant: dict[str, Any],
    budget: int,
    no_progress: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    route_counts: Counter[str] = Counter()
    for idx, prepared in enumerate(prepared_samples, start=1):
        sample = prepared["sample"]
        route_label = prepared["route_label"]
        candidate_pool = prepared["candidate_pool"]
        route_counts[route_label] += 1
        selection = select_trace_rate_distortion_code_token_budget(
            sample.memory_bank,
            sample.question,
            budget,
            route_label=route_label,
            question_date=str((sample.meta or {}).get("question_date", "")),
            candidate_pool=candidate_pool,
            min_value=float(variant.get("min_value", 0.015)),
            rate_exponent=float(variant.get("rate_exponent", 0.35)),
            rd_weights=variant.get("rd_weights"),
            support_floor_scale=float(variant.get("support_floor_scale", 1.0)),
            internal_pool_cap=int(variant.get("internal_pool_cap", 40)),
            max_trace_candidates=0,
        )
        selected_ids = [str(memory.id) for memory in selection.selected]
        selected_sources = {source_id(mid) for mid in selected_ids}
        gold = answer_sources(sample)
        overlap = selected_sources & gold
        rows.append(
            {
                "dataset": dataset_name,
                "variant": variant["variant"],
                "qid": sample.qid,
                "route_label": route_label,
                "question_type": str((sample.meta or {}).get("question_type", "")),
                "selected_count": len(selection.selected),
                "candidate_count": int(selection.trace.get("candidate_count", 0)),
                "code_rate": int(selection.trace.get("total_rate", 0)),
                "raw_selected_tokens": int(sum(max(1, int(memory.tokens)) for memory in selection.selected)),
                "expected_distortion_reduction": float(
                    selection.trace.get("total_expected_distortion_reduction", 0.0)
                ),
                "answer_source_count": len(gold),
                "answer_source_hit": int(bool(overlap)) if gold else 0,
                "answer_source_full_cover": int(bool(gold) and gold <= selected_sources),
                "answer_source_recall": len(overlap) / len(gold) if gold else 0.0,
            }
        )
        if not no_progress and (idx == 1 or idx % 100 == 0 or idx == len(prepared_samples)):
            print(f"[{dataset_name}:{variant['variant']}] {idx}/{len(prepared_samples)}")

    n = len(rows)
    gold_rows = [row for row in rows if row["answer_source_count"] > 0]
    denom = max(1, len(gold_rows))
    summary = {
        "dataset": dataset_name,
        "variant": variant["variant"],
        "n": n,
        "budget": budget,
        "rate_exponent": variant.get("rate_exponent", 0.35),
        "min_value": variant.get("min_value", 0.015),
        "support_floor_scale": variant.get("support_floor_scale", 1.0),
        "internal_pool_cap": variant.get("internal_pool_cap", 40),
        "rd_weights": json.dumps(variant.get("rd_weights", {}), sort_keys=True),
        "avg_selected_count": round(sum(row["selected_count"] for row in rows) / max(1, n), 4),
        "avg_candidate_count": round(sum(row["candidate_count"] for row in rows) / max(1, n), 4),
        "avg_code_rate": round(sum(row["code_rate"] for row in rows) / max(1, n), 4),
        "avg_raw_selected_tokens": round(sum(row["raw_selected_tokens"] for row in rows) / max(1, n), 4),
        "avg_edr": round(sum(row["expected_distortion_reduction"] for row in rows) / max(1, n), 6),
        "answer_source_hit_rate": round(sum(row["answer_source_hit"] for row in gold_rows) / denom, 4),
        "answer_source_full_cover_rate": round(sum(row["answer_source_full_cover"] for row in gold_rows) / denom, 4),
        "mean_answer_source_recall": round(sum(row["answer_source_recall"] for row in gold_rows) / denom, 4),
        "routes": json.dumps(dict(sorted(route_counts.items())), sort_keys=True),
    }
    return summary, rows


def prepare_samples(samples: list[Sample], budget: int, dataset_name: str, no_progress: bool) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for idx, sample in enumerate(samples, start=1):
        route_label, route_reason = contract_route_v9(sample)
        candidate_pool = _trace_rd_candidate_pool(
            sample.memory_bank,
            sample.question,
            budget,
            route_label,
            question_date=str((sample.meta or {}).get("question_date", "")),
        )
        prepared.append(
            {
                "sample": sample,
                "route_label": route_label,
                "route_reason": route_reason,
                "candidate_pool": candidate_pool,
            }
        )
        if not no_progress and (idx == 1 or idx % 100 == 0 or idx == len(samples)):
            print(f"[{dataset_name}:prepare] {idx}/{len(samples)}")
    return prepared


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# TRACE RD Optimizer Sensitivity",
        "",
        "This no-API diagnostic perturbs one optimizer constant at a time while",
        "holding the contract policy, dataset, and token budget fixed. Metrics are",
        "source-availability proxies, not semantic answer accuracy.",
        "",
        "| Dataset | Variant | N | Avg rate | Avg rows | Mean source recall | Hit | Full cover | Avg EDR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {dataset} | {variant} | {n} | {avg_code_rate:.1f} | {avg_selected_count:.2f} | "
            "{mean_answer_source_recall:.4f} | {answer_source_hit_rate:.4f} | "
            "{answer_source_full_cover_rate:.4f} | {avg_edr:.3f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def deterministic_spread(samples: list[Sample], limit: int) -> list[Sample]:
    if limit <= 0 or len(samples) <= limit:
        return samples
    if limit == 1:
        return [samples[0]]
    positions = [round(i * (len(samples) - 1) / (limit - 1)) for i in range(limit)]
    seen: set[int] = set()
    out: list[Sample] = []
    for pos in positions:
        idx = min(max(0, int(pos)), len(samples) - 1)
        if idx in seen:
            continue
        seen.add(idx)
        out.append(samples[idx])
    return out


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for dataset_name, path in dataset_specs(args):
        samples = load_dataset(str(path))
        if args.limit and args.limit > 0:
            samples = deterministic_spread(samples, args.limit)
        prepared_samples = prepare_samples(samples, args.budget, dataset_name, args.no_progress)
        for variant in variant_grid(args.variant_set):
            summary, rows = evaluate_variant(
                dataset_name=dataset_name,
                prepared_samples=prepared_samples,
                variant=variant,
                budget=args.budget,
                no_progress=args.no_progress,
            )
            summary_rows.append(summary)
            detail_rows.extend(rows)
    write_csv(args.output_dir / "trace_rd_sensitivity_summary.csv", summary_rows)
    write_csv(args.output_dir / "trace_rd_sensitivity_details.csv", detail_rows)
    write_markdown(args.output_dir / "trace_rd_sensitivity.md", summary_rows)
    print(f"[saved] {args.output_dir / 'trace_rd_sensitivity_summary.csv'}")
    print(f"[saved] {args.output_dir / 'trace_rd_sensitivity.md'}")


if __name__ == "__main__":
    main()
