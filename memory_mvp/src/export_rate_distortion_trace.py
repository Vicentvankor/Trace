from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.selectors import select_trace_rate_distortion_code_token_budget
from src.dataset_loader import Sample, load_dataset
from src.run_baselines import contract_route_v9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export explicit TRACE rate-distortion evidence-code decisions."
    )
    parser.add_argument("--data", required=True, help="Processed memory QA JSONL.")
    parser.add_argument("--budget", type=int, default=4096, help="Evidence-code token budget.")
    parser.add_argument("--output_jsonl", required=True, type=Path)
    parser.add_argument("--summary_csv", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=0, help="Optional first-N smoke limit.")
    parser.add_argument("--min_value", type=float, default=0.015)
    parser.add_argument("--rate_exponent", type=float, default=0.35)
    parser.add_argument("--max_trace_candidates", type=int, default=3)
    parser.add_argument("--no_progress", action="store_true")
    return parser.parse_args()


def source_id(memory_id: object) -> str:
    mid = str(memory_id)
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def answer_sources(sample: Sample) -> set[str]:
    return {str(x) for x in (sample.meta or {}).get("answer_session_ids", [])}


def question_type(sample: Sample) -> str:
    return str((sample.meta or {}).get("question_type", "unknown"))


def summarize(rows: list[dict[str, Any]], group_key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(group_key, "overall"))].append(row)
    if group_key != "overall":
        groups["overall"] = rows

    out: list[dict[str, Any]] = []
    for group, subset in sorted(groups.items(), key=lambda item: (item[0] != "overall", item[0])):
        n = len(subset)
        if not n:
            continue
        has_gold = [row for row in subset if row["answer_source_count"] > 0]
        denom = max(1, len(has_gold))
        out.append(
            {
                "group": group,
                "n": n,
                "avg_selected_count": round(sum(row["selected_count"] for row in subset) / n, 3),
                "avg_code_rate": round(sum(row["code_rate"] for row in subset) / n, 3),
                "avg_raw_tokens": round(sum(row["raw_selected_tokens"] for row in subset) / n, 3),
                "avg_expected_distortion_reduction": round(
                    sum(row["expected_distortion_reduction"] for row in subset) / n, 6
                ),
                "avg_information_gain": round(sum(row["avg_information_gain"] for row in subset) / n, 6),
                "avg_slot_coverage_gain": round(sum(row["avg_slot_coverage_gain"] for row in subset) / n, 6),
                "avg_decoder_support_gain": round(sum(row["avg_decoder_support_gain"] for row in subset) / n, 6),
                "avg_redundancy_risk": round(sum(row["avg_redundancy_risk"] for row in subset) / n, 6),
                "avg_conflict_staleness_risk": round(
                    sum(row["avg_conflict_staleness_risk"] for row in subset) / n, 6
                ),
                "avg_utility_per_rate": round(sum(row["avg_utility_per_rate"] for row in subset) / n, 6),
                "answer_source_hit_rate": round(sum(row["answer_source_hit"] for row in has_gold) / denom, 4),
                "answer_source_full_cover_rate": round(
                    sum(row["answer_source_full_cover"] for row in has_gold) / denom, 4
                ),
            }
        )
    return out


def chosen_component_mean(trace: dict[str, Any], key: str) -> float:
    values: list[float] = []
    for step in trace.get("steps", []):
        chosen = step.get("chosen", {})
        try:
            values.append(float(chosen.get(key, 0.0)))
        except (TypeError, ValueError):
            continue
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for idx, sample in enumerate(samples, start=1):
            route_label, route_reason = contract_route_v9(sample)
            selection = select_trace_rate_distortion_code_token_budget(
                sample.memory_bank,
                sample.question,
                args.budget,
                route_label=route_label,
                question_date=str((sample.meta or {}).get("question_date", "")),
                min_value=args.min_value,
                rate_exponent=args.rate_exponent,
                max_trace_candidates=args.max_trace_candidates,
            )
            selected_ids = [str(memory.id) for memory in selection.selected]
            selected_sources = {source_id(mid) for mid in selected_ids}
            gold_sources = answer_sources(sample)
            source_hit = bool(gold_sources & selected_sources) if gold_sources else False
            full_cover = bool(gold_sources) and gold_sources <= selected_sources
            code_rate = int(selection.trace.get("total_rate", 0))
            raw_tokens = int(sum(max(1, int(memory.tokens)) for memory in selection.selected))
            edr = float(selection.trace.get("total_expected_distortion_reduction", 0.0))
            avg_information_gain = chosen_component_mean(selection.trace, "information_gain")
            avg_slot_coverage_gain = chosen_component_mean(selection.trace, "slot_coverage_gain")
            avg_decoder_support_gain = chosen_component_mean(selection.trace, "decoder_support_gain")
            avg_redundancy_risk = chosen_component_mean(selection.trace, "redundancy_risk")
            avg_conflict_staleness_risk = chosen_component_mean(selection.trace, "conflict_staleness_risk")
            avg_utility_per_rate = chosen_component_mean(selection.trace, "utility_per_rate")
            row = {
                "qid": sample.qid,
                "question_type": question_type(sample),
                "route_label": route_label,
                "route_reason": route_reason,
                "budget": args.budget,
                "selected_memory_ids": selected_ids,
                "selected_count": len(selected_ids),
                "code_rate": code_rate,
                "raw_selected_tokens": raw_tokens,
                "expected_distortion_reduction": round(edr, 6),
                "avg_information_gain": round(avg_information_gain, 6),
                "avg_slot_coverage_gain": round(avg_slot_coverage_gain, 6),
                "avg_decoder_support_gain": round(avg_decoder_support_gain, 6),
                "avg_redundancy_risk": round(avg_redundancy_risk, 6),
                "avg_conflict_staleness_risk": round(avg_conflict_staleness_risk, 6),
                "avg_utility_per_rate": round(avg_utility_per_rate, 6),
                "answer_source_count": len(gold_sources),
                "answer_source_hit": int(source_hit),
                "answer_source_full_cover": int(full_cover),
                "trace": selection.trace,
            }
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not args.no_progress and (idx == 1 or idx % 25 == 0 or idx == len(samples)):
                print(f"[trace] {idx}/{len(samples)} qid={sample.qid} route={route_label} selected={len(selected_ids)}")

    summary_rows = summarize(rows, "route_label") + [
        {**row, "group_type": "question_type"} for row in summarize(rows, "question_type")
    ]
    with args.summary_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "group",
            "group_type",
            "n",
            "avg_selected_count",
            "avg_code_rate",
            "avg_raw_tokens",
            "avg_expected_distortion_reduction",
            "avg_information_gain",
            "avg_slot_coverage_gain",
            "avg_decoder_support_gain",
            "avg_redundancy_risk",
            "avg_conflict_staleness_risk",
            "avg_utility_per_rate",
            "answer_source_hit_rate",
            "answer_source_full_cover_rate",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            if "group_type" not in row:
                row = {**row, "group_type": "route_label"}
            writer.writerow(row)

    print(f"[saved] trace={args.output_jsonl}")
    print(f"[saved] summary={args.summary_csv}")


if __name__ == "__main__":
    main()
