#!/usr/bin/env python3
"""Build a small human/judge validation sample from cached judged predictions."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def by_qid(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(r["qid"]): r for r in rows}


def is_correct(row: dict[str, Any]) -> bool:
    if "judge_correct" in row:
        return float(row["judge_correct"]) >= 0.5
    if "exact_match" in row:
        return float(row["exact_match"]) >= 0.5
    return str(row.get("judge_label", "")).lower() == "correct"


def group_name(tcmc: dict[str, Any], baseline: dict[str, Any]) -> str:
    a = is_correct(tcmc)
    b = is_correct(baseline)
    if a and b:
        return "both_correct"
    if a and not b:
        return "tcmc_only_correct"
    if not a and b:
        return "baseline_only_correct"
    return "both_wrong"


def sample_groups(
    rows: list[dict[str, Any]],
    sample_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["outcome_group"]].append(row)
    for group_rows in groups.values():
        rng.shuffle(group_rows)

    preferred_order = [
        "tcmc_only_correct",
        "baseline_only_correct",
        "both_wrong",
        "both_correct",
    ]
    base_quota = max(1, sample_size // len(preferred_order))
    selected: list[dict[str, Any]] = []
    used_qids: set[str] = set()

    for name in preferred_order:
        for row in groups.get(name, [])[:base_quota]:
            selected.append(row)
            used_qids.add(row["qid"])

    if len(selected) < sample_size:
        leftovers = [r for r in rows if r["qid"] not in used_qids]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: sample_size - len(selected)])

    selected = selected[:sample_size]
    selected.sort(key=lambda r: (r["dataset"], r["outcome_group"], r["qid"]))
    return selected


def build_rows(dataset_name: str, tcmc_path: Path, baseline_path: Path) -> list[dict[str, Any]]:
    tcmc = by_qid(read_jsonl(tcmc_path))
    baseline = by_qid(read_jsonl(baseline_path))
    common = sorted(set(tcmc) & set(baseline))
    rows: list[dict[str, Any]] = []
    for qid in common:
        a = tcmc[qid]
        b = baseline[qid]
        rows.append(
            {
                "dataset": dataset_name,
                "qid": qid,
                "question_type": a.get("question_type") or a.get("adaptive_question_type") or "",
                "outcome_group": group_name(a, b),
                "question": a.get("question") or b.get("question") or "",
                "gold": a.get("gold") or b.get("gold") or b.get("answer") or "",
                "tcmc_prediction": a.get("prediction", ""),
                "tcmc_judge_label": a.get("judge_label", ""),
                "tcmc_judge_correct": a.get("judge_correct", ""),
                "tcmc_judge_reason": a.get("judge_reason", ""),
                "baseline_prediction": b.get("prediction", ""),
                "baseline_judge_label": b.get("judge_label", ""),
                "baseline_judge_correct": b.get("judge_correct", ""),
                "baseline_judge_reason": b.get("judge_reason", ""),
                "human_tcmc_correct": "",
                "human_baseline_correct": "",
                "human_notes": "",
            }
        )
    return rows


def parse_pair(text: str) -> tuple[str, Path, Path]:
    """Parse NAME=TCMC_PATH,BASELINE_PATH."""
    if "=" not in text:
        raise argparse.ArgumentTypeError("Pair must use NAME=TCMC_PATH,BASELINE_PATH format.")
    name, paths = text.split("=", 1)
    if "," not in paths:
        raise argparse.ArgumentTypeError("Pair must use NAME=TCMC_PATH,BASELINE_PATH format.")
    tcmc_path, baseline_path = paths.split(",", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("Pair name cannot be empty.")
    return name, Path(tcmc_path.strip()), Path(baseline_path.strip())


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        counts[(row["dataset"], row["outcome_group"])] += 1
    datasets = sorted({r["dataset"] for r in rows})
    groups = ["tcmc_only_correct", "baseline_only_correct", "both_wrong", "both_correct"]
    lines = ["# Judge / Human Validation Sample", ""]
    lines.append(f"n = {len(rows)}")
    lines.append("")
    lines.append("| Dataset | Outcome group | Count |")
    lines.append("| --- | --- | ---: |")
    for dataset in datasets:
        for group in groups:
            lines.append(f"| {dataset} | {group} | {counts[(dataset, group)]} |")
    lines.append("")
    lines.append("Human annotation columns are intentionally blank in the CSV.")
    lines.append("Fill `human_tcmc_correct`, `human_baseline_correct`, and `human_notes`, then compute agreement.")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output_csv", default="results/paper_validation/judge_human_validation_sample.csv")
    parser.add_argument("--output_md", default="results/paper_validation/judge_human_validation_sample_summary.md")
    parser.add_argument(
        "--pair",
        action="append",
        type=parse_pair,
        help=(
            "Generic comparison pair in NAME=TCMC_JUDGED_JSONL,BASELINE_JUDGED_JSONL format. "
            "When provided, default S500/mixed paths are ignored."
        ),
    )
    parser.add_argument(
        "--s500_tcmc",
        default="results/nonoracle_adaptive_router_s500/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl",
    )
    parser.add_argument(
        "--s500_baseline",
        default="results/longmemeval_s500_routed_bec_judge/judged_longmemeval_s500_routed_bec_routed_bec_k4096.jsonl",
    )
    parser.add_argument(
        "--mixed_tcmc",
        default="results/nonoracle_adaptive_router_mixed_stress/k4096/cached_judged_nonoracle_adaptive_v4_k4096.jsonl",
    )
    parser.add_argument(
        "--mixed_baseline",
        default="results/current_best_budget_curve_mixed_stress_judge/judged_routed_bec_routed_bec_k4096.jsonl",
    )
    args = parser.parse_args()

    all_rows = []
    if args.pair:
        for dataset_name, tcmc_path, baseline_path in args.pair:
            all_rows.extend(build_rows(dataset_name, tcmc_path, baseline_path))
    else:
        all_rows.extend(build_rows("LongMemEval-S500", Path(args.s500_tcmc), Path(args.s500_baseline)))
        all_rows.extend(build_rows("LongMemEval-Mixed-Stress", Path(args.mixed_tcmc), Path(args.mixed_baseline)))

    sampled = sample_groups(all_rows, args.sample_size, args.seed)
    write_csv(Path(args.output_csv), sampled)
    write_summary(Path(args.output_md), sampled)
    print(f"[saved] {args.output_csv} rows={len(sampled)}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
