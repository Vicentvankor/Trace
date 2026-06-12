#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the TRACE v10 deterministic readout postprocessor: prior-assistant "
            "span recovery followed by conservative typed aggregation over the final "
            "reader-facing prediction view."
        )
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--base_predictions", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--assistant_min_score", type=float, default=3.0)
    parser.add_argument("--method", default="trace_v10_assistant_typed_aggregation")
    return parser.parse_args()


def run(cmd: list[str]) -> None:
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slot_dir = out_dir / "slot_probe"
    slot_dir.mkdir(parents=True, exist_ok=True)

    base_predictions = Path(args.base_predictions)
    assistant_used = out_dir / "predictions_assistant_span_operator_used.jsonl"
    assistant_merged = out_dir / f"predictions_trace_v10_assistant_span_k{args.budget}.jsonl"
    numeric_predictions = slot_dir / f"predictions_numeric_table_k{args.budget}.jsonl"
    arithmetic_predictions = slot_dir / f"predictions_arithmetic_slot_k{args.budget}.jsonl"
    count_predictions = slot_dir / f"predictions_count_slot_k{args.budget}.jsonl"
    duration_predictions = slot_dir / f"predictions_duration_slot_k{args.budget}.jsonl"
    final_predictions = out_dir / f"predictions_{args.method}_k{args.budget}.jsonl"

    run(
        [
            sys.executable,
            "src/run_assistant_span_operator.py",
            "--data",
            args.data,
            "--fallback_predictions",
            str(base_predictions),
            "--output_jsonl",
            str(assistant_used),
            "--only_used",
            "--min_score",
            str(args.assistant_min_score),
        ]
    )
    run(
        [
            sys.executable,
            "src/merge_predictions_by_qid.py",
            "--base",
            str(base_predictions),
            "--override",
            str(assistant_used),
            "--output_jsonl",
            str(assistant_merged),
            "--method",
            "trace_v10_assistant_span",
        ]
    )
    run(
        [
            sys.executable,
            "src/run_multi_session_numeric_table_operator.py",
            "--data",
            args.data,
            "--fallback_predictions",
            str(assistant_merged),
            "--output_jsonl",
            str(numeric_predictions),
        ]
    )
    run(
        [
            sys.executable,
            "src/run_arithmetic_slot_operator.py",
            "--data",
            args.data,
            "--fallback_predictions",
            str(numeric_predictions),
            "--output_jsonl",
            str(arithmetic_predictions),
        ]
    )
    run(
        [
            sys.executable,
            "src/run_count_slot_operator.py",
            "--data",
            args.data,
            "--fallback_predictions",
            str(arithmetic_predictions),
            "--output_jsonl",
            str(count_predictions),
        ]
    )
    run(
        [
            sys.executable,
            "src/run_duration_slot_operator.py",
            "--data",
            args.data,
            "--fallback_predictions",
            str(count_predictions),
            "--output_jsonl",
            str(duration_predictions),
        ]
    )
    run(
        [
            sys.executable,
            "src/apply_multi_session_typed_aggregation_policy.py",
            "--base_predictions",
            str(assistant_merged),
            "--candidate_predictions",
            str(duration_predictions),
            "--output_jsonl",
            str(final_predictions),
            "--method",
            args.method,
        ]
    )
    print(f"[done] final_predictions={final_predictions}", flush=True)


if __name__ == "__main__":
    main()
