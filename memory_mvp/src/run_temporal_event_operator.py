from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run temporal event-source discovery plus deterministic comparator.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument(
        "--fact_scope",
        default="all_memory",
        choices=["all_memory", "selected", "gold_sources"],
        help="Memory scope used to extract temporal facts before the comparator runs.",
    )
    parser.add_argument(
        "--fact_predictions",
        default="",
        help="Optional prediction file that supplies selected_memory_ids when --fact_scope=selected. Defaults to --fallback_predictions.",
    )
    parser.add_argument(
        "--relations",
        nargs="+",
        default=[
            "duration_days",
            "duration_weeks",
            "duration_months",
            "relative_days_ago",
            "relative_weeks_ago",
            "relative_months_ago",
            "which_first",
            "which_recent",
            "ordering",
        ],
        choices=[
            "duration_days",
            "duration_weeks",
            "duration_months",
            "relative_days_ago",
            "relative_weeks_ago",
            "relative_months_ago",
            "which_first",
            "which_recent",
            "ordering",
        ],
    )
    parser.add_argument("--facts_jsonl", default="")
    parser.add_argument("--summary_csv", default="")
    parser.add_argument("--cases_md", default="")
    return parser.parse_args()


def run(cmd: list[str]) -> None:
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    facts_path = Path(args.facts_jsonl) if args.facts_jsonl else out_dir / "all_memory_temporal_facts.jsonl"
    fact_summary = Path(args.summary_csv) if args.summary_csv else out_dir / "all_memory_temporal_fact_summary.csv"
    fact_cases = Path(args.cases_md) if args.cases_md else out_dir / "all_memory_temporal_fact_cases.md"
    predictions_path = out_dir / f"predictions_temporal_event_operator_top{args.topk}.jsonl"

    if args.facts_jsonl and facts_path.exists():
        print(f"[cache] temporal facts={facts_path}", flush=True)
    else:
        run(
            [
                sys.executable,
                "src/extract_temporal_facts.py",
                "--data",
                args.data,
                "--scope",
                args.fact_scope,
                "--facts_jsonl",
                str(facts_path),
                "--summary_csv",
                str(fact_summary),
                "--cases_md",
                str(fact_cases),
            ]
            + (
                [
                    "--predictions",
                    args.fact_predictions or args.fallback_predictions,
                ]
                if args.fact_scope == "selected"
                else []
            )
        )

    run(
        [
            sys.executable,
            "src/run_temporal_comparator.py",
            "--data",
            args.data,
            "--facts_jsonl",
            str(facts_path),
            "--fallback_predictions",
            args.fallback_predictions,
            "--output_jsonl",
            str(predictions_path),
            "--topk",
            str(args.topk),
            "--relations",
            *args.relations,
        ]
    )

    print(f"[saved] facts={facts_path}")
    print(f"[saved] predictions={predictions_path}")


if __name__ == "__main__":
    main()
