from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build current_best budget curve from compiler_v2 + conservative MS router.")
    parser.add_argument("--full_data", required=True)
    parser.add_argument("--multi_session_data", required=True)
    parser.add_argument("--compiler_root", required=True)
    parser.add_argument("--compiler_judge_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--report_csv", required=True)
    parser.add_argument("--budgets", nargs="+", default=["1024", "2048", "4096", "8192"])
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--judge_workers", type=int, default=8)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--judge_retries", type=int, default=8)
    parser.add_argument("--judge_retry_base", type=float, default=2.0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--judge_model", default="deepseek-v4-flash")
    return parser.parse_args()


def run(cmd: list[str]) -> None:
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def load_summary(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    key = "metric" if rows and "metric" in rows[0] else "group"
    return {str(row.get(key, "")): row for row in rows}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    args = parse_args()
    compiler_root = Path(args.compiler_root)
    compiler_judge_root = Path(args.compiler_judge_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    report_rows: list[dict[str, Any]] = []

    for budget in args.budgets:
        base_pred = (
            compiler_root
            / "compiler_v2"
            / f"k{budget}"
            / f"predictions_task_conditioned_memory_compiler_versioned_update_k{budget}.jsonl"
        )
        base_judged = compiler_judge_root / f"judged_k{budget}_task_conditioned_memory_compiler_versioned_update_k{budget}.jsonl"
        if not base_pred.exists() or not base_judged.exists():
            raise FileNotFoundError(f"missing compiler_v2 files for budget={budget}: {base_pred} / {base_judged}")

        router_dir = output_root / f"k{budget}" / "ms_router"
        router_report = router_dir / "router_cached_ablation_report.csv"
        run(
            [
                sys.executable,
                "scripts/run_multi_session_router_cached_ablation.py",
                "--data",
                args.multi_session_data,
                "--base_judged",
                str(base_judged),
                "--fallback_predictions",
                str(base_pred),
                "--output_root",
                str(router_dir),
                "--report_csv",
                str(router_report),
                "--budget",
                str(budget),
                "--max_workers",
                str(args.max_workers),
                "--judge_workers",
                str(args.judge_workers),
                "--request_retries",
                str(args.request_retries),
                "--request_retry_base",
                str(args.request_retry_base),
                "--judge_retries",
                str(args.judge_retries),
                "--judge_retry_base",
                str(args.judge_retry_base),
                "--judge_mode",
                "api",
                "--model",
                args.model,
                "--judge_model",
                args.judge_model,
                "--configs",
                "all",
            ]
        )

        override_judged = router_dir / "all" / f"judged_override_multi_session_operator_router_all_k{budget}.jsonl"
        override_predictions = router_dir / "all" / f"override_used_multi_session_operator_router_all_k{budget}.jsonl"
        composed_dir = output_root / f"k{budget}"
        composed_judged = composed_dir / f"cached_judged_current_best_k{budget}.jsonl"
        composed_summary = composed_dir / f"cached_judged_current_best_k{budget}_summary.csv"
        run(
            [
                sys.executable,
                "src/compose_cached_judged_policy.py",
                "--base_judged",
                str(base_judged),
                "--override_judged",
                str(override_judged),
                "--override_predictions",
                str(override_predictions),
                "--output_jsonl",
                str(composed_judged),
                "--summary_csv",
                str(composed_summary),
                "--method",
                "current_best",
            ]
        )
        summary = load_summary(composed_summary)
        router_rows = load_jsonl(override_predictions)
        report_rows.append(
            {
                "budget": budget,
                "n": summary.get("overall", {}).get("n", ""),
                "overall": summary.get("overall", {}).get("judge_accuracy", ""),
                "knowledge_update": summary.get("knowledge-update", {}).get("judge_accuracy", ""),
                "multi_session": summary.get("multi-session", {}).get("judge_accuracy", ""),
                "router_changed_rows": len(router_rows),
                "cached_judged": str(composed_judged),
                "summary": str(composed_summary),
                "router_report": str(router_report),
            }
        )

    report_path = Path(args.report_csv)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "budget",
                "n",
                "overall",
                "knowledge_update",
                "multi_session",
                "router_changed_rows",
                "cached_judged",
                "summary",
                "router_report",
            ],
        )
        writer.writeheader()
        writer.writerows(report_rows)
    print(f"[saved] {report_path}")


if __name__ == "__main__":
    main()
