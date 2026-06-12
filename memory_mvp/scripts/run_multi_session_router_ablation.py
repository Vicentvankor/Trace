from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


CONFIGS: list[tuple[str, list[str]]] = [
    ("count", ["count"]),
    ("money", ["money"]),
    ("duration", ["duration"]),
    ("argmax", ["argmax"]),
    ("list_select", ["list_select"]),
    ("all", ["count", "money", "duration", "argmax", "list_select"]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-session operator-router ablation and judge all configs.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--report_csv", required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--judge_workers", type=int, default=8)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--judge_retries", type=int, default=8)
    parser.add_argument("--judge_retry_base", type=float, default=2.0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--judge_model", default="deepseek-v4-flash")
    parser.add_argument("--configs", nargs="*", default=[name for name, _ops in CONFIGS])
    return parser.parse_args()


def run(cmd: list[str]) -> None:
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def read_report(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[0] if rows else {}


def count_router_usage(path: Path) -> tuple[int, dict[str, int]]:
    used = 0
    by_op: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("router_operator_used"):
                used += 1
                op = str(row.get("router_operator", "unknown"))
                by_op[op] = by_op.get(op, 0) + 1
    return used, by_op


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    wanted = set(args.configs)
    config_map = dict(CONFIGS)

    report_rows: list[dict[str, Any]] = []
    for name in args.configs:
        if name not in config_map:
            raise ValueError(f"unknown config: {name}")
        ops = config_map[name]
        pred_path = output_root / name / f"predictions_multi_session_operator_router_{name}_k{args.budget}.jsonl"
        judge_dir = output_root / f"{name}_judge"
        judge_report = judge_dir / "report.csv"

        run(
            [
                sys.executable,
                "src/run_multi_session_operator_router.py",
                "--data",
                args.data,
                "--fallback_predictions",
                args.fallback_predictions,
                "--output_jsonl",
                str(pred_path),
                "--budget",
                str(args.budget),
                "--operators",
                *ops,
                "--max_workers",
                str(args.max_workers),
                "--request_retries",
                str(args.request_retries),
                "--request_retry_base",
                str(args.request_retry_base),
                "--model",
                args.model,
            ]
        )
        run(
            [
                sys.executable,
                "src/judge_batch.py",
                "--data",
                args.data,
                "--predictions",
                str(pred_path),
                "--output_dir",
                str(judge_dir),
                "--report_csv",
                str(judge_report),
                "--max_workers",
                str(args.judge_workers),
                "--request_retries",
                str(args.judge_retries),
                "--request_retry_base",
                str(args.judge_retry_base),
                "--model",
                args.judge_model,
            ]
        )
        usage, by_op = count_router_usage(pred_path)
        judged = read_report(judge_report)
        report_rows.append(
            {
                "config": name,
                "operators": "+".join(ops),
                "budget": args.budget,
                "judge_accuracy": judged.get("judge_accuracy", ""),
                "n": judged.get("n", ""),
                "router_used": usage,
                "router_used_by_operator": json.dumps(by_op, sort_keys=True),
                "predictions": str(pred_path),
                "judge_report": str(judge_report),
            }
        )

    report_path = Path(args.report_csv)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "config",
                "operators",
                "budget",
                "judge_accuracy",
                "n",
                "router_used",
                "router_used_by_operator",
                "predictions",
                "judge_report",
            ],
        )
        writer.writeheader()
        writer.writerows(report_rows)
    print(f"[saved] report={report_path} rows={len(report_rows)}")


if __name__ == "__main__":
    main()
