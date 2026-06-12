from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--report_csv", required=True)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--thinking", default="disabled", choices=["disabled", "enabled"])
    parser.add_argument("--reasoning_effort", default="", choices=["", "low", "medium", "high", "max"])
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--max_output_tokens", type=int, default=80)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args()


def stem_for_prediction(path: Path) -> str:
    name = path.name
    if name.startswith("predictions_"):
        name = name[len("predictions_") :]
    if name.endswith(".jsonl"):
        name = name[: -len(".jsonl")]
    parent = path.parent.name
    if parent and parent != ".":
        name = f"{parent}_{name}"
    return name


def read_summary(path: Path, pred_path: Path, judged_path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    overall = next((r for r in rows if r.get("group") == "overall"), rows[0])
    return {
        "name": stem_for_prediction(pred_path),
        "predictions_file": str(pred_path),
        "judged_file": str(judged_path),
        "summary_file": str(path),
        "n": overall.get("n", ""),
        "judge_accuracy": overall.get("judge_accuracy", ""),
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report_csv)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_rows = []
    for pred in args.predictions:
        pred_path = Path(pred)
        name = stem_for_prediction(pred_path)
        judged_path = output_dir / f"judged_{name}.jsonl"
        summary_path = output_dir / f"judged_{name}_summary.csv"

        cmd = [
            sys.executable,
            "src/judge_predictions.py",
            "--data",
            args.data,
            "--predictions",
            str(pred_path),
            "--output_jsonl",
            str(judged_path),
            "--summary_csv",
            str(summary_path),
            "--model",
            args.model,
            "--thinking",
            args.thinking,
            "--max_workers",
            str(args.max_workers),
            "--request_retries",
            str(args.request_retries),
            "--request_retry_base",
            str(args.request_retry_base),
            "--max_output_tokens",
            str(args.max_output_tokens),
        ]
        if args.reasoning_effort:
            cmd.extend(["--reasoning_effort", args.reasoning_effort])
        if args.limit > 0:
            cmd.extend(["--limit", str(args.limit)])
        if args.mock:
            cmd.append("--mock")

        print("[run]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        report_rows.append(read_summary(summary_path, pred_path, judged_path))

        with report_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "name",
                    "n",
                    "judge_accuracy",
                    "predictions_file",
                    "judged_file",
                    "summary_file",
                ],
            )
            writer.writeheader()
            writer.writerows(report_rows)
        print(f"[saved] partial_report={report_path}", flush=True)

    print(f"[saved] report={report_path} rows={len(report_rows)}")


if __name__ == "__main__":
    main()
