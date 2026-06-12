from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def parse_triplet(s: str) -> Tuple[float, float, float]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Invalid triplet '{s}'. Expected format: alpha,beta,gamma")
    return float(parts[0]), float(parts[1]), float(parts[2])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--budgets", nargs="+", default=["2", "4"])
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--prompt_mode", default="strict_answer", choices=["baseline", "strict_answer"])
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--thinking", default="disabled", choices=["disabled", "enabled"])
    parser.add_argument(
        "--reasoning_effort",
        default="",
        choices=["", "low", "medium", "high", "max"],
    )
    parser.add_argument("--max_output_tokens", type=int, default=32)
    parser.add_argument("--output_root", default="results/ours_sweep")
    parser.add_argument("--report_csv", default="results/ours_sweep/sweep_report.csv")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["1.0,0.2,0.8", "1.4,0.2,0.4", "1.0,0.5,0.6", "1.0,0.2,1.0"],
        help="List of alpha,beta,gamma",
    )
    return parser.parse_args()


def run_one(
    data: str,
    budgets: List[str],
    output_dir: Path,
    prompt_mode: str,
    max_workers: int,
    request_retries: int,
    request_retry_base: float,
    model: str,
    thinking: str,
    reasoning_effort: str,
    max_output_tokens: int,
    alpha: float,
    beta: float,
    gamma: float,
    use_mock: bool,
) -> Path:
    cmd = [
        sys.executable,
        "src/run_baselines.py",
        "--data",
        data,
        "--methods",
        "ours_min",
        "--budgets",
        *budgets,
        "--output_dir",
        str(output_dir),
        "--prompt_mode",
        prompt_mode,
        "--max_workers",
        str(max_workers),
        "--request_retries",
        str(request_retries),
        "--request_retry_base",
        str(request_retry_base),
        "--model",
        model,
        "--thinking",
        thinking,
        "--max_output_tokens",
        str(max_output_tokens),
        "--ours_alpha",
        str(alpha),
        "--ours_beta",
        str(beta),
        "--ours_gamma",
        str(gamma),
    ]
    if reasoning_effort:
        cmd.extend(["--reasoning_effort", reasoning_effort])
    if use_mock:
        cmd.append("--mock")
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return output_dir / "summary.csv"


def read_summary(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report_csv)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_rows: List[Dict[str, str]] = []
    for i, conf in enumerate(args.configs, start=1):
        alpha, beta, gamma = parse_triplet(conf)
        tag = f"a{alpha}_b{beta}_g{gamma}".replace(".", "p")
        out_dir = output_root / tag
        summary_path = run_one(
            data=args.data,
            budgets=args.budgets,
            output_dir=out_dir,
            prompt_mode=args.prompt_mode,
            max_workers=args.max_workers,
            request_retries=args.request_retries,
            request_retry_base=args.request_retry_base,
            model=args.model,
            thinking=args.thinking,
            reasoning_effort=args.reasoning_effort,
            max_output_tokens=args.max_output_tokens,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            use_mock=args.mock,
        )
        rows = read_summary(summary_path)
        for row in rows:
            row["alpha"] = str(alpha)
            row["beta"] = str(beta)
            row["gamma"] = str(gamma)
            row["config_index"] = str(i)
            report_rows.append(row)

    fieldnames = [
        "config_index",
        "alpha",
        "beta",
        "gamma",
        "method",
        "budget",
        "n",
        "accuracy_em",
        "f1",
        "avg_input_tokens",
        "avg_latency_ms",
        "predictions_file",
            "prompt_mode",
            "model",
        ]
    with report_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)

    print(f"[saved] report={report_path} rows={len(report_rows)}")


if __name__ == "__main__":
    main()
