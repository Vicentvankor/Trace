from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run budget curve for memory compiler experiments.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--budgets", nargs="+", default=["1024", "2048", "4096", "8192"])
    parser.add_argument("--output_root", default="results/compiler_budget_curve_s500")
    parser.add_argument("--judge_root", default="results/compiler_budget_curve_s500_judge")
    parser.add_argument("--methods", nargs="+", default=["relevance_topk", "routed_bec", "compiler_v2"])
    parser.add_argument("--max_workers", type=int, default=32)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--max_output_tokens", type=int, default=96)
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def run(cmd: list[str]) -> None:
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_if_missing(path: Path, cmd: list[str], overwrite: bool = False) -> None:
    if path.exists() and not overwrite:
        print(f"[skip] exists={path}", flush=True)
        return
    run(cmd)


def baseline_prediction_path(output_root: Path, method: str, budget: str) -> Path:
    return output_root / method / f"predictions_{method}_k{budget}.jsonl"


def compiler_prediction_path(output_root: Path, budget: str) -> Path:
    return output_root / "compiler" / f"k{budget}" / f"predictions_routed_compiler_count_claim_k{budget}.jsonl"


def compiler_v2_prediction_path(output_root: Path, budget: str) -> Path:
    return (
        output_root
        / "compiler_v2"
        / f"k{budget}"
        / f"predictions_task_conditioned_memory_compiler_versioned_update_k{budget}.jsonl"
    )


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    judge_root = Path(args.judge_root)
    output_root.mkdir(parents=True, exist_ok=True)

    prediction_files: list[Path] = []

    for method in args.methods:
        if method in {"relevance_topk", "routed_bec"}:
            method_dir = output_root / method
            method_dir.mkdir(parents=True, exist_ok=True)
            missing_budgets = [
                budget
                for budget in args.budgets
                if args.overwrite or not baseline_prediction_path(output_root, method, budget).exists()
            ]
            if missing_budgets:
                cmd = [
                    sys.executable,
                    "src/run_baselines.py",
                    "--data",
                    args.data,
                    "--methods",
                    method,
                    "--budgets",
                    *missing_budgets,
                    "--budget_mode",
                    "token",
                    "--output_dir",
                    str(method_dir),
                    "--prompt_mode",
                    "strict_answer",
                    "--max_output_tokens",
                    str(args.max_output_tokens),
                    "--max_workers",
                    str(args.max_workers),
                    "--request_retries",
                    str(args.request_retries),
                    "--request_retry_base",
                    str(args.request_retry_base),
                    "--model",
                    args.model,
                ]
                if method == "routed_bec":
                    cmd.extend(["--composition_mode", "routed_bec"])
                run(cmd)
            else:
                print(f"[skip] all {method} predictions exist", flush=True)

            prediction_files.extend(baseline_prediction_path(output_root, method, budget) for budget in args.budgets)

        elif method == "compiler":
            for budget in args.budgets:
                out_dir = output_root / "compiler" / f"k{budget}"
                pred_path = compiler_prediction_path(output_root, budget)
                base_args: list[str] = []
                routed_bec_path = baseline_prediction_path(output_root, "routed_bec", budget)
                if routed_bec_path.exists():
                    base_args = ["--base_predictions", str(routed_bec_path)]
                run_if_missing(
                    pred_path,
                    [
                        sys.executable,
                        "src/run_routed_compiler.py",
                        "--data",
                        args.data,
                        "--budget",
                        budget,
                        "--output_dir",
                        str(out_dir),
                        *base_args,
                        "--max_workers",
                        str(args.max_workers),
                        "--request_retries",
                        str(args.request_retries),
                        "--request_retry_base",
                        str(args.request_retry_base),
                        "--model",
                        args.model,
                    ],
                    overwrite=args.overwrite,
                )
                prediction_files.append(pred_path)
        elif method == "compiler_v2":
            for budget in args.budgets:
                out_dir = output_root / "compiler_v2" / f"k{budget}"
                pred_path = compiler_v2_prediction_path(output_root, budget)
                base_args: list[str] = []
                routed_bec_path = baseline_prediction_path(output_root, "routed_bec", budget)
                if routed_bec_path.exists():
                    base_args = ["--base_predictions", str(routed_bec_path)]
                run_if_missing(
                    pred_path,
                    [
                        sys.executable,
                        "src/run_routed_compiler.py",
                        "--data",
                        args.data,
                        "--budget",
                        budget,
                        "--output_dir",
                        str(out_dir),
                        *base_args,
                        "--enable_slot_operators",
                        "--enable_versioned_update_route",
                        "--max_workers",
                        str(args.max_workers),
                        "--request_retries",
                        str(args.request_retries),
                        "--request_retry_base",
                        str(args.request_retry_base),
                        "--model",
                        args.model,
                    ],
                    overwrite=args.overwrite,
                )
                prediction_files.append(pred_path)
        else:
            raise ValueError(f"Unsupported method: {method}")

    prediction_files = [p for p in prediction_files if p.exists()]
    if args.judge and prediction_files:
        report_path = judge_root / "report.csv"
        run(
            [
                sys.executable,
                "src/judge_batch.py",
                "--data",
                args.data,
                "--predictions",
                *[str(p) for p in prediction_files],
                "--output_dir",
                str(judge_root),
                "--report_csv",
                str(report_path),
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

    print("[done] prediction_files:")
    for path in prediction_files:
        print(path)


if __name__ == "__main__":
    main()
