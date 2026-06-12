from __future__ import annotations

import argparse
import csv
import json
import re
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
    parser = argparse.ArgumentParser(description="Cached-judge multi-session operator router ablation.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--base_judged", required=True)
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
    parser.add_argument(
        "--judge_mode",
        default="api",
        choices=["api", "mock", "local"],
        help="api uses DeepSeek judge; mock passes --mock to judge_predictions; local uses a no-API substring dev judge.",
    )
    parser.add_argument("--configs", nargs="*", default=[name for name, _ops in CONFIGS])
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in load_jsonl(path)}


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalized(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def is_correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def run(cmd: list[str]) -> None:
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def write_summary(rows: list[dict[str, Any]], path: Path) -> dict[str, Any]:
    scores = [is_correct(row) for row in rows]
    n = len(scores)
    overall = sum(scores) / n if n else 0.0
    by_type: dict[str, list[float]] = {}
    for row, score in zip(rows, scores):
        qtype = str(row.get("question_type") or (row.get("meta") or {}).get("question_type") or "unknown")
        by_type.setdefault(qtype, []).append(score)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "n", "judge_accuracy"])
        writer.writeheader()
        writer.writerow({"metric": "overall", "n": n, "judge_accuracy": f"{overall:.4f}"})
        for qtype in sorted(by_type):
            values = by_type[qtype]
            writer.writerow(
                {
                    "metric": qtype,
                    "n": len(values),
                    "judge_accuracy": f"{sum(values) / len(values):.4f}",
                }
            )
    return {"n": n, "judge_accuracy": f"{overall:.4f}"}


def count_router_usage(rows: list[dict[str, Any]]) -> tuple[int, dict[str, int]]:
    used = 0
    by_op: dict[str, int] = {}
    for row in rows:
        if row.get("router_operator_used"):
            used += 1
            op = str(row.get("router_operator", "unknown"))
            by_op[op] = by_op.get(op, 0) + 1
    return used, by_op


def local_judge_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    judged: list[dict[str, Any]] = []
    for row in rows:
        gold = normalized(row.get("gold"))
        pred = normalized(row.get("prediction"))
        correct = bool(gold and pred and (gold == pred or gold in pred or pred in gold))
        out = dict(row)
        out["judge_label"] = "correct" if correct else "incorrect"
        out["judge_correct"] = 1.0 if correct else 0.0
        out["judge_reason"] = "local substring dev judge"
        judged.append(out)
    return judged


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    config_map = dict(CONFIGS)

    data_rows = load_jsonl(Path(args.data))
    qids = [str(row["qid"]) for row in data_rows]
    base_by_qid = load_map(Path(args.base_judged))
    base_rows = [base_by_qid[qid] for qid in qids if qid in base_by_qid]
    if len(base_rows) != len(qids):
        raise RuntimeError(f"base_judged missing rows: expected={len(qids)} got={len(base_rows)}")

    report_rows: list[dict[str, Any]] = []
    for name in args.configs:
        if name not in config_map:
            raise ValueError(f"unknown config: {name}")
        ops = config_map[name]
        pred_path = output_root / name / f"predictions_multi_session_operator_router_{name}_k{args.budget}.jsonl"
        used_pred_path = output_root / name / f"override_used_multi_session_operator_router_{name}_k{args.budget}.jsonl"
        judged_override_path = output_root / name / f"judged_override_multi_session_operator_router_{name}_k{args.budget}.jsonl"
        composed_path = output_root / name / f"cached_judged_multi_session_operator_router_{name}_k{args.budget}.jsonl"
        summary_path = output_root / name / f"cached_judged_multi_session_operator_router_{name}_k{args.budget}_summary.csv"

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
        pred_rows = load_jsonl(pred_path)
        pred_by_qid = {str(row["qid"]): row for row in pred_rows}
        used_rows = []
        for row in pred_rows:
            qid = str(row["qid"])
            base = base_by_qid.get(qid, {})
            if row.get("router_operator_used") and normalized(row.get("prediction")) != normalized(base.get("prediction")):
                used_rows.append(row)
        write_jsonl(used_rows, used_pred_path)
        print(f"[cached-judge] config={name} changed_rows={len(used_rows)} path={used_pred_path}", flush=True)

        if used_rows and args.judge_mode == "local":
            write_jsonl(local_judge_rows(used_rows), judged_override_path)
            override_by_qid = load_map(judged_override_path)
        elif used_rows:
            judge_cmd = [
                sys.executable,
                "src/judge_predictions.py",
                "--data",
                args.data,
                "--predictions",
                str(used_pred_path),
                "--output_jsonl",
                str(judged_override_path),
                "--summary_csv",
                str(judged_override_path.with_name(judged_override_path.stem + "_summary.csv")),
                "--model",
                args.judge_model,
                "--max_workers",
                str(args.judge_workers),
                "--request_retries",
                str(args.judge_retries),
                "--request_retry_base",
                str(args.judge_retry_base),
            ]
            if args.judge_mode == "mock":
                judge_cmd.append("--mock")
            run(
                judge_cmd
            )
            override_by_qid = load_map(judged_override_path)
        else:
            write_jsonl([], judged_override_path)
            override_by_qid = {}

        composed_rows: list[dict[str, Any]] = []
        replaced = 0
        for qid in qids:
            if qid in override_by_qid:
                row = dict(override_by_qid[qid])
                row["cached_policy_replaced"] = True
                replaced += 1
            else:
                row = dict(base_by_qid[qid])
                row["cached_policy_replaced"] = False
                if qid in pred_by_qid:
                    row["router_operator"] = pred_by_qid[qid].get("router_operator")
                    row["router_operator_enabled"] = pred_by_qid[qid].get("router_operator_enabled")
                    row["router_operator_used"] = False
            row["method"] = f"multi_session_operator_router_{name}"
            composed_rows.append(row)

        write_jsonl(composed_rows, composed_path)
        summary = write_summary(composed_rows, summary_path)
        usage, by_op = count_router_usage(pred_rows)
        report_rows.append(
            {
                "config": name,
                "operators": "+".join(ops),
                "budget": args.budget,
                "judge_accuracy": summary["judge_accuracy"],
                "n": summary["n"],
                "changed_rows_judged": len(used_rows),
                "cached_replaced": replaced,
                "router_used": usage,
                "router_used_by_operator": json.dumps(by_op, sort_keys=True),
                "predictions": str(pred_path),
                "cached_judged": str(composed_path),
                "summary": str(summary_path),
            }
        )
        print(
            f"[done] config={name} acc={summary['judge_accuracy']} n={summary['n']} "
            f"changed={len(used_rows)} replaced={replaced}",
            flush=True,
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
                "changed_rows_judged",
                "cached_replaced",
                "router_used",
                "router_used_by_operator",
                "predictions",
                "cached_judged",
                "summary",
            ],
        )
        writer.writeheader()
        writer.writerows(report_rows)
    print(f"[saved] report={report_path} rows={len(report_rows)}")


if __name__ == "__main__":
    main()
