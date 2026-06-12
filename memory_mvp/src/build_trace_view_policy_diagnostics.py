from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build cost and benefit diagnostics for a TRACE rate-distortion view policy."
    )
    parser.add_argument("--rd_view", required=True, type=Path, help="Cached judged RD-view JSONL.")
    parser.add_argument("--trace", required=True, type=Path, help="Single-view TRACE cached judged JSONL.")
    parser.add_argument("--compact", required=True, type=Path, help="Compact/path cached judged JSONL.")
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--trace_name", default="trace")
    parser.add_argument("--compact_name", default="compact")
    parser.add_argument("--rd_name", default="rd_view")
    parser.add_argument("--max_examples", type=int, default=12)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def key(row: dict[str, Any]) -> str:
    return str(row.get("qid") or row.get("id") or row.get("question"))


def as_correct(row: dict[str, Any]) -> bool:
    value = row.get("judge_correct", row.get("exact_match", 0))
    if isinstance(value, bool):
        return value
    try:
        return float(value) >= 0.5
    except Exception:
        return str(value).strip().lower() in {"true", "yes", "correct"}


def rate(row: dict[str, Any]) -> float:
    for field in (
        "trace_rd_selected_rate",
        "rendered_memory_tokens",
        "estimated_input_tokens",
        "input_tokens_est",
        "selected_memory_tokens",
        "selected_tokens",
    ):
        value = row.get(field)
        if value in (None, ""):
            continue
        try:
            return float(value)
        except Exception:
            continue
    return 0.0


def question_group(row: dict[str, Any]) -> str:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    if meta.get("locomo_category") not in (None, ""):
        return str(meta.get("locomo_category"))
    return str(row.get("question_type") or row.get("trace_rd_view_question_type") or "unknown")


def route_group(row: dict[str, Any]) -> str:
    return str(row.get("trace_rd_view_route") or row.get("heuristic_route_label") or "unknown")


def mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize_group(
    name: str,
    rd_rows: list[dict[str, Any]],
    trace_by_key: dict[str, dict[str, Any]],
    compact_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    selected = Counter(str(row.get("trace_rd_selected_view", "unknown")) for row in rd_rows)
    trace_rates: list[float] = []
    compact_rates: list[float] = []
    selected_rates: list[float] = []
    candidate_sum_rates: list[float] = []
    rd_correct = trace_correct = compact_correct = 0
    fix_trace = lose_trace = fix_compact = lose_compact = 0
    for row in rd_rows:
        k = key(row)
        trace = trace_by_key.get(k, {})
        compact = compact_by_key.get(k, {})
        r_ok = as_correct(row)
        t_ok = as_correct(trace)
        c_ok = as_correct(compact)
        rd_correct += int(r_ok)
        trace_correct += int(t_ok)
        compact_correct += int(c_ok)
        fix_trace += int(r_ok and not t_ok)
        lose_trace += int((not r_ok) and t_ok)
        fix_compact += int(r_ok and not c_ok)
        lose_compact += int((not r_ok) and c_ok)
        selected_rates.append(rate(row))
        trace_rates.append(rate(trace))
        compact_rates.append(rate(compact))
        scores = row.get("trace_rd_view_scores") or {}
        if isinstance(scores, dict) and scores:
            candidate_sum_rates.append(
                sum(float((score or {}).get("rate", 0.0)) for score in scores.values() if isinstance(score, dict))
            )

    n = len(rd_rows)
    return {
        "group": name,
        "n": n,
        "rd_accuracy": round(rd_correct / max(1, n), 6),
        "trace_accuracy": round(trace_correct / max(1, n), 6),
        "compact_accuracy": round(compact_correct / max(1, n), 6),
        "rd_minus_trace": round((rd_correct - trace_correct) / max(1, n), 6),
        "rd_minus_compact": round((rd_correct - compact_correct) / max(1, n), 6),
        "selected_view_counts": dict(selected),
        "avg_selected_rate": round(mean(selected_rates), 3),
        "avg_trace_rate": round(mean(trace_rates), 3),
        "avg_compact_rate": round(mean(compact_rates), 3),
        "avg_two_view_candidate_rate": round(mean(candidate_sum_rates), 3),
        "rd_fixes_trace": fix_trace,
        "rd_loses_to_trace": lose_trace,
        "rd_fixes_compact": fix_compact,
        "rd_loses_to_compact": lose_compact,
    }


def main() -> None:
    args = parse_args()
    rd_rows = load_jsonl(args.rd_view)
    trace_by_key = {key(row): row for row in load_jsonl(args.trace)}
    compact_by_key = {key(row): row for row in load_jsonl(args.compact)}

    missing_trace = [key(row) for row in rd_rows if key(row) not in trace_by_key]
    missing_compact = [key(row) for row in rd_rows if key(row) not in compact_by_key]
    if missing_trace or missing_compact:
        raise SystemExit(
            f"Missing candidate rows: trace={len(missing_trace)} compact={len(missing_compact)}"
        )

    groups: dict[str, list[dict[str, Any]]] = {"overall": rd_rows}
    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_route: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rd_rows:
        by_question[question_group(row)].append(row)
        by_route[route_group(row)].append(row)
    for group, rows in sorted(by_question.items()):
        groups[f"question_type:{group}"] = rows
    for group, rows in sorted(by_route.items()):
        groups[f"contract_route:{group}"] = rows

    summary = [
        summarize_group(group, rows, trace_by_key, compact_by_key)
        for group, rows in groups.items()
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "rd_view_policy_diagnostics.csv",
        summary,
        [
            "group",
            "n",
            "rd_accuracy",
            "trace_accuracy",
            "compact_accuracy",
            "rd_minus_trace",
            "rd_minus_compact",
            "selected_view_counts",
            "avg_selected_rate",
            "avg_trace_rate",
            "avg_compact_rate",
            "avg_two_view_candidate_rate",
            "rd_fixes_trace",
            "rd_loses_to_trace",
            "rd_fixes_compact",
            "rd_loses_to_compact",
        ],
    )

    examples: list[dict[str, Any]] = []
    for row in rd_rows:
        k = key(row)
        trace = trace_by_key[k]
        compact = compact_by_key[k]
        r_ok = as_correct(row)
        t_ok = as_correct(trace)
        c_ok = as_correct(compact)
        if (r_ok and (not t_ok or not c_ok)) or ((not r_ok) and (t_ok or c_ok)):
            examples.append(
                {
                    "qid": k,
                    "question_type": question_group(row),
                    "route": route_group(row),
                    "selected_view": row.get("trace_rd_selected_view", ""),
                    "rd_correct": int(r_ok),
                    "trace_correct": int(t_ok),
                    "compact_correct": int(c_ok),
                    "rd_rate": rate(row),
                    "trace_rate": rate(trace),
                    "compact_rate": rate(compact),
                    "question": str(row.get("question", ""))[:220],
                    "rd_prediction": str(row.get("prediction", ""))[:220],
                    "trace_prediction": str(trace.get("prediction", ""))[:220],
                    "compact_prediction": str(compact.get("prediction", ""))[:220],
                }
            )
    write_csv(
        args.output_dir / "rd_view_policy_examples.csv",
        examples[: args.max_examples],
        [
            "qid",
            "question_type",
            "route",
            "selected_view",
            "rd_correct",
            "trace_correct",
            "compact_correct",
            "rd_rate",
            "trace_rate",
            "compact_rate",
            "question",
            "rd_prediction",
            "trace_prediction",
            "compact_prediction",
        ],
    )

    overall = summary[0]
    md = [
        "# TRACE RD-View Diagnostics",
        "",
        f"RD-view accuracy: {overall['rd_accuracy']:.4f}",
        f"Single TRACE accuracy: {overall['trace_accuracy']:.4f}",
        f"Compact/path accuracy: {overall['compact_accuracy']:.4f}",
        f"Selected-view rate: {overall['avg_selected_rate']:.1f}",
        f"Two-view candidate rate: {overall['avg_two_view_candidate_rate']:.1f}",
        f"Selected views: {overall['selected_view_counts']}",
        "",
        "| group | n | RD | TRACE | compact | RD-TRACE | RD-compact | selected rate | fixes TRACE | loses TRACE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        md.append(
            "| {group} | {n} | {rd_accuracy:.4f} | {trace_accuracy:.4f} | {compact_accuracy:.4f} | "
            "{rd_minus_trace:+.4f} | {rd_minus_compact:+.4f} | {avg_selected_rate:.1f} | "
            "{rd_fixes_trace} | {rd_loses_to_trace} |".format(**row)
        )
    (args.output_dir / "rd_view_policy_diagnostics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[diagnostics] wrote {args.output_dir}")


if __name__ == "__main__":
    main()
