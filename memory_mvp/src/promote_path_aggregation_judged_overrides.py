#!/usr/bin/env python3
"""Promote judged path-aggregation overrides into a full prediction artifact."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(
                    f"{path}:{line_no}: {exc.msg}",
                    exc.doc,
                    exc.pos,
                ) from exc
    return rows


def judge_correct(row: dict[str, Any]) -> float:
    try:
        return float(row.get("judge_correct", 0.0))
    except (TypeError, ValueError):
        return 0.0


def context_tokens(row: dict[str, Any]) -> float:
    for key in ("rendered_memory_tokens", "context_tokens", "estimated_input_tokens"):
        value = row.get(key)
        if value not in (None, ""):
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return 0.0


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    groups["overall"] = rows
    for row in rows:
        groups[str(row.get("question_type", "unknown"))].append(row)

    summary: list[dict[str, Any]] = []
    for group, subset in sorted(groups.items(), key=lambda item: (item[0] != "overall", item[0])):
        n = len(subset)
        if not n:
            continue
        summary.append(
            {
                "group": group,
                "n": n,
                "judge_accuracy": round(sum(judge_correct(row) for row in subset) / n, 4),
                "avg_ctx": round(sum(context_tokens(row) for row in subset) / n, 3),
                "preference_candidate_chosen": sum(
                    int(bool(row.get("preference_arbitration_used"))) for row in subset
                ),
                "path_codeword_used": sum(int(bool(row.get("path_aggregation_used"))) for row in subset),
            }
        )
    return summary


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "group",
                "n",
                "judge_accuracy",
                "avg_ctx",
                "preference_candidate_chosen",
                "path_codeword_used",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_comparison(
    path: Path,
    fallback_by_qid: dict[str, dict[str, Any]],
    overrides_by_qid: dict[str, dict[str, Any]],
    merged_rows: list[dict[str, Any]],
) -> None:
    fixes = losses = ties = both_wrong = 0
    details: list[str] = []
    for row in merged_rows:
        qid = str(row.get("qid", ""))
        before = judge_correct(fallback_by_qid[qid])
        after = judge_correct(row)
        if before == 1.0 and after == 1.0:
            ties += 1
        elif before == 0.0 and after == 0.0:
            both_wrong += 1
        elif before == 0.0 and after == 1.0:
            fixes += 1
        elif before == 1.0 and after == 0.0:
            losses += 1
        if qid in overrides_by_qid:
            details.append(
                "| {qid} | {before:.0f} | {after:.0f} | {reason} | {fallback} | {prediction} | {gold} |".format(
                    qid=qid,
                    before=before,
                    after=after,
                    reason=str(row.get("path_aggregation_reason", "")),
                    fallback=str(row.get("path_aggregation_fallback_prediction", fallback_by_qid[qid].get("prediction", ""))),
                    prediction=str(row.get("prediction", "")),
                    gold=str(row.get("gold", "")),
                )
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# TRACE v11.7 Path-Aggregation Promotion",
        "",
        f"Paired semantic replay: fixes={fixes}, losses={losses}, ties={ties}, both_wrong={both_wrong}, overrides={len(overrides_by_qid)}.",
        "",
        "| qid | base | v11.7 | reason | fallback | promoted | gold |",
        "|---|---:|---:|---|---|---|---|",
        *details,
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fallback_judged", required=True, type=Path)
    parser.add_argument("--judged_overrides", required=True, type=Path)
    parser.add_argument("--output_jsonl", required=True, type=Path)
    parser.add_argument("--summary_csv", required=True, type=Path)
    parser.add_argument("--comparison_md", required=True, type=Path)
    args = parser.parse_args()

    fallback_rows = read_jsonl(args.fallback_judged)
    override_rows = read_jsonl(args.judged_overrides)
    fallback_by_qid = {str(row.get("qid", "")): row for row in fallback_rows}
    overrides_by_qid = {str(row.get("qid", "")): row for row in override_rows}
    missing = sorted(qid for qid in overrides_by_qid if qid not in fallback_by_qid)
    if missing:
        raise ValueError(f"override qids missing from fallback: {missing}")

    merged_rows: list[dict[str, Any]] = []
    for base in fallback_rows:
        qid = str(base.get("qid", ""))
        if qid not in overrides_by_qid:
            merged_rows.append(base)
            continue
        override = dict(overrides_by_qid[qid])
        override["path_aggregation_fallback_prediction"] = base.get("prediction")
        override["path_aggregation_base_judge_correct"] = judge_correct(base)
        override["path_aggregation_promoted"] = True
        override["method"] = "trace_v11_7_path_aggregation"
        merged_rows.append(override)

    write_jsonl(args.output_jsonl, merged_rows)
    write_summary(args.summary_csv, summarize(merged_rows))
    write_comparison(args.comparison_md, fallback_by_qid, overrides_by_qid, merged_rows)
    print(f"[saved] merged={args.output_jsonl}")
    print(f"[saved] summary={args.summary_csv}")
    print(f"[saved] comparison={args.comparison_md}")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(1)
