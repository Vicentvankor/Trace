#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def by_qid(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in rows}


def source_id(memory_id: Any) -> str:
    mid = str(memory_id)
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def is_correct(row: dict[str, Any]) -> bool:
    if "judge_correct" in row:
        return float(row.get("judge_correct") or 0.0) >= 0.5
    if "exact_match" in row:
        return float(row.get("exact_match") or 0.0) >= 0.5
    return str(row.get("judge_label", "")).lower() == "correct"


def operation_type(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(which|what)\b", q) and re.search(
        r"\b(most|largest|highest|least|lowest|smallest)\b", q
    ):
        return "argmax"
    if re.search(r"\bhow much\b|\btotal amount\b|\btotal money\b|\bdifference in price\b|\bhow much more\b", q) and re.search(
        r"\b(money|spent|paid|cost|price|earned|raised|donated|dollars?|\$|pay)\b", q
    ):
        return "money"
    if re.search(r"\bhow many\b|\bnumber of\b|\btotal number\b", q):
        if re.search(r"\b(days?|hours?|weeks?|months?|years?)\b", q):
            return "duration_or_count"
        return "count"
    if re.search(r"\bhow long\b|\bdays?\b|\bweeks?\b|\bmonths?\b|\byears?\b|\bhours?\b", q):
        return "duration_or_quantity"
    if re.search(r"\bwhen\b|\bwhat date\b|\bdate\b|\bwhat time\b", q):
        return "date_time"
    if re.search(r"\blist\b|\bwhat are\b|\bwhich\b", q):
        return "list_select"
    return "other"


def failure_type(sample: dict[str, Any], pred: dict[str, Any]) -> str:
    if is_correct(pred):
        return "correct"
    answer_sources = {str(x) for x in (sample.get("meta", {}) or {}).get("answer_session_ids", [])}
    if not answer_sources:
        return "wrong_no_oracle_source"
    selected_sources = {source_id(x) for x in pred.get("selected_memory_ids", [])}
    hit_sources = answer_sources & selected_sources
    if not hit_sources:
        return "retrieval_miss"
    if hit_sources == answer_sources:
        return "reader_or_construction_miss_full_source_hit"
    return "reader_or_construction_miss_partial_source_hit"


def short(text: Any, n: int = 180) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= n:
        return value
    return value[: n - 3].rstrip() + "..."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    parser.add_argument("--max_cases_per_bucket", type=int, default=6)
    args = parser.parse_args()

    samples = by_qid(load_jsonl(args.data))
    preds = by_qid(load_jsonl(args.predictions))
    qids = sorted(set(samples) & set(preds))

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[tuple[str, str], list[tuple[str, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for qid in qids:
        sample = samples[qid]
        if (sample.get("meta", {}) or {}).get("question_type") != "multi-session":
            continue
        pred = preds[qid]
        op = operation_type(str(sample.get("question", "")))
        ft = failure_type(sample, pred)
        counts[op]["total"] += 1
        counts[op][ft] += 1
        if ft != "correct":
            examples[(op, ft)].append((qid, sample, pred))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "operation",
        "n",
        "correct",
        "retrieval_miss",
        "reader_or_construction_miss_full_source_hit",
        "reader_or_construction_miss_partial_source_hit",
        "wrong_no_oracle_source",
        "accuracy",
        "retrieval_miss_rate",
        "full_source_reader_miss_rate",
        "partial_source_reader_miss_rate",
    ]
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for op, c in sorted(counts.items(), key=lambda item: (-item[1]["total"], item[0])):
            n = c["total"]
            writer.writerow(
                {
                    "operation": op,
                    "n": n,
                    "correct": c["correct"],
                    "retrieval_miss": c["retrieval_miss"],
                    "reader_or_construction_miss_full_source_hit": c[
                        "reader_or_construction_miss_full_source_hit"
                    ],
                    "reader_or_construction_miss_partial_source_hit": c[
                        "reader_or_construction_miss_partial_source_hit"
                    ],
                    "wrong_no_oracle_source": c["wrong_no_oracle_source"],
                    "accuracy": round(c["correct"] / n, 4) if n else 0.0,
                    "retrieval_miss_rate": round(c["retrieval_miss"] / n, 4) if n else 0.0,
                    "full_source_reader_miss_rate": round(
                        c["reader_or_construction_miss_full_source_hit"] / n, 4
                    )
                    if n
                    else 0.0,
                    "partial_source_reader_miss_rate": round(
                        c["reader_or_construction_miss_partial_source_hit"] / n, 4
                    )
                    if n
                    else 0.0,
                }
            )

    lines = [
        "# Multi-Session Operation Failure Diagnosis",
        "",
        f"Predictions: `{args.predictions}`",
        "",
        "## Summary",
        "",
        "| Operation | n | Correct | Retrieval Miss | Full-Source Reader Miss | Partial-Source Miss | No Oracle | Acc | Retrieval Miss Rate | Full-Source Miss Rate | Partial-Source Miss Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for op, c in sorted(counts.items(), key=lambda item: (-item[1]["total"], item[0])):
        n = c["total"]
        lines.append(
            f"| {op} | {n} | {c['correct']} | {c['retrieval_miss']} | "
            f"{c['reader_or_construction_miss_full_source_hit']} | "
            f"{c['reader_or_construction_miss_partial_source_hit']} | "
            f"{c['wrong_no_oracle_source']} | {c['correct'] / n:.4f} | {c['retrieval_miss'] / n:.4f} | "
            f"{c['reader_or_construction_miss_full_source_hit'] / n:.4f} | "
            f"{c['reader_or_construction_miss_partial_source_hit'] / n:.4f} |"
        )

    lines.extend(["", "## Representative Wrong Cases", ""])
    for op, c in sorted(counts.items(), key=lambda item: (-item[1]["total"], item[0])):
        for ft in (
            "reader_or_construction_miss_full_source_hit",
            "reader_or_construction_miss_partial_source_hit",
            "retrieval_miss",
            "wrong_no_oracle_source",
        ):
            rows = examples.get((op, ft), [])
            if not rows:
                continue
            lines.extend([f"### {op} / {ft}", "", f"Total: {len(rows)}", ""])
            for qid, sample, pred in rows[: args.max_cases_per_bucket]:
                answer_sources = {str(x) for x in (sample.get("meta", {}) or {}).get("answer_session_ids", [])}
                selected_sources = {source_id(x) for x in pred.get("selected_memory_ids", [])}
                lines.extend(
                    [
                        f"- `{qid}`",
                        f"  - Q: {sample.get('question')}",
                        f"  - Gold: `{sample.get('answer')}`",
                        f"  - Pred: `{short(pred.get('prediction'))}`",
                        f"  - Answer sources: `{', '.join(sorted(answer_sources))}`",
                        f"  - Hit sources: `{', '.join(sorted(answer_sources & selected_sources)) or 'none'}`",
                    ]
                )
            lines.append("")

    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] csv={args.output_csv}")
    print(f"[saved] md={args.output_md}")


if __name__ == "__main__":
    main()
