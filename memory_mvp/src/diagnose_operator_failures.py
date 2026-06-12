#!/usr/bin/env python3
"""Diagnose routed memory failures by LongMemEval question type.

The goal is not to produce a final metric, but to separate:

- retrieval miss: selected memories do not include oracle answer sources
- reader/construction miss: oracle answer source is selected but answer is wrong
- unknown/no-oracle: data has no answer_session_ids
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def by_qid(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in rows}


def source_id(memory_id: str) -> str:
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


def short(text: Any, max_chars: int) -> str:
    value = " ".join(str(text).split())
    if len(value) <= max_chars:
        return value
    return value[: max_chars - 3].rstrip() + "..."


def memory_index(sample: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(memory.get("id")): memory for memory in sample.get("memory_bank", [])}


def classify_failure(sample: dict[str, Any], pred: dict[str, Any]) -> tuple[str, bool]:
    if is_correct(pred):
        return "correct", True

    answer_sources = {str(x) for x in (sample.get("meta", {}) or {}).get("answer_session_ids", [])}
    if not answer_sources:
        return "wrong_no_oracle_source", False

    selected_sources = {source_id(str(x)) for x in pred.get("selected_memory_ids", [])}
    has_gold_source = bool(answer_sources & selected_sources)
    if has_gold_source:
        return "reader_or_construction_miss", True
    return "retrieval_miss", False


def selected_memory_lines(
    sample: dict[str, Any],
    pred: dict[str, Any],
    *,
    max_memories: int,
    snippet_chars: int,
) -> list[str]:
    idx = memory_index(sample)
    answer_sources = {str(x) for x in (sample.get("meta", {}) or {}).get("answer_session_ids", [])}
    lines: list[str] = []
    for mid in [str(x) for x in pred.get("selected_memory_ids", [])][:max_memories]:
        memory = idx.get(mid)
        tag = "ANSWER_SOURCE" if source_id(mid) in answer_sources else "selected"
        if not memory:
            lines.append(f"- `{mid}` [{tag}] missing from data")
            continue
        lines.append(
            f"- `{mid}` [{tag}] t={memory.get('time')} tokens={memory.get('tokens')}: "
            f"{short(memory.get('text', ''), snippet_chars)}"
        )
    if len(pred.get("selected_memory_ids", [])) > max_memories:
        lines.append(f"- ... {len(pred.get('selected_memory_ids', [])) - max_memories} more selected memories omitted")
    if not lines:
        lines.append("- no selected memories")
    return lines


def answer_source_lines(sample: dict[str, Any], *, snippet_chars: int) -> list[str]:
    idx = memory_index(sample)
    answer_sources = {str(x) for x in (sample.get("meta", {}) or {}).get("answer_session_ids", [])}
    if not answer_sources:
        return ["- no oracle answer_session_ids"]
    lines: list[str] = []
    for memory in sample.get("memory_bank", []):
        mid = str(memory.get("id"))
        if source_id(mid) in answer_sources:
            lines.append(
                f"- `{mid}` t={memory.get('time')} tokens={memory.get('tokens')}: "
                f"{short(memory.get('text', ''), snippet_chars)}"
            )
    if not lines:
        lines.append(f"- oracle ids not found directly in memory_bank: {', '.join(sorted(answer_sources))}")
    return lines


def render_case(
    qid: str,
    sample: dict[str, Any],
    pred: dict[str, Any],
    failure_type: str,
    *,
    max_memories: int,
    snippet_chars: int,
) -> list[str]:
    meta = sample.get("meta", {}) or {}
    selected_sources = {source_id(str(x)) for x in pred.get("selected_memory_ids", [])}
    answer_sources = {str(x) for x in meta.get("answer_session_ids", [])}
    hit_sources = sorted(answer_sources & selected_sources)
    return [
        f"### `{qid}`",
        "",
        f"- Type: `{meta.get('question_type', pred.get('question_type', 'unknown'))}`",
        f"- Failure: `{failure_type}`",
        f"- Question: {sample.get('question', pred.get('question', ''))}",
        f"- Gold: `{sample.get('answer', pred.get('gold', ''))}`",
        f"- Prediction: `{short(pred.get('prediction', ''), 240)}`",
        f"- Judge: `{pred.get('judge_label', '')}`; reason: {short(pred.get('judge_reason', ''), 320)}",
        f"- Answer source ids: `{', '.join(sorted(answer_sources)) or 'none'}`",
        f"- Hit source ids: `{', '.join(hit_sources) or 'none'}`",
        f"- Effective composition: `{pred.get('effective_composition_mode', '')}`",
        f"- Rendered memory tokens: `{pred.get('rendered_memory_tokens', '')}`; raw selected tokens: `{pred.get('raw_selected_memory_tokens', pred.get('selected_memory_tokens', ''))}`",
        "",
        "**Selected memories**",
        "",
        *selected_memory_lines(sample, pred, max_memories=max_memories, snippet_chars=snippet_chars),
        "",
        "**Oracle answer source memories**",
        "",
        *answer_source_lines(sample, snippet_chars=snippet_chars),
        "",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    parser.add_argument("--max_cases_per_type", type=int, default=4)
    parser.add_argument("--max_memories", type=int, default=8)
    parser.add_argument("--snippet_chars", type=int, default=520)
    args = parser.parse_args()

    samples = by_qid(load_jsonl(args.data))
    preds = by_qid(load_jsonl(args.predictions))
    common_qids = sorted(set(samples) & set(preds))

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    cases: dict[tuple[str, str], list[str]] = defaultdict(list)
    for qid in common_qids:
        sample = samples[qid]
        pred = preds[qid]
        qtype = str((sample.get("meta", {}) or {}).get("question_type", pred.get("question_type", "unknown")))
        failure_type, _has_gold_source = classify_failure(sample, pred)
        counts[qtype][failure_type] += 1
        counts[qtype]["total"] += 1
        if failure_type != "correct":
            cases[(qtype, failure_type)].append(qid)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question_type",
        "n",
        "correct",
        "retrieval_miss",
        "reader_or_construction_miss",
        "wrong_no_oracle_source",
        "accuracy",
        "retrieval_miss_rate",
        "reader_or_construction_miss_rate",
    ]
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for qtype in sorted(counts):
            c = counts[qtype]
            n = c["total"]
            writer.writerow(
                {
                    "question_type": qtype,
                    "n": n,
                    "correct": c["correct"],
                    "retrieval_miss": c["retrieval_miss"],
                    "reader_or_construction_miss": c["reader_or_construction_miss"],
                    "wrong_no_oracle_source": c["wrong_no_oracle_source"],
                    "accuracy": round(c["correct"] / n, 4) if n else 0.0,
                    "retrieval_miss_rate": round(c["retrieval_miss"] / n, 4) if n else 0.0,
                    "reader_or_construction_miss_rate": round(c["reader_or_construction_miss"] / n, 4) if n else 0.0,
                }
            )

    lines: list[str] = [
        "# Operator Failure Diagnosis",
        "",
        f"Data: `{args.data}`",
        f"Predictions: `{args.predictions}`",
        "",
        "Failure taxonomy:",
        "",
        "- `retrieval_miss`: selected memories do not include oracle answer source ids.",
        "- `reader_or_construction_miss`: oracle answer source is selected, but answer is judged wrong.",
        "- `wrong_no_oracle_source`: no oracle `answer_session_ids` are available for this sample.",
        "",
        "## Summary",
        "",
        "| Question Type | n | Correct | Retrieval Miss | Reader/Construction Miss | No Oracle | Acc | Retrieval Miss Rate | Reader/Construction Miss Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for qtype in sorted(counts):
        c = counts[qtype]
        n = c["total"]
        lines.append(
            f"| {qtype} | {n} | {c['correct']} | {c['retrieval_miss']} | {c['reader_or_construction_miss']} | "
            f"{c['wrong_no_oracle_source']} | {c['correct'] / n:.4f} | {c['retrieval_miss'] / n:.4f} | "
            f"{c['reader_or_construction_miss'] / n:.4f} |"
        )

    lines.extend(["", "## Cases", ""])
    for qtype in sorted(counts):
        for failure_type in ("retrieval_miss", "reader_or_construction_miss", "wrong_no_oracle_source"):
            qids = cases.get((qtype, failure_type), [])
            if not qids:
                continue
            lines.extend([f"## {qtype} / {failure_type}", "", f"Total cases: {len(qids)}", ""])
            for qid in qids[: args.max_cases_per_type]:
                lines.extend(
                    render_case(
                        qid,
                        samples[qid],
                        preds[qid],
                        failure_type,
                        max_memories=args.max_memories,
                        snippet_chars=args.snippet_chars,
                    )
                )

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] csv={args.output_csv}")
    print(f"[saved] md={args.output_md}")


if __name__ == "__main__":
    main()
