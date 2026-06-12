#!/usr/bin/env python3
"""Build a compact paper-style main results table from judged prediction files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


QUESTION_TYPES = [
    "knowledge-update",
    "multi-session",
    "single-session-assistant",
    "single-session-preference",
    "single-session-user",
    "temporal-reasoning",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_memory_id(memory_id: object) -> str:
    text = str(memory_id)
    if "__chunk_" in text:
        return text.split("__chunk_", 1)[0]
    return text


def load_answer_sources(path: Path | None) -> dict[str, set[str]]:
    if path is None:
        return {}
    out: dict[str, set[str]] = {}
    for row in load_jsonl(path):
        meta = row.get("meta", {}) or {}
        sources = {normalize_memory_id(x) for x in meta.get("answer_session_ids", [])}
        out[str(row.get("qid", ""))] = sources
    return out


def is_correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    if "exact_match" in row:
        return 1.0 if float(row.get("exact_match") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(path: Path, answer_sources: dict[str, set[str]] | None = None) -> dict[str, Any]:
    rows = load_jsonl(path)
    by_type: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    total_selected = 0
    selected_count = 0
    total_rendered_tokens = 0
    rendered_count = 0
    total_estimated_tokens = 0
    estimated_count = 0
    recall_sum = 0.0
    recall_count = 0
    full_cover_count = 0
    hit_any_count = 0

    for row in rows:
        score = is_correct(row)
        all_scores.append(score)
        qtype = str(row.get("question_type") or row.get("meta", {}).get("question_type") or "unknown")
        by_type[qtype].append(score)
        if row.get("num_selected") not in (None, ""):
            total_selected += int(float(row["num_selected"]))
            selected_count += 1
        if row.get("rendered_memory_tokens") not in (None, ""):
            total_rendered_tokens += int(float(row["rendered_memory_tokens"]))
            rendered_count += 1
        if row.get("estimated_input_tokens") not in (None, ""):
            total_estimated_tokens += int(float(row["estimated_input_tokens"]))
            estimated_count += 1
        gold_sources = (answer_sources or {}).get(str(row.get("qid", "")), set())
        if gold_sources:
            selected = {normalize_memory_id(x) for x in row.get("selected_memory_ids", [])}
            overlap = gold_sources & selected
            recall_sum += len(overlap) / len(gold_sources)
            recall_count += 1
            if overlap:
                hit_any_count += 1
            if gold_sources <= selected:
                full_cover_count += 1

    avg_rendered = total_rendered_tokens / rendered_count if rendered_count else ""
    avg_estimated = total_estimated_tokens / estimated_count if estimated_count else ""
    context_tokens = avg_rendered if avg_rendered != "" else avg_estimated
    overall = mean(all_scores)
    out: dict[str, Any] = {
        "n": len(rows),
        "overall": overall,
        "avg_selected": total_selected / selected_count if selected_count else "",
        "avg_rendered_memory_tokens": avg_rendered,
        "avg_estimated_input_tokens": avg_estimated,
        "avg_context_tokens": context_tokens,
        "per_1k_efficiency": (overall / (float(context_tokens) / 1000.0)) if context_tokens not in ("", 0) else "",
        "evidence_recall": recall_sum / recall_count if recall_count else "",
        "hit_any_source_rate": hit_any_count / recall_count if recall_count else "",
        "full_cover_source_rate": full_cover_count / recall_count if recall_count else "",
    }
    for qtype in QUESTION_TYPES:
        out[qtype] = mean(by_type[qtype])
        out[f"{qtype}_n"] = len(by_type[qtype])
    return out


def parse_entry(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("Entry must use NAME=PATH format.")
    name, path = text.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("Entry name cannot be empty.")
    return name, Path(path.strip())


def fmt(value: Any) -> str:
    if value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", action="append", required=True, type=parse_entry, help="NAME=judged.jsonl")
    parser.add_argument("--data", type=Path, default=None, help="Optional dataset jsonl with answer_session_ids.")
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    args = parser.parse_args()

    answer_sources = load_answer_sources(args.data)
    rows: list[dict[str, Any]] = []
    for name, path in args.entry:
        summary = summarize(path, answer_sources)
        row = {"method": name, "path": str(path), **summary}
        rows.append(row)

    fieldnames = [
        "method",
        "n",
        "overall",
        *QUESTION_TYPES,
        "avg_selected",
        "avg_context_tokens",
        "per_1k_efficiency",
        "evidence_recall",
        "hit_any_source_rate",
        "full_cover_source_rate",
        "avg_rendered_memory_tokens",
        "avg_estimated_input_tokens",
        "path",
    ]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row.get(key, "")) for key in fieldnames})

    lines = [
        "# Main Results Table",
        "",
        "| Method | n | Overall | Ctx Tok. | Eff./1K | Ev. Recall | Knowledge Update | Multi Session | Single Assistant | Single Preference | Single User | Temporal |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["method"]),
                    fmt(row["n"]),
                    fmt(row["overall"]),
                    fmt(row["avg_context_tokens"]),
                    fmt(row["per_1k_efficiency"]),
                    fmt(row["evidence_recall"]),
                    fmt(row["knowledge-update"]),
                    fmt(row["multi-session"]),
                    fmt(row["single-session-assistant"]),
                    fmt(row["single-session-preference"]),
                    fmt(row["single-session-user"]),
                    fmt(row["temporal-reasoning"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- Accuracy is semantic judge accuracy from the provided judged prediction files.",
            "- Ctx Tok. uses rendered memory/evidence tokens when available, otherwise estimated input tokens.",
            "- Eff./1K is accuracy divided by average context tokens in thousands.",
            "- Ev. Recall is mean answer-source recall from dataset `answer_session_ids`.",
        ]
    )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] csv={args.output_csv}")
    print(f"[saved] md={args.output_md}")


if __name__ == "__main__":
    main()
