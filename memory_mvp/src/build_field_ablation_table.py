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


DISPLAY_COLUMNS = [
    ("overall", "Overall"),
    ("knowledge-update", "KU"),
    ("multi-session", "MS"),
    ("single-session-assistant", "Assist."),
    ("single-session-preference", "Pref."),
    ("single-session-user", "User"),
    ("temporal-reasoning", "Temp."),
]


def parse_entry(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("Use NAME=PATH.")
    name, path = text.split("=", 1)
    return name.strip(), Path(path.strip())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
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
        out[str(row.get("qid", ""))] = {normalize_memory_id(x) for x in meta.get("answer_session_ids", [])}
    return out


def is_correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    if "exact_match" in row:
        return 1.0 if float(row.get("exact_match") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def question_type(row: dict[str, Any]) -> str:
    return str(row.get("question_type") or row.get("meta", {}).get("question_type") or "unknown")


def summarize(path: Path, answer_sources: dict[str, set[str]] | None = None) -> dict[str, Any]:
    by_type: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    total_context_tokens = 0
    context_count = 0
    recall_sum = 0.0
    recall_count = 0
    for row in load_jsonl(path):
        score = is_correct(row)
        all_scores.append(score)
        by_type[question_type(row)].append(score)
        context_tokens = row.get("rendered_memory_tokens")
        if context_tokens in (None, ""):
            context_tokens = row.get("estimated_input_tokens")
        if context_tokens not in (None, ""):
            total_context_tokens += int(float(context_tokens))
            context_count += 1
        gold_sources = (answer_sources or {}).get(str(row.get("qid", "")), set())
        if gold_sources:
            selected = {normalize_memory_id(x) for x in row.get("selected_memory_ids", [])}
            recall_sum += len(gold_sources & selected) / len(gold_sources)
            recall_count += 1

    out: dict[str, Any] = {
        "n": len(all_scores),
        "overall": sum(all_scores) / len(all_scores) if all_scores else 0.0,
        "avg_context_tokens": total_context_tokens / context_count if context_count else "",
        "per_1k_efficiency": "",
        "evidence_recall": recall_sum / recall_count if recall_count else "",
    }
    if out["avg_context_tokens"] not in ("", 0):
        out["per_1k_efficiency"] = out["overall"] / (float(out["avg_context_tokens"]) / 1000.0)
    for qtype in QUESTION_TYPES:
        values = by_type[qtype]
        out[qtype] = sum(values) / len(values) if values else 0.0
        out[f"{qtype}_n"] = len(values)
    return out


def fmt(value: float) -> str:
    if value == "":
        return ""
    return f"{value:.4f}"


def fmt_delta(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fixed-selection evidence-field ablation table.")
    parser.add_argument("--baseline", required=True, type=parse_entry)
    parser.add_argument("--entry", action="append", required=True, type=parse_entry)
    parser.add_argument("--data", type=Path, default=None, help="Optional dataset jsonl with answer_session_ids.")
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    args = parser.parse_args()

    baseline_name, baseline_path = args.baseline
    answer_sources = load_answer_sources(args.data)
    baseline = summarize(baseline_path, answer_sources)
    rows: list[dict[str, Any]] = [
        {
            "method": baseline_name,
            "path": str(baseline_path),
            **baseline,
            "delta_overall": 0.0,
        }
    ]

    for name, path in args.entry:
        summary = summarize(path, answer_sources)
        row = {
            "method": name,
            "path": str(path),
            **summary,
            "delta_overall": summary["overall"] - baseline["overall"],
        }
        for qtype in QUESTION_TYPES:
            row[f"delta_{qtype}"] = summary[qtype] - baseline[qtype]
        rows.append(row)

    fields = [
        "method",
        "n",
        "overall",
        "delta_overall",
        *QUESTION_TYPES,
        "avg_context_tokens",
        "per_1k_efficiency",
        "evidence_recall",
        "path",
    ]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        fmt(float(row[key]))
                        if key in {"overall", "delta_overall", *QUESTION_TYPES, "avg_context_tokens", "per_1k_efficiency", "evidence_recall"}
                        else row.get(key, "")
                    )
                    for key in fields
                }
            )

    lines = [
        "# Fixed-Selection Evidence Field Ablation",
        "",
        "| Method | Overall | Delta | Ctx Tok. | Eff./1K | Ev. Recall | KU | MS | Assist. | Pref. | User | Temp. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        values = [
            str(row["method"]),
            fmt(float(row["overall"])),
            fmt_delta(float(row["delta_overall"])),
            fmt(row["avg_context_tokens"]),
            fmt(row["per_1k_efficiency"]),
            fmt(row["evidence_recall"]),
        ]
        values.extend(fmt(float(row[key])) for key, _ in DISPLAY_COLUMNS[1:])
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- All rows reuse the selected memory IDs from the no-label RC-TCMC run.",
            "- Ablations change the reader-facing evidence fields and readout prompt, not the source memories.",
            "- Deltas are absolute judge-accuracy differences from the full compiled object.",
            "- Eff./1K is accuracy divided by average context tokens in thousands.",
            "- Ev. Recall is mean answer-source recall from dataset `answer_session_ids`.",
        ]
    )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
