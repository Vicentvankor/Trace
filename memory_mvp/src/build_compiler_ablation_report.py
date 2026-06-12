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


def correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    if "exact_match" in row:
        return 1.0 if float(row.get("exact_match") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def summarize(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    by_type: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    for row in rows:
        score = correct(row)
        all_scores.append(score)
        qtype = str(row.get("question_type") or row.get("meta", {}).get("question_type") or "unknown")
        by_type[qtype].append(score)

    out: dict[str, Any] = {
        "n": len(rows),
        "overall": sum(all_scores) / len(all_scores) if all_scores else 0.0,
    }
    for qtype in QUESTION_TYPES:
        values = by_type[qtype]
        out[qtype] = sum(values) / len(values) if values else 0.0
        out[f"{qtype}_n"] = len(values)
    return out


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def fmt_delta(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build staged compiler ablation report.")
    parser.add_argument("--entry", action="append", required=True, type=parse_entry)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    prev: dict[str, Any] | None = None
    for idx, (name, path) in enumerate(args.entry):
        summary = summarize(path)
        row: dict[str, Any] = {"stage": idx, "method": name, "path": str(path), **summary}
        row["delta_overall"] = 0.0 if prev is None else row["overall"] - float(prev["overall"])
        for qtype in QUESTION_TYPES:
            row[f"delta_{qtype}"] = 0.0 if prev is None else row[qtype] - float(prev[qtype])
        rows.append(row)
        prev = row

    fields = [
        "stage",
        "method",
        "n",
        "overall",
        "delta_overall",
        *QUESTION_TYPES,
        "path",
    ]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row.get(key, "")) for key in fields})

    lines = [
        "# Compiler Ablation Report",
        "",
        "| Stage | Method | Overall | Delta | Knowledge Update | Multi Session | Preference | Temporal |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["stage"]),
                    str(row["method"]),
                    fmt(row["overall"]),
                    fmt_delta(float(row["delta_overall"])),
                    fmt(row["knowledge-update"]),
                    fmt(row["multi-session"]),
                    fmt(row["single-session-preference"]),
                    fmt(row["temporal-reasoning"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- Each row adds one task-conditioned compiler branch on top of the previous row.",
            "- Delta is absolute judge-accuracy change from the previous stage.",
            "- The table is intended for internal model development and paper ablation planning.",
        ]
    )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
