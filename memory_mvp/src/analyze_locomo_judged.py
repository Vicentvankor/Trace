from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


LOC0MO_CATEGORY_NAMES = {
    "1": "single-hop",
    "2": "temporal",
    "3": "multi-hop",
    "4": "open-domain",
}


def parse_entry(entry: str) -> tuple[str, Path]:
    if "=" not in entry:
        path = Path(entry)
        return path.stem, path
    name, path = entry.split("=", 1)
    return name, Path(path)


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_categories(data_path: Path) -> dict[str, str]:
    categories: dict[str, str] = {}
    for row in read_jsonl(data_path):
        qid = str(row.get("qid", ""))
        meta = row.get("meta", {}) or {}
        category = str(meta.get("locomo_category", "unknown"))
        categories[qid] = category
    return categories


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize_by_category(name: str, rows: list[dict], categories: dict[str, str]) -> list[dict]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        qid = str(row.get("qid", ""))
        category = categories.get(qid, "unknown")
        grouped[category].append(float(row.get("judge_correct", 0.0) or 0.0))

    out = []
    for category in sorted(grouped, key=lambda x: (x == "unknown", x)):
        values = grouped[category]
        out.append(
            {
                "method": name,
                "locomo_category": category,
                "category_name": LOC0MO_CATEGORY_NAMES.get(category, "unknown"),
                "n": len(values),
                "judge_accuracy": f"{mean(values):.4f}",
            }
        )
    out.append(
        {
            "method": name,
            "locomo_category": "all",
            "category_name": "all",
            "n": len(rows),
            "judge_accuracy": f"{mean([float(r.get('judge_correct', 0.0) or 0.0) for r in rows]):.4f}",
        }
    )
    return out


def overlap_rows(named_rows: dict[str, list[dict]]) -> list[dict]:
    if len(named_rows) < 2:
        return []
    names = list(named_rows)
    correctness = {
        name: {str(row.get("qid", "")): float(row.get("judge_correct", 0.0) or 0.0) for row in rows}
        for name, rows in named_rows.items()
    }
    qids = sorted(set.intersection(*(set(v) for v in correctness.values())))
    out = []
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            both_correct = sum(1 for qid in qids if correctness[left][qid] >= 0.5 and correctness[right][qid] >= 0.5)
            left_only = sum(1 for qid in qids if correctness[left][qid] >= 0.5 and correctness[right][qid] < 0.5)
            right_only = sum(1 for qid in qids if correctness[left][qid] < 0.5 and correctness[right][qid] >= 0.5)
            both_wrong = sum(1 for qid in qids if correctness[left][qid] < 0.5 and correctness[right][qid] < 0.5)
            out.append(
                {
                    "left": left,
                    "right": right,
                    "n": len(qids),
                    "both_correct": both_correct,
                    "left_only_correct": left_only,
                    "right_only_correct": right_only,
                    "both_wrong": both_wrong,
                }
            )
    return out


def write_markdown(path: Path, summary_rows: list[dict], overlap: list[dict]) -> None:
    lines = [
        "# LoCoMo Judge Analysis",
        "",
        "## By Category",
        "",
        "| Method | Category | Name | n | Judge Accuracy |",
        "|---|---:|---|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {row['locomo_category']} | {row['category_name']} | {row['n']} | {row['judge_accuracy']} |"
        )
    if overlap:
        lines.extend(
            [
                "",
                "## Pairwise Overlap",
                "",
                "| Left | Right | n | Both Correct | Left Only | Right Only | Both Wrong |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in overlap:
            lines.append(
                f"| {row['left']} | {row['right']} | {row['n']} | {row['both_correct']} | "
                f"{row['left_only_correct']} | {row['right_only_correct']} | {row['both_wrong']} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze judged LoCoMo predictions by category.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--entry", nargs="+", required=True, help="Format: name=judged.jsonl")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_md", required=True)
    args = parser.parse_args()

    categories = load_categories(Path(args.data))
    named_rows = {name: read_jsonl(path) for name, path in (parse_entry(entry) for entry in args.entry)}

    summary_rows: list[dict] = []
    for name, rows in named_rows.items():
        summary_rows.extend(summarize_by_category(name, rows, categories))

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "locomo_category", "category_name", "n", "judge_accuracy"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    overlap = overlap_rows(named_rows)
    write_markdown(Path(args.output_md), summary_rows, overlap)

    print(f"[saved] {output_csv}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
