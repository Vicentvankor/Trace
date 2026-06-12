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
    "locomo-qa",
]

LOCOMO_CATEGORIES = {
    "1": "locomo_single_hop",
    "2": "locomo_temporal",
    "3": "locomo_multi_hop",
    "4": "locomo_open_domain",
}


def parse_entry(text: str) -> dict[str, str]:
    # Format: dataset,method,budget,path
    parts = text.split(",", 3)
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("Entry must be DATASET,METHOD,BUDGET,PATH")
    dataset, method, budget, path = [part.strip() for part in parts]
    if not dataset or not method or not budget or not path:
        raise argparse.ArgumentTypeError("Entry fields cannot be empty")
    return {"dataset": dataset, "method": method, "budget": budget, "path": path}


def parse_data_map(text: str) -> tuple[str, str]:
    # Format: dataset=path
    if "=" not in text:
        raise argparse.ArgumentTypeError("Data mapping must be DATASET=PATH")
    dataset, path = [part.strip() for part in text.split("=", 1)]
    if not dataset or not path:
        raise argparse.ArgumentTypeError("Data mapping fields cannot be empty")
    return dataset, path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_meta_by_qid(path: Path) -> dict[str, dict[str, Any]]:
    meta_by_qid: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        qid = str(row.get("qid", ""))
        if not qid:
            continue
        meta = dict(row.get("meta", {}) or {})
        for key in ("question_type", "locomo_category"):
            if row.get(key) not in (None, "") and key not in meta:
                meta[key] = row[key]
        meta_by_qid[qid] = meta
    return meta_by_qid


def is_correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    if "exact_match" in row:
        return 1.0 if float(row.get("exact_match") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(entry: dict[str, str], meta_by_qid: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = load_jsonl(Path(entry["path"]))
    scores: list[float] = []
    by_qtype: dict[str, list[float]] = defaultdict(list)
    by_lc: dict[str, list[float]] = defaultdict(list)

    avg_fields = ["num_selected", "rendered_memory_tokens", "estimated_input_tokens"]
    field_values: dict[str, list[float]] = {field: [] for field in avg_fields}
    override_used = 0

    for row in rows:
        score = is_correct(row)
        scores.append(score)
        joined_meta = (meta_by_qid or {}).get(str(row.get("qid", "")), {})
        qtype = str(
            row.get("question_type")
            or row.get("meta", {}).get("question_type")
            or joined_meta.get("question_type")
            or ""
        )
        if qtype:
            by_qtype[qtype].append(score)
        lc = str(
            row.get("locomo_category")
            or row.get("meta", {}).get("locomo_category")
            or joined_meta.get("locomo_category")
            or ""
        )
        if lc:
            by_lc[lc].append(score)
        for field in avg_fields:
            if row.get(field) not in (None, ""):
                field_values[field].append(float(row[field]))
        info = row.get("relative_time_info")
        if isinstance(info, dict) and info.get("operator_used"):
            override_used += 1

    out: dict[str, Any] = {
        **entry,
        "n": len(rows),
        "overall": mean(scores),
        "relative_time_used": override_used,
    }
    for qtype in QUESTION_TYPES:
        out[qtype] = mean(by_qtype[qtype])
        out[f"{qtype}_n"] = len(by_qtype[qtype])
    for key, name in LOCOMO_CATEGORIES.items():
        out[name] = mean(by_lc[key])
        out[f"{name}_n"] = len(by_lc[key])
    for field, values in field_values.items():
        out[f"avg_{field}"] = mean(values)
    return out


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "dataset",
        "method",
        "budget",
        "n",
        "overall",
        "knowledge-update",
        "multi-session",
        "temporal-reasoning",
        "locomo_single_hop",
        "locomo_temporal",
        "locomo_multi_hop",
        "locomo_open_domain",
        "relative_time_used",
        "avg_num_selected",
        "avg_rendered_memory_tokens",
        "avg_estimated_input_tokens",
        "path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: fmt(row.get(field, "")) for field in fields})


def write_md(rows: list[dict[str, Any]], path: Path, title: str) -> None:
    lines = [
        f"# {title}",
        "",
        "| Dataset | Method | Budget | n | Overall | KU | MS | Temporal | LoCoMo Single | LoCoMo Temporal | LoCoMo Multi | LoCoMo Open | RT Used | Avg Input Tokens |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["dataset"]),
                    str(row["method"]),
                    str(row["budget"]),
                    fmt(row["n"]),
                    fmt(row["overall"]),
                    fmt(row["knowledge-update"]),
                    fmt(row["multi-session"]),
                    fmt(row["temporal-reasoning"]),
                    fmt(row["locomo_single_hop"]),
                    fmt(row["locomo_temporal"]),
                    fmt(row["locomo_multi_hop"]),
                    fmt(row["locomo_open_domain"]),
                    fmt(row["relative_time_used"]),
                    fmt(row["avg_estimated_input_tokens"]),
                ]
            )
            + " |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plot(rows: list[dict[str, Any]], path: Path) -> None:
    if not path:
        return
    import matplotlib.pyplot as plt

    by_dataset: dict[str, dict[str, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        try:
            budget = int(row["budget"])
        except ValueError:
            continue
        by_dataset[str(row["dataset"])][str(row["method"])].append((budget, float(row["overall"])))

    num = len(by_dataset)
    fig, axes = plt.subplots(1, num, figsize=(6.0 * num, 4.2), squeeze=False)
    for ax, (dataset, methods) in zip(axes[0], by_dataset.items()):
        for method, pairs in sorted(methods.items()):
            pairs = sorted(pairs)
            ax.plot([p[0] for p in pairs], [p[1] for p in pairs], marker="o", linewidth=2, label=method)
        ax.set_title(dataset)
        ax.set_xlabel("Token budget")
        ax.set_ylabel("Judge accuracy")
        ax.grid(True, alpha=0.25)
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", action="append", required=True, type=parse_entry)
    parser.add_argument("--data", action="append", default=[], type=parse_data_map)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    parser.add_argument("--output_png", type=Path, default=None)
    parser.add_argument("--title", default="Experiment Table")
    args = parser.parse_args()

    data_maps = {dataset: load_meta_by_qid(Path(path)) for dataset, path in args.data}
    rows = [summarize(entry, data_maps.get(entry["dataset"])) for entry in args.entry]
    rows.sort(key=lambda r: (str(r["dataset"]), int(r["budget"]) if str(r["budget"]).isdigit() else 10**9, str(r["method"])))
    write_csv(rows, args.output_csv)
    write_md(rows, args.output_md, args.title)
    if args.output_png:
        write_plot(rows, args.output_png)
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")
    if args.output_png:
        print(f"[saved] {args.output_png}")


if __name__ == "__main__":
    main()
