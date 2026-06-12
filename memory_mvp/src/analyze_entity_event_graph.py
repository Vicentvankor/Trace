from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_loader import Sample, load_dataset
from src.entity_event_graph import (
    compile_entity_event_chain,
    content_tokens,
    select_event_graph_nodes,
    source_id,
)


LOCOMO_CATEGORY_NAMES = {
    "1": "single_hop",
    "2": "temporal",
    "3": "multi_hop",
    "4": "open_domain",
    "5": "adversarial_or_abstention",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose a lightweight entity-event graph compiler.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", default="", help="Optional judged prediction jsonl for correctness slices.")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_md", required=True)
    parser.add_argument("--examples_md", default="")
    parser.add_argument("--budget", type=int, default=1200)
    parser.add_argument("--min_score", type=float, default=1.0)
    parser.add_argument("--max_examples", type=int, default=8)
    return parser.parse_args()


def load_jsonl_map(path: str) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def selected_source_ids_from_prediction(row: dict[str, Any] | None) -> set[str]:
    if not row:
        return set()
    ids = row.get("composed_memory_ids") or row.get("selected_memory_ids") or []
    return {source_id(x) for x in ids}


def gold_source_ids(sample: Sample) -> set[str]:
    return {str(x) for x in sample.meta.get("answer_session_ids", [])}


def locomo_group(sample: Sample) -> str:
    category = str(sample.meta.get("locomo_category", ""))
    if category in LOCOMO_CATEGORY_NAMES:
        return f"locomo_{LOCOMO_CATEGORY_NAMES[category]}"
    return str(sample.meta.get("question_type", "unknown"))


def is_correct(row: dict[str, Any] | None) -> bool | None:
    if not row:
        return None
    if "judge_correct" in row:
        return float(row.get("judge_correct") or 0.0) >= 0.5
    label = str(row.get("judge_label", "")).lower()
    if label:
        return label == "correct"
    return None


def answer_value_hit(sample: Sample, text: str) -> bool:
    answer = str(sample.answer).strip().lower()
    if not answer or answer == "insufficient":
        return False
    compact_text = " ".join(text.lower().split())
    if answer in compact_text:
        return True
    ans_tokens = content_tokens(answer)
    if not ans_tokens:
        return False
    text_tokens = content_tokens(compact_text)
    return len(ans_tokens & text_tokens) / max(1, len(ans_tokens)) >= 0.8


def summarize(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)
    out: list[dict[str, Any]] = []
    for group, items in sorted(grouped.items()):
        n = len(items)
        out.append(
            {
                "group": group,
                "n": n,
                "graph_hit_any_source": sum(int(r["graph_hit_any_source"]) for r in items) / n,
                "graph_full_source_recall": sum(int(r["graph_full_source_recall"]) for r in items) / n,
                "graph_mean_source_recall": sum(float(r["graph_source_recall"]) for r in items) / n,
                "fallback_hit_any_source": sum(int(r["fallback_hit_any_source"]) for r in items) / n,
                "fallback_full_source_recall": sum(int(r["fallback_full_source_recall"]) for r in items) / n,
                "fallback_mean_source_recall": sum(float(r["fallback_source_recall"]) for r in items) / n,
                "graph_answer_value_hit": sum(int(r["graph_answer_value_hit"]) for r in items) / n,
                "avg_graph_nodes": sum(int(r["graph_nodes"]) for r in items) / n,
                "avg_graph_tokens": sum(int(r["graph_tokens"]) for r in items) / n,
                "prediction_accuracy": (
                    sum(float(r["prediction_correct"]) for r in items if r["prediction_correct"] != "")
                    / max(1, sum(1 for r in items if r["prediction_correct"] != ""))
                ),
            }
        )
    return out


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    predictions = load_jsonl_map(args.predictions)
    details: list[dict[str, Any]] = []
    examples: list[tuple[Sample, str, dict[str, Any]]] = []

    for sample in samples:
        if str(sample.meta.get("benchmark", "")) != "locomo":
            continue
        gold_sources = gold_source_ids(sample)
        if not gold_sources:
            continue
        pred = predictions.get(sample.qid)
        fallback_sources = selected_source_ids_from_prediction(pred)
        graph_nodes = select_event_graph_nodes(sample, budget=args.budget, min_score=args.min_score)
        graph_sources = {node.source_id for node in graph_nodes}
        graph_text = "\n".join(node.text for node in graph_nodes)

        source_denom = max(1, len(gold_sources))
        graph_source_recall = len(gold_sources & graph_sources) / source_denom
        fallback_source_recall = len(gold_sources & fallback_sources) / source_denom
        pred_correct = is_correct(pred)
        detail = {
            "qid": sample.qid,
            "group": locomo_group(sample),
            "question": sample.question,
            "answer": sample.answer,
            "gold_sources": "|".join(sorted(gold_sources)),
            "graph_sources": "|".join(sorted(graph_sources)),
            "fallback_sources": "|".join(sorted(fallback_sources)),
            "graph_hit_any_source": bool(gold_sources & graph_sources),
            "graph_full_source_recall": gold_sources <= graph_sources,
            "graph_source_recall": graph_source_recall,
            "fallback_hit_any_source": bool(gold_sources & fallback_sources),
            "fallback_full_source_recall": gold_sources <= fallback_sources,
            "fallback_source_recall": fallback_source_recall,
            "graph_answer_value_hit": answer_value_hit(sample, graph_text),
            "graph_nodes": len(graph_nodes),
            "graph_tokens": sum(max(1, node.tokens) for node in graph_nodes),
            "prediction_correct": "" if pred_correct is None else float(pred_correct),
        }
        details.append(detail)
        if (
            len(examples) < args.max_examples
            and detail["graph_hit_any_source"]
            and not detail["fallback_hit_any_source"]
        ):
            examples.append((sample, compile_entity_event_chain(sample, args.budget, args.min_score), detail))

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output_csv).open("w", encoding="utf-8", newline="") as f:
        fieldnames = list(details[0].keys()) if details else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(details)

    overall = summarize(details, "group")
    lines = [
        "# Entity-Event Graph Coverage Diagnostic",
        "",
        f"- Data: `{args.data}`",
        f"- Predictions: `{args.predictions or 'none'}`",
        f"- Budget: `{args.budget}` graph tokens",
        f"- Min score: `{args.min_score}`",
        f"- Samples with gold sources: `{len(details)}`",
        "",
        "## By LoCoMo Category",
        "",
        "| Group | n | Graph hit any | Graph full recall | Graph mean recall | Fallback hit any | Fallback full recall | Fallback mean recall | Graph answer hit | Avg graph nodes | Avg graph tokens | Pred acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in overall:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["group"]),
                    str(row["n"]),
                    fmt(row["graph_hit_any_source"]),
                    fmt(row["graph_full_source_recall"]),
                    fmt(row["graph_mean_source_recall"]),
                    fmt(row["fallback_hit_any_source"]),
                    fmt(row["fallback_full_source_recall"]),
                    fmt(row["fallback_mean_source_recall"]),
                    fmt(row["graph_answer_value_hit"]),
                    fmt(row["avg_graph_nodes"]),
                    fmt(row["avg_graph_tokens"]),
                    fmt(row["prediction_accuracy"]),
                ]
            )
            + " |"
        )
    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    if args.examples_md:
        ex_lines = ["# Entity-Event Graph Examples", ""]
        for idx, (sample, chain, detail) in enumerate(examples, start=1):
            ex_lines.extend(
                [
                    f"## Example {idx}: `{sample.qid}`",
                    "",
                    f"- Group: `{detail['group']}`",
                    f"- Question: **{sample.question}**",
                    f"- Gold: `{sample.answer}`",
                    f"- Gold sources: `{detail['gold_sources']}`",
                    f"- Graph sources: `{detail['graph_sources']}`",
                    f"- Fallback sources: `{detail['fallback_sources']}`",
                    "",
                    "```text",
                    chain[:5000],
                    "```",
                    "",
                ]
            )
        Path(args.examples_md).write_text("\n".join(ex_lines), encoding="utf-8")

    print(f"[saved] csv={args.output_csv} rows={len(details)}")
    print(f"[saved] md={args.output_md}")
    if args.examples_md:
        print(f"[saved] examples={args.examples_md} examples={len(examples)}")


if __name__ == "__main__":
    main()
