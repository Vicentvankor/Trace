from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose the no-label v3 temporal boundary.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--method_judged", required=True)
    parser.add_argument("--label_assisted_judged", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_md", required=True)
    parser.add_argument("--max_cases", type=int, default=8)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in read_jsonl(path)}


def source_id(memory: dict[str, Any] | str) -> str:
    if isinstance(memory, dict):
        if memory.get("source_memory_id"):
            return str(memory["source_memory_id"])
        mid = str(memory.get("id", ""))
    else:
        mid = str(memory)
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def is_correct(row: dict[str, Any]) -> bool:
    return float(row.get("judge_correct") or 0.0) >= 0.5


def normalize(text: object) -> str:
    return " ".join(str(text).lower().split())


def category(question: object) -> str:
    q = normalize(question)
    if re.search(r"\bhow many (days|weeks|months|years)\b|\bsince\b|\bbetween\b|\belapsed\b|\bhow long\b", q):
        return "elapsed_time"
    if re.search(r"\bfirst\b|\bbefore\b|\bafter\b|\bearlier\b|\blater\b|\border\b|\bwhich .* (came|happened|was)\b", q):
        return "event_ordering"
    if re.search(r"\bwhen\b|\bwhat date\b|\bwhich day\b|\bwhat month\b", q):
        return "date_lookup"
    return "other_temporal"


def selected_source_ids(row: dict[str, Any]) -> set[str]:
    raw = row.get("selected_memory_ids") or row.get("composed_memory_ids") or []
    return {source_id(str(mid)) for mid in raw}


def short(text: object, width: int = 220) -> str:
    value = " ".join(str(text).split())
    if len(value) <= width:
        return value
    return value[: width - 3].rstrip() + "..."


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def fmt(value: float) -> str:
    return f"{value:.4f}"


def summarize(rows: list[dict[str, Any]], group: str) -> dict[str, Any]:
    method_scores = [float(r["method_correct"]) for r in rows]
    label_scores = [float(r["label_correct"]) for r in rows]
    wrong = [r for r in rows if not r["method_correct"]]
    return {
        "group": group,
        "n": len(rows),
        "method_acc": mean(method_scores),
        "label_assisted_acc": mean(label_scores),
        "both_correct": sum(1 for r in rows if r["method_correct"] and r["label_correct"]),
        "both_wrong": sum(1 for r in rows if not r["method_correct"] and not r["label_correct"]),
        "method_only": sum(1 for r in rows if r["method_correct"] and not r["label_correct"]),
        "label_only": sum(1 for r in rows if not r["method_correct"] and r["label_correct"]),
        "retrieval_miss": sum(1 for r in wrong if r["failure_mode"] == "retrieval_miss"),
        "evidence_present_readout_miss": sum(
            1 for r in wrong if r["failure_mode"] == "evidence_present_readout_miss"
        ),
        "full_cover_readout_miss": sum(1 for r in wrong if r["failure_mode"] == "full_cover_readout_miss"),
    }


def main() -> None:
    args = parse_args()
    data = read_jsonl_map(Path(args.data))
    method = read_jsonl_map(Path(args.method_judged))
    label = read_jsonl_map(Path(args.label_assisted_judged))

    detail_rows: list[dict[str, Any]] = []
    for qid, sample in data.items():
        qtype = str(sample.get("meta", {}).get("question_type") or sample.get("question_type") or "")
        if qtype != "temporal-reasoning":
            continue
        if qid not in method or qid not in label:
            continue
        method_row = method[qid]
        label_row = label[qid]
        gold_sources = {str(x) for x in sample.get("meta", {}).get("answer_session_ids", [])}
        selected_sources = selected_source_ids(method_row)
        covered = gold_sources & selected_sources
        full_cover = bool(gold_sources) and gold_sources <= selected_sources
        method_correct = is_correct(method_row)
        if method_correct:
            failure_mode = "correct"
        elif not covered:
            failure_mode = "retrieval_miss"
        elif full_cover:
            failure_mode = "full_cover_readout_miss"
        else:
            failure_mode = "evidence_present_readout_miss"
        detail_rows.append(
            {
                "qid": qid,
                "category": category(sample.get("question", "")),
                "method_correct": int(method_correct),
                "label_correct": int(is_correct(label_row)),
                "failure_mode": failure_mode,
                "gold_source_count": len(gold_sources),
                "covered_source_count": len(covered),
                "full_cover": int(full_cover),
                "question": sample.get("question", ""),
                "gold": sample.get("answer", ""),
                "method_prediction": method_row.get("prediction", ""),
                "label_prediction": label_row.get("prediction", ""),
                "method_reason": method_row.get("judge_reason", ""),
                "label_reason": label_row.get("judge_reason", ""),
                "effective_composition_mode": method_row.get("effective_composition_mode", ""),
            }
        )

    summaries = [summarize(detail_rows, "all")]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in detail_rows:
        by_category[str(row["category"])].append(row)
    for cat in sorted(by_category):
        summaries.append(summarize(by_category[cat], cat))

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        fields = list(summaries[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow({key: fmt(value) if isinstance(value, float) else value for key, value in row.items()})

    failure_counts = Counter(str(r["failure_mode"]) for r in detail_rows)
    wrong_full_cover = [r for r in detail_rows if r["failure_mode"] == "full_cover_readout_miss"]
    retrieval_miss = [r for r in detail_rows if r["failure_mode"] == "retrieval_miss"]

    lines = [
        "# No-Label V3 Temporal Boundary",
        "",
        "This analysis covers LongMemEval-S500 heldout temporal-reasoning questions for the deployable no-label v3 row.",
        "It compares no-label v3 with the label-assisted upper bound and separates source-selection misses from readout failures over selected evidence.",
        "",
        "## Summary",
        "",
        "| Group | n | No-label v3 | Label-assisted | Both Correct | Both Wrong | V3 Only | Label Only | Retrieval Miss | Evidence-Present Miss | Full-Cover Miss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["group"]),
                    str(row["n"]),
                    fmt(float(row["method_acc"])),
                    fmt(float(row["label_assisted_acc"])),
                    str(row["both_correct"]),
                    str(row["both_wrong"]),
                    str(row["method_only"]),
                    str(row["label_only"]),
                    str(row["retrieval_miss"]),
                    str(row["evidence_present_readout_miss"]),
                    str(row["full_cover_readout_miss"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- No-label v3 temporal accuracy is {fmt(summaries[0]['method_acc'])}; label-assisted temporal accuracy is {fmt(summaries[0]['label_assisted_acc'])}.",
            f"- Pairwise overlap is dominated by both-wrong cases: {summaries[0]['both_wrong']} of {summaries[0]['n']} temporal examples.",
            f"- Failure modes among no-label v3 temporal examples: {dict(failure_counts)}.",
            "- Because label assistance changes little on this slice, the remaining temporal bottleneck is event-time reasoning/readout rather than route-label inference.",
            "",
            "## Wrong Despite Full Answer-Source Coverage",
            "",
        ]
    )
    for row in wrong_full_cover[: args.max_cases]:
        lines.extend(
            [
                f"### `{row['qid']}`",
                "",
                f"- Category: `{row['category']}`",
                f"- Question: {row['question']}",
                f"- Gold: `{row['gold']}`",
                f"- No-label v3 prediction: `{short(row['method_prediction'])}`",
                f"- Label-assisted prediction: `{short(row['label_prediction'])}`",
                f"- Judge reason: {short(row['method_reason'])}",
                "",
            ]
        )
    lines.extend(["", "## Retrieval Miss Examples", ""])
    for row in retrieval_miss[: args.max_cases]:
        lines.extend(
            [
                f"### `{row['qid']}`",
                "",
                f"- Category: `{row['category']}`",
                f"- Question: {row['question']}",
                f"- Gold: `{row['gold']}`",
                f"- No-label v3 prediction: `{short(row['method_prediction'])}`",
                f"- Covered sources: `{row['covered_source_count']}/{row['gold_source_count']}`",
                "",
            ]
        )

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {out_csv}")
    print(f"[saved] {out_md}")


if __name__ == "__main__":
    main()
