from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--cases_md", default="")
    parser.add_argument("--max_cases", type=int, default=12)
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def source_id_for_memory(memory: Dict) -> str:
    if memory.get("source_memory_id"):
        return str(memory["source_memory_id"])
    mid = str(memory.get("id", ""))
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def build_data_index(rows: List[Dict]) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for row in rows:
        memory_by_id = {str(m["id"]): m for m in row.get("memory_bank", [])}
        source_by_id = {mid: source_id_for_memory(m) for mid, m in memory_by_id.items()}
        out[str(row["qid"])] = {
            "row": row,
            "memory_by_id": memory_by_id,
            "source_by_id": source_by_id,
            "gold_sources": {str(x) for x in row.get("meta", {}).get("answer_session_ids", [])},
        }
    return out


def is_correct(row: Dict) -> bool:
    return float(row.get("judge_correct", row.get("exact_match", 0.0))) >= 1.0


def summarize_group(rows: List[Dict], name: str) -> Dict[str, object]:
    n = len(rows)
    gold_total = sum(float(r["gold_source_count"]) for r in rows)
    covered_total = sum(float(r["covered_source_count"]) for r in rows)
    return {
        "group": name,
        "n": n,
        "judge_acc": round(sum(float(r["judge_correct"]) for r in rows) / n, 4) if n else 0.0,
        "hit_any_source_rate": round(sum(float(r["hit_any_source"]) for r in rows) / n, 4) if n else 0.0,
        "full_cover_source_rate": round(sum(float(r["full_cover_source"]) for r in rows) / n, 4) if n else 0.0,
        "mean_source_recall": round(sum(float(r["source_recall"]) for r in rows) / n, 4) if n else 0.0,
        "micro_source_recall": round(covered_total / gold_total, 4) if gold_total else 0.0,
        "avg_selected_sources": round(sum(float(r["selected_source_count"]) for r in rows) / n, 2) if n else 0.0,
        "avg_selected_chunks": round(sum(float(r["selected_chunk_count"]) for r in rows) / n, 2) if n else 0.0,
        "avg_selected_memory_tokens": round(sum(float(r["selected_memory_tokens"]) for r in rows) / n, 2) if n else 0.0,
    }


def short(text: object, width: int = 240) -> str:
    s = " ".join(str(text).split())
    if len(s) <= width:
        return s
    return s[: width - 3].rstrip() + "..."


def render_cases(rows: List[Dict], title: str, max_cases: int) -> List[str]:
    lines = [f"## {title}", ""]
    for idx, row in enumerate(rows[:max_cases], start=1):
        lines.extend(
            [
                f"### Case {idx}: `{row['qid']}`",
                "",
                f"- Question: **{row['question']}**",
                f"- Gold: `{row['gold']}`",
                f"- Prediction: `{short(row['prediction'])}`",
                f"- Judge: `{row['judge_label']}`",
                f"- Gold sources: `{', '.join(row['gold_sources'])}`",
                f"- Covered sources: `{', '.join(row['covered_sources'])}`",
                f"- Source recall: `{row['source_recall']}`",
                f"- Selected sources: `{', '.join(row['selected_sources'][:16])}`",
                "",
            ]
        )
    return lines


def main() -> None:
    args = parse_args()
    data = build_data_index(load_jsonl(Path(args.data)))
    preds = load_jsonl(Path(args.predictions))

    detail_rows: List[Dict] = []
    for pred in preds:
        qid = str(pred["qid"])
        if qid not in data:
            continue
        sample = data[qid]
        selected_ids = [str(x) for x in pred.get("selected_memory_ids", [])]
        selected_sources = sorted(
            {
                sample["source_by_id"].get(mid, mid.split("__chunk_", 1)[0] if "__chunk_" in mid else mid)
                for mid in selected_ids
            }
        )
        gold_sources = set(sample["gold_sources"])
        selected_source_set = set(selected_sources)
        covered_sources = sorted(gold_sources & selected_source_set)
        source_recall = len(covered_sources) / len(gold_sources) if gold_sources else 0.0
        detail_rows.append(
            {
                "qid": qid,
                "question": pred.get("question", ""),
                "gold": pred.get("gold", ""),
                "prediction": pred.get("prediction", ""),
                "judge_label": pred.get("judge_label", ""),
                "judge_correct": 1.0 if is_correct(pred) else 0.0,
                "question_type": pred.get("question_type", sample["row"].get("meta", {}).get("question_type", "")),
                "gold_sources": sorted(gold_sources),
                "selected_sources": selected_sources,
                "covered_sources": covered_sources,
                "gold_source_count": len(gold_sources),
                "selected_source_count": len(selected_sources),
                "selected_chunk_count": len(selected_ids),
                "covered_source_count": len(covered_sources),
                "hit_any_source": 1.0 if covered_sources else 0.0,
                "full_cover_source": 1.0 if gold_sources and gold_sources <= selected_source_set else 0.0,
                "source_recall": round(source_recall, 4),
                "selected_memory_tokens": pred.get("selected_memory_tokens", 0),
            }
        )

    correct = [r for r in detail_rows if float(r["judge_correct"]) >= 1.0]
    wrong = [r for r in detail_rows if float(r["judge_correct"]) < 1.0]
    wrong_full_cover = [r for r in wrong if float(r["full_cover_source"]) >= 1.0]
    wrong_hit_none = [r for r in wrong if float(r["hit_any_source"]) < 1.0]

    summaries = [
        summarize_group(detail_rows, "all"),
        summarize_group(correct, "correct"),
        summarize_group(wrong, "wrong"),
        summarize_group(wrong_full_cover, "wrong_full_cover"),
        summarize_group(wrong_hit_none, "wrong_hit_none"),
    ]

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    for row in summaries:
        print(
            f"{row['group']}: n={row['n']} acc={row['judge_acc']} "
            f"hit_any={row['hit_any_source_rate']} full_cover={row['full_cover_source_rate']} "
            f"mean_recall={row['mean_source_recall']}"
        )
    print(f"[saved] {out}")

    if args.cases_md:
        lines = [
            "# Temporal Bottleneck Diagnosis",
            "",
            "This analysis maps selected chunk ids back to source session ids before computing answer-source recall.",
            "",
            "## Summary",
            "",
            "| Group | n | Judge Acc | Hit Any Source | Full Cover Source | Mean Source Recall |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in summaries:
            lines.append(
                f"| {row['group']} | {row['n']} | {row['judge_acc']} | {row['hit_any_source_rate']} | {row['full_cover_source_rate']} | {row['mean_source_recall']} |"
            )
        lines.extend(["", *render_cases(wrong_full_cover, "Wrong Despite Full Answer-Source Coverage", args.max_cases)])
        lines.extend(render_cases(wrong_hit_none, "Wrong With No Answer-Source Hit", args.max_cases))
        md = Path(args.cases_md)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[saved] {md}")


if __name__ == "__main__":
    main()
