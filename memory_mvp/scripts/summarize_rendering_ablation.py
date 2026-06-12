from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare compiled evidence with same-selection raw rendering.")
    parser.add_argument("--compiled_judged", required=True)
    parser.add_argument("--raw_judged", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_md", required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("qid", ""))
            if qid:
                rows[qid] = row
    return rows


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def correct(row: Dict[str, Any]) -> float:
    return float(row.get("judge_correct", row.get("exact_match", 0.0)) or 0.0)


def token_value(row: Dict[str, Any], key: str) -> float:
    try:
        return float(row.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def summarize_group(qids: list[str], compiled: Dict[str, Dict], raw: Dict[str, Dict], group: str) -> Dict[str, Any]:
    compiled_acc = mean(correct(compiled[qid]) for qid in qids)
    raw_acc = mean(correct(raw[qid]) for qid in qids)
    compiled_only = sum(1 for qid in qids if correct(compiled[qid]) == 1.0 and correct(raw[qid]) == 0.0)
    raw_only = sum(1 for qid in qids if correct(compiled[qid]) == 0.0 and correct(raw[qid]) == 1.0)
    both_correct = sum(1 for qid in qids if correct(compiled[qid]) == 1.0 and correct(raw[qid]) == 1.0)
    both_wrong = sum(1 for qid in qids if correct(compiled[qid]) == 0.0 and correct(raw[qid]) == 0.0)
    return {
        "group": group,
        "n": len(qids),
        "compiled_acc": round(compiled_acc, 4),
        "raw_same_selection_acc": round(raw_acc, 4),
        "delta_compiled_minus_raw": round(compiled_acc - raw_acc, 4),
        "compiled_only": compiled_only,
        "raw_only": raw_only,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "compiled_avg_rendered_tokens": round(
            mean(token_value(compiled[qid], "rendered_memory_tokens") for qid in qids), 2
        ),
        "raw_avg_rendered_tokens": round(mean(token_value(raw[qid], "rendered_memory_tokens") for qid in qids), 2),
        "compiled_avg_input_tokens": round(mean(token_value(compiled[qid], "estimated_input_tokens") for qid in qids), 2),
        "raw_avg_input_tokens": round(mean(token_value(raw[qid], "estimated_input_tokens") for qid in qids), 2),
    }


def write_csv(path: Path, rows: list[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "group",
        "n",
        "compiled_acc",
        "raw_same_selection_acc",
        "delta_compiled_minus_raw",
        "compiled_only",
        "raw_only",
        "both_correct",
        "both_wrong",
        "compiled_avg_rendered_tokens",
        "raw_avg_rendered_tokens",
        "compiled_avg_input_tokens",
        "raw_avg_input_tokens",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: list[Dict[str, Any]], examples: list[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "group",
        "n",
        "compiled_acc",
        "raw_same_selection_acc",
        "delta_compiled_minus_raw",
        "compiled_only",
        "raw_only",
        "compiled_avg_rendered_tokens",
        "raw_avg_rendered_tokens",
    ]
    lines = ["# Same-Selection Rendering Ablation", ""]
    lines.append(
        "This controls the selected memory IDs and changes only the reader-facing rendering: "
        "compiled evidence object vs raw chronological memory list."
    )
    lines.append("")
    lines.append("| " + " | ".join(fields) + " |")
    lines.append("| " + " | ".join(["---"] * len(fields)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row[field]) for field in fields) + " |")
    if examples:
        lines.extend(["", "## Compiled-only Examples", ""])
        for row in examples[:5]:
            lines.append(f"- `{row['qid']}` ({row['question_type']}): compiled=`{row['compiled_prediction']}`; raw=`{row['raw_prediction']}`; gold=`{row['gold']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    compiled = load_jsonl(Path(args.compiled_judged))
    raw = load_jsonl(Path(args.raw_judged))
    qids = sorted(set(compiled) & set(raw))
    if not qids:
        raise SystemExit("No overlapping qids.")

    rows = [summarize_group(qids, compiled, raw, "overall")]
    by_type: dict[str, list[str]] = defaultdict(list)
    for qid in qids:
        typ = str(compiled[qid].get("question_type") or raw[qid].get("question_type") or "unknown")
        by_type[typ].append(qid)
    for typ in sorted(by_type):
        rows.append(summarize_group(by_type[typ], compiled, raw, typ))

    buckets = Counter()
    examples: list[Dict[str, Any]] = []
    for qid in qids:
        c = correct(compiled[qid])
        r = correct(raw[qid])
        if c == 1.0 and r == 1.0:
            buckets["both_correct"] += 1
        elif c == 1.0 and r == 0.0:
            buckets["compiled_only"] += 1
            examples.append(
                {
                    "qid": qid,
                    "question_type": compiled[qid].get("question_type") or raw[qid].get("question_type", "unknown"),
                    "gold": compiled[qid].get("gold", ""),
                    "compiled_prediction": compiled[qid].get("prediction", ""),
                    "raw_prediction": raw[qid].get("prediction", ""),
                }
            )
        elif c == 0.0 and r == 1.0:
            buckets["raw_only"] += 1
        else:
            buckets["both_wrong"] += 1

    write_csv(Path(args.output_csv), rows)
    write_md(Path(args.output_md), rows, examples)
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")
    print(dict(buckets))
    for row in rows:
        print(
            f"{row['group']:28s} n={row['n']:3d} compiled={row['compiled_acc']:.4f} "
            f"raw={row['raw_same_selection_acc']:.4f} delta={row['delta_compiled_minus_raw']:+.4f}"
        )


if __name__ == "__main__":
    main()
