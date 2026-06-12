from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.selectors import _explicit_old_version_record, _relevance_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--versioned_predictions", required=True)
    parser.add_argument("--baseline_predictions", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_md", required=True)
    parser.add_argument("--max_cases", type=int, default=8)
    return parser.parse_args()


def load_jsonl_map(path: Path) -> Dict[str, Dict]:
    rows: Dict[str, Dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row["qid"])] = row
    return rows


def source_id(memory_id: str) -> str:
    if "__chunk_" in memory_id:
        return memory_id.split("__chunk_", 1)[0]
    return memory_id


def short(text: object, width: int = 260) -> str:
    s = " ".join(str(text).split())
    if len(s) <= width:
        return s
    return s[: width - 3].rstrip() + "..."


def is_correct(row: Dict) -> bool:
    return float(row.get("judge_correct", 0.0)) >= 1.0


def extract_gold_value(answer: object) -> str:
    text = str(answer)
    text = re.sub(r"\([^)]*\)", "", text)
    return " ".join(text.split()).strip(" .")


def contains_answer_value(text: str, answer: object) -> bool:
    norm_text = " ".join(text.lower().split())
    gold = extract_gold_value(answer).lower()
    if gold and gold in norm_text:
        return True
    aliases = re.findall(r"\b\d{1,2}:\d{2}\b|\b\d+(?:\.\d+)?\b", str(answer))
    return any(alias.lower() in norm_text for alias in aliases)


def version_records(memory_bank: List[Dict]) -> List[Tuple[str, str, str, int]]:
    out: List[Tuple[str, str, str, int]] = []
    for m in memory_bank:
        record = _explicit_old_version_record(str(m.get("text", "")))
        if record is None:
            continue
        attr, value = record
        out.append((str(m.get("id", "")), attr, value, int(m.get("time", 0))))
    return out


def selected_memories(sample: Dict, row: Dict) -> List[Dict]:
    selected_ids = {str(x) for x in row.get("selected_memory_ids", [])}
    return [m for m in sample.get("memory_bank", []) if str(m.get("id", "")) in selected_ids]


def best_relevant_memories(sample: Dict, topn: int = 5) -> List[Dict]:
    question = str(sample.get("question", ""))
    ranked = sorted(
        sample.get("memory_bank", []),
        key=lambda m: (_relevance_score(question, str(m.get("text", ""))), int(m.get("time", 0))),
        reverse=True,
    )
    return ranked[:topn]


def row_for_qid(qid: str, sample: Dict, versioned: Dict, baseline: Dict) -> Dict[str, object]:
    vrow = versioned[qid]
    brow = baseline[qid]
    answer_sources = {str(x) for x in sample.get("meta", {}).get("answer_session_ids", [])}
    selected = selected_memories(sample, vrow)
    selected_sources = {source_id(str(m.get("id", ""))) for m in selected}
    records = version_records(sample.get("memory_bank", []))
    selected_text = "\n".join(str(m.get("text", "")) for m in selected)
    answer_source_hit = bool(answer_sources & selected_sources)
    answer_value_hit = contains_answer_value(selected_text, sample.get("answer", ""))
    outcome = "both_wrong"
    if is_correct(vrow) and is_correct(brow):
        outcome = "both_correct"
    elif is_correct(vrow) and not is_correct(brow):
        outcome = "versioned_wins"
    elif is_correct(brow) and not is_correct(vrow):
        outcome = "baseline_wins"
    return {
        "qid": qid,
        "outcome": outcome,
        "question": sample.get("question", ""),
        "gold": sample.get("answer", ""),
        "versioned_prediction": vrow.get("prediction", ""),
        "baseline_prediction": brow.get("prediction", ""),
        "versioned_correct": int(is_correct(vrow)),
        "baseline_correct": int(is_correct(brow)),
        "answer_source_hit": int(answer_source_hit),
        "answer_value_hit_in_selected": int(answer_value_hit),
        "num_old_version_records": len(records),
        "old_values": " | ".join(value for _mid, _attr, value, _time in records[:8]),
        "attributes": " | ".join(attr for _mid, attr, _value, _time in records[:3]),
        "selected_memory_tokens": vrow.get("selected_memory_tokens", ""),
        "num_selected": vrow.get("num_selected", ""),
        "judge_reason": vrow.get("judge_reason", ""),
    }


def render_case(title: str, qid: str, sample: Dict, versioned: Dict, baseline: Dict) -> List[str]:
    vrow = versioned[qid]
    brow = baseline[qid]
    records = version_records(sample.get("memory_bank", []))
    answer_sources = {str(x) for x in sample.get("meta", {}).get("answer_session_ids", [])}
    selected = selected_memories(sample, vrow)
    relevant = best_relevant_memories(sample)
    lines = [
        f"### {title}: `{qid}`",
        "",
        f"- Question: {sample.get('question', '')}",
        f"- Gold: `{sample.get('answer', '')}`",
        f"- Answer sources: `{', '.join(sorted(answer_sources))}`",
        f"- Versioned prediction: `{short(vrow.get('prediction', ''), 180)}`",
        f"- Versioned judge: `{vrow.get('judge_label', '')}` {short(vrow.get('judge_reason', ''), 280)}",
        f"- Baseline prediction: `{short(brow.get('prediction', ''), 180)}`",
        f"- Baseline judge: `{brow.get('judge_label', '')}` {short(brow.get('judge_reason', ''), 280)}",
        "",
        "**Old Version Records**",
        "",
    ]
    for mid, attr, value, time in records[:8]:
        lines.append(f"- `{mid}` time={time}: attr=`{short(attr, 120)}` old_value=`{short(value, 120)}`")
    if not records:
        lines.append("- None")
    lines.extend(["", "**Selected Answer/High-Relevance Evidence**", ""])
    shown = 0
    for m in selected:
        mid = str(m.get("id", ""))
        text = str(m.get("text", ""))
        if source_id(mid) in answer_sources or contains_answer_value(text, sample.get("answer", "")):
            shown += 1
            lines.append(f"- `{mid}` time={m.get('time')} tokens={m.get('tokens')}: {short(text, 520)}")
    if shown == 0:
        lines.append("- No selected answer-source/value evidence found.")
    lines.extend(["", "**Top Relevant Memories by Lexical Score**", ""])
    for m in relevant:
        mid = str(m.get("id", ""))
        marker = "ANSWER" if source_id(mid) in answer_sources else "candidate"
        score = _relevance_score(str(sample.get("question", "")), str(m.get("text", "")))
        lines.append(f"- `{mid}` {marker} time={m.get('time')} rel={score:.4f}: {short(m.get('text', ''), 420)}")
    lines.append("")
    return lines


def main() -> None:
    args = parse_args()
    data = load_jsonl_map(Path(args.data))
    versioned = load_jsonl_map(Path(args.versioned_predictions))
    baseline = load_jsonl_map(Path(args.baseline_predictions))
    qids = [qid for qid in versioned if qid in baseline and qid in data]

    rows = [row_for_qid(qid, data[qid], versioned, baseline) for qid in qids]
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    versioned_wins = [r["qid"] for r in rows if r["outcome"] == "versioned_wins"]
    baseline_wins = [r["qid"] for r in rows if r["outcome"] == "baseline_wins"]
    both_wrong = [r["qid"] for r in rows if r["outcome"] == "both_wrong"]
    lines = [
        "# Versioned Update Diagnostic",
        "",
        f"- Compared samples: `{len(qids)}`",
        f"- versioned wins: `{len(versioned_wins)}`",
        f"- baseline wins: `{len(baseline_wins)}`",
        f"- both wrong: `{len(both_wrong)}`",
        "",
        "## Aggregate Diagnostics",
        "",
    ]
    for subset_name, subset in [
        ("all", rows),
        ("versioned_wins", [r for r in rows if r["outcome"] == "versioned_wins"]),
        ("baseline_wins", [r for r in rows if r["outcome"] == "baseline_wins"]),
        ("both_wrong", [r for r in rows if r["outcome"] == "both_wrong"]),
    ]:
        if not subset:
            continue
        src_hit = sum(int(r["answer_source_hit"]) for r in subset) / len(subset)
        val_hit = sum(int(r["answer_value_hit_in_selected"]) for r in subset) / len(subset)
        avg_tokens = sum(float(r["selected_memory_tokens"] or 0) for r in subset) / len(subset)
        lines.append(
            f"- `{subset_name}` n={len(subset)} answer_source_hit={src_hit:.4f} "
            f"answer_value_hit={val_hit:.4f} avg_selected_tokens={avg_tokens:.1f}"
        )
    lines.extend(["", "## Versioned Wins", ""])
    for i, qid in enumerate(versioned_wins[: args.max_cases], start=1):
        lines.extend(render_case(f"Versioned Win {i}", qid, data[qid], versioned, baseline))
    lines.extend(["", "## Baseline Wins", ""])
    for i, qid in enumerate(baseline_wins[: args.max_cases], start=1):
        lines.extend(render_case(f"Baseline Win {i}", qid, data[qid], versioned, baseline))
    lines.extend(["", "## Both Wrong", ""])
    for i, qid in enumerate(both_wrong[: args.max_cases], start=1):
        lines.extend(render_case(f"Both Wrong {i}", qid, data[qid], versioned, baseline))

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {out_csv}")
    print(f"[saved] {out_md}")
    print(f"compared={len(qids)} versioned_wins={len(versioned_wins)} baseline_wins={len(baseline_wins)} both_wrong={len(both_wrong)}")


if __name__ == "__main__":
    main()
