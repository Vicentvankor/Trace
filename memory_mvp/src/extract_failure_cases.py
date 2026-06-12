from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--ours_k4", required=True)
    parser.add_argument("--relevance_k32", required=True)
    parser.add_argument("--ours_k32", required=True)
    parser.add_argument("--output_md", required=True)
    parser.add_argument("--max_cases", type=int, default=5)
    parser.add_argument("--snippet_chars", type=int, default=700)
    return parser.parse_args()


def load_jsonl_map(path: Path) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            out[str(row["qid"])] = row
    return out


def load_data(path: Path) -> Dict[str, Dict]:
    rows = load_jsonl_map(path)
    for row in rows.values():
        row["_memory_by_id"] = {str(m["id"]): m for m in row.get("memory_bank", [])}
    return rows


def is_correct(row: Dict) -> bool:
    return float(row.get("judge_correct", 0.0)) >= 1.0


def short(text: object, width: int) -> str:
    s = " ".join(str(text).split())
    if len(s) <= width:
        return s
    return s[: width - 3].rstrip() + "..."


def render_prediction_block(title: str, row: Dict) -> List[str]:
    return [
        f"**{title}**",
        "",
        f"- Prediction: `{short(row.get('prediction', ''), 220)}`",
        f"- Judge: `{row.get('judge_label', 'unknown')}`",
        f"- Reason: {short(row.get('judge_reason', ''), 260)}",
        f"- Selected IDs: `{', '.join(str(x) for x in row.get('selected_memory_ids', []))}`",
        "",
    ]


def render_selected_memories(sample: Dict, selected_ids: List[str], snippet_chars: int) -> List[str]:
    memory_by_id = sample.get("_memory_by_id", {})
    answer_ids = {str(x) for x in sample.get("meta", {}).get("answer_session_ids", [])}
    lines = []
    for mid in selected_ids:
        m = memory_by_id.get(str(mid))
        if not m:
            continue
        marker = "ANSWER_EVIDENCE" if str(mid) in answer_ids else "selected"
        lines.extend(
            [
                f"- `{mid}` ({marker}, time={m.get('time')}, tokens={m.get('tokens')})",
                f"  - {short(m.get('text', ''), snippet_chars)}",
            ]
        )
    if not lines:
        lines.append("- No selected memories found in data file.")
    return lines


def render_case(
    idx: int,
    qid: str,
    sample: Dict,
    ours4: Dict,
    other: Dict,
    other_name: str,
    snippet_chars: int,
) -> List[str]:
    answer_ids = [str(x) for x in sample.get("meta", {}).get("answer_session_ids", [])]
    ours_ids = [str(x) for x in ours4.get("selected_memory_ids", [])]
    other_ids = [str(x) for x in other.get("selected_memory_ids", [])]
    extra_ids = [x for x in other_ids if x not in set(ours_ids)]

    lines = [
        f"### Case {idx}: `{qid}`",
        "",
        f"- Question: **{sample.get('question', '')}**",
        f"- Gold: `{sample.get('answer', '')}`",
        f"- Question type: `{sample.get('meta', {}).get('question_type', 'unknown')}`",
        f"- Answer session IDs: `{', '.join(answer_ids)}`",
        "",
    ]
    lines.extend(render_prediction_block("Ours-Coverage@4", ours4))
    lines.extend(render_prediction_block(other_name, other))
    lines.extend(
        [
            "**Ours-Coverage@4 Selected Memories**",
            "",
            *render_selected_memories(sample, ours_ids, snippet_chars),
            "",
            f"**Additional Memories in {other_name}**",
            "",
            *render_selected_memories(sample, extra_ids[:8], snippet_chars),
            "",
        ]
    )
    return lines


def main() -> None:
    args = parse_args()
    data = load_data(Path(args.data))
    ours4 = load_jsonl_map(Path(args.ours_k4))
    rel32 = load_jsonl_map(Path(args.relevance_k32))
    ours32 = load_jsonl_map(Path(args.ours_k32))

    case_a = [
        qid
        for qid, row in ours4.items()
        if is_correct(row) and qid in rel32 and not is_correct(rel32[qid])
    ]
    case_b = [
        qid
        for qid, row in ours4.items()
        if is_correct(row) and qid in ours32 and not is_correct(ours32[qid])
    ]

    lines = [
        "# Failure Case Analysis",
        "",
        "## Contrast A: Ours-Coverage@4 correct, Relevance@32 wrong",
        "",
        f"Found {len(case_a)} cases.",
        "",
    ]
    for i, qid in enumerate(case_a[: args.max_cases], start=1):
        lines.extend(render_case(i, qid, data[qid], ours4[qid], rel32[qid], "Relevance@32", args.snippet_chars))

    lines.extend(
        [
            "## Contrast B: Ours-Coverage@4 correct, Ours-Coverage@32 wrong",
            "",
            f"Found {len(case_b)} cases.",
            "",
        ]
    )
    for i, qid in enumerate(case_b[: args.max_cases], start=1):
        lines.extend(render_case(i, qid, data[qid], ours4[qid], ours32[qid], "Ours-Coverage@32", args.snippet_chars))

    out = Path(args.output_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {out}")
    print(f"contrast_a={len(case_a)} contrast_b={len(case_b)}")
    print("A qids:", ", ".join(case_a[: args.max_cases]))
    print("B qids:", ", ".join(case_b[: args.max_cases]))


if __name__ == "__main__":
    main()
