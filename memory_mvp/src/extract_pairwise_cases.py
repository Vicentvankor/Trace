from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--a_name", default="Method A")
    parser.add_argument("--b_name", default="Method B")
    parser.add_argument("--output_md", required=True)
    parser.add_argument("--question_type", default="")
    parser.add_argument("--max_cases", type=int, default=8)
    parser.add_argument("--snippet_chars", type=int, default=700)
    parser.add_argument("--include_both_wrong", action="store_true")
    parser.add_argument("--include_both_correct", action="store_true")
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


def selected_ids(row: Dict) -> List[str]:
    return [str(x) for x in row.get("selected_memory_ids", [])]


def render_prediction(name: str, row: Dict) -> List[str]:
    return [
        f"**{name}**",
        "",
        f"- Prediction: `{short(row.get('prediction', ''), 260)}`",
        f"- Judge: `{row.get('judge_label', 'unknown')}`",
        f"- Reason: {short(row.get('judge_reason', ''), 320)}",
        f"- Composition: `{row.get('effective_composition_mode', row.get('composition_mode', 'unknown'))}`",
        f"- Selected tokens: `{row.get('selected_memory_tokens', 'unknown')}`",
        "",
    ]


def render_memories(sample: Dict, ids: Iterable[str], snippet_chars: int) -> List[str]:
    memory_by_id = sample.get("_memory_by_id", {})
    answer_ids = {str(x) for x in sample.get("meta", {}).get("answer_session_ids", [])}
    lines: List[str] = []
    for mid in ids:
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
    a_row: Dict,
    b_row: Dict,
    a_name: str,
    b_name: str,
    snippet_chars: int,
) -> List[str]:
    a_ids = selected_ids(a_row)
    b_ids = selected_ids(b_row)
    shared = [mid for mid in a_ids if mid in set(b_ids)]
    only_a = [mid for mid in a_ids if mid not in set(b_ids)]
    only_b = [mid for mid in b_ids if mid not in set(a_ids)]

    lines = [
        f"### Case {idx}: `{qid}`",
        "",
        f"- Question: **{sample.get('question', '')}**",
        f"- Gold: `{sample.get('answer', '')}`",
        f"- Question type: `{sample.get('meta', {}).get('question_type', 'unknown')}`",
        f"- Answer session IDs: `{', '.join(str(x) for x in sample.get('meta', {}).get('answer_session_ids', []))}`",
        "",
    ]
    lines.extend(render_prediction(a_name, a_row))
    lines.extend(render_prediction(b_name, b_row))
    lines.extend(
        [
            f"**Shared Selected Memories ({len(shared)})**",
            "",
            *render_memories(sample, shared[:8], snippet_chars),
            "",
            f"**Only in {a_name} ({len(only_a)})**",
            "",
            *render_memories(sample, only_a[:8], snippet_chars),
            "",
            f"**Only in {b_name} ({len(only_b)})**",
            "",
            *render_memories(sample, only_b[:8], snippet_chars),
            "",
        ]
    )
    return lines


def main() -> None:
    args = parse_args()
    data = load_data(Path(args.data))
    a = load_jsonl_map(Path(args.a))
    b = load_jsonl_map(Path(args.b))

    qids = [qid for qid in a if qid in b and qid in data]
    if args.question_type:
        qids = [
            qid
            for qid in qids
            if str(data[qid].get("meta", {}).get("question_type", "")) == args.question_type
        ]

    a_win = [qid for qid in qids if is_correct(a[qid]) and not is_correct(b[qid])]
    b_win = [qid for qid in qids if is_correct(b[qid]) and not is_correct(a[qid])]
    both_correct = [qid for qid in qids if is_correct(a[qid]) and is_correct(b[qid])]
    both_wrong = [qid for qid in qids if not is_correct(a[qid]) and not is_correct(b[qid])]

    lines = [
        "# Pairwise Case Analysis",
        "",
        f"- A: `{args.a_name}`",
        f"- B: `{args.b_name}`",
        f"- Compared samples: `{len(qids)}`",
        f"- Question type filter: `{args.question_type or 'all'}`",
        "",
        "## Counts",
        "",
        f"- A correct, B wrong: `{len(a_win)}`",
        f"- B correct, A wrong: `{len(b_win)}`",
        f"- both correct: `{len(both_correct)}`",
        f"- both wrong: `{len(both_wrong)}`",
        "",
        f"## A Wins: {args.a_name} correct, {args.b_name} wrong",
        "",
    ]
    for i, qid in enumerate(a_win[: args.max_cases], start=1):
        lines.extend(render_case(i, qid, data[qid], a[qid], b[qid], args.a_name, args.b_name, args.snippet_chars))

    lines.extend(
        [
            f"## B Wins: {args.b_name} correct, {args.a_name} wrong",
            "",
        ]
    )
    for i, qid in enumerate(b_win[: args.max_cases], start=1):
        lines.extend(render_case(i, qid, data[qid], b[qid], a[qid], args.b_name, args.a_name, args.snippet_chars))

    if args.include_both_wrong:
        lines.extend(
            [
                f"## Both Wrong: {args.a_name} wrong, {args.b_name} wrong",
                "",
            ]
        )
        for i, qid in enumerate(both_wrong[: args.max_cases], start=1):
            lines.extend(
                render_case(
                    i,
                    qid,
                    data[qid],
                    a[qid],
                    b[qid],
                    args.a_name,
                    args.b_name,
                    args.snippet_chars,
                )
            )

    if args.include_both_correct:
        lines.extend(
            [
                f"## Both Correct: {args.a_name} correct, {args.b_name} correct",
                "",
            ]
        )
        for i, qid in enumerate(both_correct[: args.max_cases], start=1):
            lines.extend(
                render_case(
                    i,
                    qid,
                    data[qid],
                    a[qid],
                    b[qid],
                    args.a_name,
                    args.b_name,
                    args.snippet_chars,
                )
            )

    out = Path(args.output_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {out}")
    print(f"compared={len(qids)} a_win={len(a_win)} b_win={len(b_win)} both_correct={len(both_correct)} both_wrong={len(both_wrong)}")
    print("A win qids:", ", ".join(a_win[: args.max_cases]))
    print("B win qids:", ", ".join(b_win[: args.max_cases]))


if __name__ == "__main__":
    main()
