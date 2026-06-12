#!/usr/bin/env python3
"""Extract contrastive case studies for routed/versioned memory selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def by_qid(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in rows}


def is_correct(row: dict[str, Any] | None) -> bool:
    if not row:
        return False
    if "judge_correct" in row:
        return float(row.get("judge_correct") or 0.0) >= 0.5
    if "exact_match" in row:
        return float(row.get("exact_match") or 0.0) >= 0.5
    return str(row.get("judge_label", "")).lower() == "correct"


def short(text: str, max_chars: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def memory_index(sample: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(memory["id"]): memory for memory in sample.get("memory_bank", [])}


def format_memory_lines(
    sample: dict[str, Any],
    selected_ids: list[str],
    *,
    max_memories: int,
    snippet_chars: int,
) -> list[str]:
    mem_by_id = memory_index(sample)
    meta = sample.get("meta", {}) or {}
    answer_ids = set(str(x) for x in meta.get("answer_session_ids", []))
    conflict_ids = set(str(x) for x in meta.get("injected_conflict_ids", []))

    lines: list[str] = []
    for mid in selected_ids[:max_memories]:
        memory = mem_by_id.get(str(mid))
        if not memory:
            lines.append(f"- `{mid}`: [missing from data]")
            continue
        tags: list[str] = []
        if mid in answer_ids:
            tags.append("ANSWER_EVIDENCE")
        if mid in conflict_ids or str(mid).startswith("conflict_stale_"):
            tags.append("STALE_CONFLICT")
        tag_text = f" [{' / '.join(tags)}]" if tags else ""
        lines.append(
            f"- `{mid}`{tag_text} t={memory.get('time')}: "
            f"{short(str(memory.get('text', '')), snippet_chars)}"
        )
    if len(selected_ids) > max_memories:
        lines.append(f"- ... 另有 {len(selected_ids) - max_memories} 条 selected memories 未展开")
    return lines


def selected_tag_counts(sample: dict[str, Any], selected_ids: list[str]) -> tuple[int, int]:
    meta = sample.get("meta", {}) or {}
    answer_ids = set(str(x) for x in meta.get("answer_session_ids", []))
    conflict_ids = set(str(x) for x in meta.get("injected_conflict_ids", []))
    evidence = sum(1 for mid in selected_ids if str(mid) in answer_ids)
    stale = sum(1 for mid in selected_ids if str(mid) in conflict_ids or str(mid).startswith("conflict_stale_"))
    return evidence, stale


def render_case(
    qid: str,
    sample: dict[str, Any],
    routed: dict[str, Any],
    other: dict[str, Any],
    other_name: str,
    *,
    max_memories: int,
    snippet_chars: int,
) -> list[str]:
    routed_ids = [str(x) for x in routed.get("selected_memory_ids", [])]
    other_ids = [str(x) for x in other.get("selected_memory_ids", [])]
    r_evidence, r_stale = selected_tag_counts(sample, routed_ids)
    o_evidence, o_stale = selected_tag_counts(sample, other_ids)

    lines = [
        f"### `{qid}`",
        "",
        f"- Question: {sample.get('question', routed.get('question', ''))}",
        f"- Gold: {sample.get('answer', routed.get('gold', ''))}",
        f"- Type: {(sample.get('meta', {}) or {}).get('question_type', routed.get('question_type', ''))}",
        f"- Routed prediction: `{routed.get('prediction', '')}` | judge={routed.get('judge_label', '')} | evidence={r_evidence} stale={r_stale}",
        f"- {other_name} prediction: `{other.get('prediction', '')}` | judge={other.get('judge_label', '')} | evidence={o_evidence} stale={o_stale}",
        "",
        "**Routed selected memories**",
        "",
    ]
    lines.extend(format_memory_lines(sample, routed_ids, max_memories=max_memories, snippet_chars=snippet_chars))
    lines.extend(["", f"**{other_name} selected memories**", ""])
    lines.extend(format_memory_lines(sample, other_ids, max_memories=max_memories, snippet_chars=snippet_chars))
    lines.extend(
        [
            "",
            f"Routed judge reason: {routed.get('judge_reason', '')}",
            f"{other_name} judge reason: {other.get('judge_reason', '')}",
            "",
        ]
    )
    return lines


def add_group(
    out: list[str],
    title: str,
    qids: list[str],
    samples: dict[str, dict[str, Any]],
    routed: dict[str, dict[str, Any]],
    other: dict[str, dict[str, Any]],
    other_name: str,
    *,
    max_cases: int,
    max_memories: int,
    snippet_chars: int,
) -> None:
    out.extend([f"## {title}", "", f"候选数：{len(qids)}；以下展示前 {min(max_cases, len(qids))} 个。", ""])
    for qid in qids[:max_cases]:
        out.extend(
            render_case(
                qid,
                samples[qid],
                routed[qid],
                other[qid],
                other_name,
                max_memories=max_memories,
                snippet_chars=snippet_chars,
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--routed", required=True, type=Path)
    parser.add_argument("--relevance", required=True, type=Path)
    parser.add_argument("--recency", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    parser.add_argument("--max_cases", type=int, default=4)
    parser.add_argument("--max_memories", type=int, default=8)
    parser.add_argument("--snippet_chars", type=int, default=420)
    args = parser.parse_args()

    samples = by_qid(load_jsonl(args.data))
    routed = by_qid(load_jsonl(args.routed))
    relevance = by_qid(load_jsonl(args.relevance))
    recency = by_qid(load_jsonl(args.recency))

    common_rel = sorted(set(samples) & set(routed) & set(relevance))
    common_rec = sorted(set(samples) & set(routed) & set(recency))

    routed_ok_rel_bad = [qid for qid in common_rel if is_correct(routed[qid]) and not is_correct(relevance[qid])]
    routed_ok_rec_bad = [qid for qid in common_rec if is_correct(routed[qid]) and not is_correct(recency[qid])]
    routed_bad_rec_ok = [qid for qid in common_rec if not is_correct(routed[qid]) and is_correct(recency[qid])]

    out: list[str] = [
        "# Routed Versioned Case Studies",
        "",
        "目的：用具体样本解释 `ours_routed_versioned` 在 conflict/update stress set 上的行为。",
        "",
        "对比设置：",
        "",
        "- Routed: `ours_routed_versioned@16`",
        "- Relevance brute force: `relevance_topk@32`",
        "- Recency brute force: `recency_topk@32`",
        "",
        "标注说明：`ANSWER_EVIDENCE` 是 LongMemEval oracle 标出的答案证据；`STALE_CONFLICT` 是我们注入的陈旧冲突记忆。",
        "",
    ]

    add_group(
        out,
        "A. Routed@16 正确，但 relevance@32 错误：selection quality 胜过 brute-force relevance",
        routed_ok_rel_bad,
        samples,
        routed,
        relevance,
        "Relevance@32",
        max_cases=args.max_cases,
        max_memories=args.max_memories,
        snippet_chars=args.snippet_chars,
    )
    add_group(
        out,
        "B. Routed@16 正确，但 recency@32 错误：不是简单 recency",
        routed_ok_rec_bad,
        samples,
        routed,
        recency,
        "Recency@32",
        max_cases=args.max_cases,
        max_memories=args.max_memories,
        snippet_chars=args.snippet_chars,
    )
    add_group(
        out,
        "C. Routed@16 错误，但 recency@32 正确：当前方法的边界",
        routed_bad_rec_ok,
        samples,
        routed,
        recency,
        "Recency@32",
        max_cases=args.max_cases,
        max_memories=args.max_memories,
        snippet_chars=args.snippet_chars,
    )

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(out), encoding="utf-8")
    print(f"[saved] {args.output_md}")
    print(f"routed_ok_rel_bad={len(routed_ok_rel_bad)}")
    print(f"routed_ok_rec_bad={len(routed_ok_rec_bad)}")
    print(f"routed_bad_rec_ok={len(routed_bad_rec_ok)}")


if __name__ == "__main__":
    main()
