from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_named_path(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("Use NAME=PATH")
    name, path = text.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("NAME cannot be empty")
    return name, Path(path.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare RC-TCMC bad cases against competing methods.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--target", required=True, type=parse_named_path, help="NAME=judged.jsonl")
    parser.add_argument("--baseline", action="append", required=True, type=parse_named_path, help="NAME=judged.jsonl")
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--tag", default="")
    parser.add_argument("--max_cases", type=int, default=6)
    parser.add_argument("--snippet_chars", type=int, default=420)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in load_jsonl(path)}


def normalize_source_id(memory_id: object) -> str:
    mid = str(memory_id)
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def qtype(sample: dict[str, Any], row: dict[str, Any] | None = None) -> str:
    meta = sample.get("meta", {}) or {}
    return str((row or {}).get("question_type") or meta.get("question_type") or "unknown")


def is_correct(row: dict[str, Any]) -> bool:
    if "judge_correct" in row:
        return float(row.get("judge_correct") or 0.0) >= 0.5
    if "exact_match" in row:
        return float(row.get("exact_match") or 0.0) >= 0.5
    return str(row.get("judge_label", "")).lower() == "correct"


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def answer_sources(sample: dict[str, Any]) -> set[str]:
    return {str(x) for x in (sample.get("meta", {}) or {}).get("answer_session_ids", [])}


def selected_ids(row: dict[str, Any]) -> list[str]:
    raw = row.get("composed_memory_ids") or row.get("selected_memory_ids") or []
    return [str(x) for x in raw]


def selected_sources(row: dict[str, Any]) -> set[str]:
    return {normalize_source_id(x) for x in selected_ids(row)}


def source_recall(sample: dict[str, Any], row: dict[str, Any]) -> tuple[float, bool, bool]:
    gold = answer_sources(sample)
    if not gold:
        return 0.0, False, False
    selected = selected_sources(row)
    overlap = gold & selected
    return len(overlap) / len(gold), bool(overlap), gold <= selected


def memory_by_id(sample: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(m.get("id")): m for m in sample.get("memory_bank", [])}


def normalize(text: object) -> str:
    return " ".join(str(text).lower().split())


def answer_aliases(answer: object) -> set[str]:
    text = str(answer)
    aliases = {normalize(text)}
    stripped = re.sub(r"\([^)]*\)", "", text)
    aliases.add(normalize(stripped).strip(" ."))
    aliases.update(normalize(x) for x in re.findall(r"\$?\b\d+(?:\.\d+)?\b|\b\d{1,2}:\d{2}\b", text))
    return {x for x in aliases if len(x) >= 2}


def selected_text(sample: dict[str, Any], row: dict[str, Any]) -> str:
    by_id = memory_by_id(sample)
    chunks: list[str] = []
    for mid in selected_ids(row):
        m = by_id.get(mid)
        if m:
            chunks.append(str(m.get("text", "")))
    return "\n".join(chunks)


def selected_contains_answer(sample: dict[str, Any], row: dict[str, Any]) -> bool:
    text = normalize(selected_text(sample, row))
    return any(alias and alias in text for alias in answer_aliases(sample.get("answer", "")))


def route_label(row: dict[str, Any]) -> str:
    return str(
        row.get("adaptive_route_label")
        or row.get("heuristic_route_label")
        or row.get("route_label")
        or ""
    )


def route_source(row: dict[str, Any]) -> str:
    return str(row.get("adaptive_source") or row.get("method") or "")


def surface(row: dict[str, Any]) -> str:
    return str(row.get("effective_composition_mode") or row.get("composition_mode") or "")


def short(text: object, width: int) -> str:
    value = " ".join(str(text).split())
    if len(value) <= width:
        return value
    return value[: width - 3].rstrip() + "..."


def diagnose_loss(sample: dict[str, Any], target: dict[str, Any], base: dict[str, Any]) -> str:
    target_recall, target_hit, target_full = source_recall(sample, target)
    base_recall, base_hit, base_full = source_recall(sample, base)
    target_value = selected_contains_answer(sample, target)
    qt = qtype(sample, target)

    if base_recall > target_recall + 1e-9:
        if not target_hit and base_hit:
            return "source_miss_vs_competitor_hit"
        if base_full and not target_full:
            return "partial_chain_miss_vs_competitor_full"
        return "lower_source_recall"
    if target_full or target_value:
        if qt == "temporal-reasoning":
            return "temporal_readout_or_date_reasoning"
        if qt == "multi-session":
            return "aggregation_readout_or_schema"
        if qt == "single-session-assistant":
            return "assistant_direct_recall_readout"
        return "reader_or_surface_readout"
    if target_hit:
        return "partial_evidence_readout"
    if qt == "single-session-assistant":
        return "assistant_direct_recall_source_miss"
    if qt == "temporal-reasoning":
        return "temporal_source_or_anchor_miss"
    return "unclassified_source_or_value_miss"


def case_block(
    idx: int,
    qid: str,
    sample: dict[str, Any],
    target_name: str,
    target_row: dict[str, Any],
    base_name: str,
    base_row: dict[str, Any],
    reason: str,
    snippet_chars: int,
) -> list[str]:
    tr, th, tf = source_recall(sample, target_row)
    br, bh, bf = source_recall(sample, base_row)
    gold_sources = sorted(answer_sources(sample))
    target_sources = sorted(selected_sources(target_row))
    base_sources = sorted(selected_sources(base_row))
    lines = [
        f"### Case {idx}: `{qid}`",
        "",
        f"- Type: `{qtype(sample, target_row)}`",
        f"- Question: **{sample.get('question', '')}**",
        f"- Gold: `{sample.get('answer', '')}`",
        f"- Diagnosis: `{reason}`",
        f"- Gold sources: `{', '.join(gold_sources)}`",
        "",
        f"**{target_name}**",
        "",
        f"- Correct: `{is_correct(target_row)}`",
        f"- Prediction: `{short(target_row.get('prediction', ''), 260)}`",
        f"- Route/source/surface: `{route_label(target_row)}` / `{route_source(target_row)}` / `{surface(target_row)}`",
        f"- Source recall/hit/full: `{tr:.4f}` / `{th}` / `{tf}`",
        f"- Selected tokens/context: `{target_row.get('selected_memory_tokens', '')}` / `{target_row.get('rendered_memory_tokens', '')}`",
        f"- Selected sources: `{', '.join(target_sources[:16])}`",
        "",
        f"**{base_name}**",
        "",
        f"- Correct: `{is_correct(base_row)}`",
        f"- Prediction: `{short(base_row.get('prediction', ''), 260)}`",
        f"- Surface: `{surface(base_row)}`",
        f"- Source recall/hit/full: `{br:.4f}` / `{bh}` / `{bf}`",
        f"- Selected tokens/context: `{base_row.get('selected_memory_tokens', '')}` / `{base_row.get('rendered_memory_tokens', '')}`",
        f"- Selected sources: `{', '.join(base_sources[:16])}`",
        "",
    ]
    by_id = memory_by_id(sample)
    target_only = [mid for mid in selected_ids(target_row) if normalize_source_id(mid) not in selected_sources(base_row)]
    base_only = [mid for mid in selected_ids(base_row) if normalize_source_id(mid) not in selected_sources(target_row)]
    for title, ids in ((f"Only in {target_name}", target_only), (f"Only in {base_name}", base_only)):
        lines.extend([f"**{title}**", ""])
        shown = 0
        for mid in ids:
            m = by_id.get(mid)
            if not m:
                continue
            marker = "ANSWER" if normalize_source_id(mid) in answer_sources(sample) else "selected"
            lines.append(
                f"- `{mid}` ({marker}, time={m.get('time')}, tokens={m.get('tokens')}): {short(m.get('text', ''), snippet_chars)}"
            )
            shown += 1
            if shown >= 4:
                break
        if shown == 0:
            lines.append("- none")
        lines.append("")
    return lines


def analyze_pair(
    tag: str,
    data: dict[str, dict[str, Any]],
    target_name: str,
    target_rows: dict[str, dict[str, Any]],
    base_name: str,
    base_rows: dict[str, dict[str, Any]],
    max_cases: int,
    snippet_chars: int,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    qids = sorted(set(data) & set(target_rows) & set(base_rows))
    groups: dict[str, list[str]] = defaultdict(list)
    groups["all"] = qids
    for qid in qids:
        groups[qtype(data[qid], target_rows[qid])].append(qid)

    summary_rows: list[dict[str, Any]] = []
    opportunity_rows: list[dict[str, Any]] = []
    for group, ids in sorted(groups.items(), key=lambda item: (item[0] != "all", item[0])):
        target_correct = [qid for qid in ids if is_correct(target_rows[qid])]
        base_correct = [qid for qid in ids if is_correct(base_rows[qid])]
        target_win = [qid for qid in ids if is_correct(target_rows[qid]) and not is_correct(base_rows[qid])]
        base_win = [qid for qid in ids if is_correct(base_rows[qid]) and not is_correct(target_rows[qid])]
        both_correct = [qid for qid in ids if is_correct(target_rows[qid]) and is_correct(base_rows[qid])]
        both_wrong = [qid for qid in ids if not is_correct(target_rows[qid]) and not is_correct(base_rows[qid])]
        diagnoses = Counter(diagnose_loss(data[qid], target_rows[qid], base_rows[qid]) for qid in base_win)
        target_recalls = [source_recall(data[qid], target_rows[qid])[0] for qid in ids]
        base_recalls = [source_recall(data[qid], base_rows[qid])[0] for qid in ids]
        base_win_target_recalls = [source_recall(data[qid], target_rows[qid])[0] for qid in base_win]
        base_win_base_recalls = [source_recall(data[qid], base_rows[qid])[0] for qid in base_win]
        summary_rows.append(
            {
                "tag": tag,
                "baseline": base_name,
                "question_type": group,
                "n": len(ids),
                "target_acc": len(target_correct) / len(ids) if ids else 0.0,
                "base_acc": len(base_correct) / len(ids) if ids else 0.0,
                "delta_target_minus_base": (len(target_correct) - len(base_correct)) / len(ids) if ids else 0.0,
                "target_win": len(target_win),
                "baseline_win": len(base_win),
                "both_correct": len(both_correct),
                "both_wrong": len(both_wrong),
                "target_mean_source_recall": mean(target_recalls),
                "baseline_mean_source_recall": mean(base_recalls),
                "base_win_target_mean_recall": mean(base_win_target_recalls),
                "base_win_baseline_mean_recall": mean(base_win_base_recalls),
                "base_win_diagnoses": json.dumps(diagnoses, sort_keys=True),
            }
        )
        for reason, count in diagnoses.items():
            opportunity_rows.append(
                {
                    "tag": tag,
                    "baseline": base_name,
                    "question_type": group,
                    "diagnosis": reason,
                    "count": count,
                }
            )

    md_lines = [
        f"# Cross-Method Badcase Analysis: {tag} / {target_name} vs {base_name}",
        "",
        "## Pairwise Summary",
        "",
        "| Type | n | Target Acc | Base Acc | Delta | Target Win | Base Win | Both C | Both W | Target SrcRec | Base SrcRec | Base-Win Target SrcRec | Base-Win Base SrcRec | Base-Win Diagnoses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary_rows:
        md_lines.append(
            f"| {row['question_type']} | {row['n']} | {row['target_acc']:.4f} | {row['base_acc']:.4f} | "
            f"{row['delta_target_minus_base']:.4f} | {row['target_win']} | {row['baseline_win']} | {row['both_correct']} | {row['both_wrong']} | "
            f"{row['target_mean_source_recall']:.4f} | {row['baseline_mean_source_recall']:.4f} | "
            f"{row['base_win_target_mean_recall']:.4f} | {row['base_win_baseline_mean_recall']:.4f} | `{row['base_win_diagnoses']}` |"
        )

    all_base_wins = [qid for qid in qids if is_correct(base_rows[qid]) and not is_correct(target_rows[qid])]
    ranked = sorted(
        all_base_wins,
        key=lambda qid: (
            qtype(data[qid], target_rows[qid]) != "single-session-assistant",
            qtype(data[qid], target_rows[qid]) != "temporal-reasoning",
            qtype(data[qid], target_rows[qid]) != "multi-session",
            qid,
        ),
    )
    md_lines.extend(["", "## Representative Baseline Wins", ""])
    for idx, qid in enumerate(ranked[:max_cases], start=1):
        reason = diagnose_loss(data[qid], target_rows[qid], base_rows[qid])
        md_lines.extend(
            case_block(idx, qid, data[qid], target_name, target_rows[qid], base_name, base_rows[qid], reason, snippet_chars)
        )

    target_wins = [qid for qid in qids if is_correct(target_rows[qid]) and not is_correct(base_rows[qid])]
    md_lines.extend(["", "## Representative Target Wins", ""])
    for idx, qid in enumerate(target_wins[:max_cases], start=1):
        md_lines.extend(
            case_block(idx, qid, data[qid], target_name, target_rows[qid], base_name, base_rows[qid], "target_advantage", snippet_chars)
        )

    return summary_rows, md_lines, opportunity_rows


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    args = parse_args()
    target_name, target_path = args.target
    data = load_map(args.data)
    target_rows = load_map(target_path)
    baselines = [(name, load_map(path)) for name, path in args.baseline]
    tag = args.tag or args.data.stem
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_summary: list[dict[str, Any]] = []
    all_opportunities: list[dict[str, Any]] = []
    index_lines = [
        f"# Cross-Method Badcase Index: {tag}",
        "",
        f"- Target: `{target_name}`",
        f"- Data: `{args.data}`",
        "",
    ]
    for base_name, base_rows in baselines:
        summary_rows, md_lines, opportunity_rows = analyze_pair(
            tag,
            data,
            target_name,
            target_rows,
            base_name,
            base_rows,
            args.max_cases,
            args.snippet_chars,
        )
        all_summary.extend(summary_rows)
        all_opportunities.extend(opportunity_rows)
        pair_md = args.output_dir / f"{tag}_{target_name}_vs_{base_name}.md"
        pair_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        index_lines.append(f"- `{base_name}`: `{pair_md.name}`")

    if all_summary:
        fields = list(all_summary[0].keys())
        with (args.output_dir / f"{tag}_pairwise_summary.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in all_summary:
                writer.writerow({field: fmt(row.get(field, "")) for field in fields})

    opp_counter = Counter()
    for row in all_opportunities:
        opp_counter[(row["question_type"], row["diagnosis"])] += int(row["count"])
    opp_lines = [
        f"# Cross-Method Opportunity Summary: {tag}",
        "",
        "Counts sum over baseline wins across compared baselines, so a single target error can appear more than once if several baselines solve it.",
        "",
        "| Question Type | Diagnosis | Count |",
        "| --- | --- | ---: |",
    ]
    for (group, reason), count in sorted(opp_counter.items(), key=lambda item: (-item[1], item[0][0], item[0][1])):
        opp_lines.append(f"| {group} | {reason} | {count} |")
    (args.output_dir / f"{tag}_opportunity_summary.md").write_text("\n".join(opp_lines) + "\n", encoding="utf-8")
    index_lines.extend(["", f"Opportunity summary: `{tag}_opportunity_summary.md`"])
    (args.output_dir / f"{tag}_index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    print(f"[saved] {args.output_dir / f'{tag}_pairwise_summary.csv'}")
    print(f"[saved] {args.output_dir / f'{tag}_opportunity_summary.md'}")
    print(f"[saved] {args.output_dir / f'{tag}_index.md'}")


if __name__ == "__main__":
    main()
