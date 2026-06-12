from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


LOCOMO_CATEGORY_NAMES = {
    "1": "single_hop",
    "2": "temporal",
    "3": "multi_hop",
    "4": "open_domain",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--method_predictions", required=True)
    parser.add_argument("--baseline_predictions", required=True)
    parser.add_argument("--method_name", default="method")
    parser.add_argument("--baseline_name", default="baseline")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_md", required=True)
    parser.add_argument("--max_cases", type=int, default=10)
    parser.add_argument("--snippet_chars", type=int, default=520)
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            out[str(row["qid"])] = row
    return out


def source_id(memory_id: object) -> str:
    text = str(memory_id)
    if "__chunk_" in text:
        return text.split("__chunk_", 1)[0]
    return text


def is_correct(row: dict[str, Any]) -> bool:
    return float(row.get("judge_correct") or 0.0) >= 0.5


def short(text: object, width: int) -> str:
    s = " ".join(str(text).split())
    if len(s) <= width:
        return s
    return s[: width - 3].rstrip() + "..."


def normalize(text: object) -> str:
    return " ".join(str(text).lower().split())


def answer_aliases(answer: object) -> set[str]:
    text = str(answer)
    aliases = {normalize(text)}
    stripped = re.sub(r"\([^)]*\)", "", text)
    aliases.add(normalize(stripped).strip(" ."))
    aliases.update(normalize(x) for x in re.findall(r"\b\d{1,2}:\d{2}\b|\b\d+(?:\.\d+)?\b", text))
    aliases = {x for x in aliases if len(x) >= 2}
    return aliases


def contains_answer_value(text: object, answer: object) -> bool:
    norm_text = normalize(text)
    for alias in answer_aliases(answer):
        if alias and alias in norm_text:
            return True
    return False


def selected_ids(row: dict[str, Any]) -> list[str]:
    raw = row.get("composed_memory_ids") or row.get("selected_memory_ids") or []
    return [str(x) for x in raw]


def selected_memories(sample: dict[str, Any], row: dict[str, Any]) -> list[dict[str, Any]]:
    ids = set(selected_ids(row))
    return [m for m in sample.get("memory_bank", []) if str(m.get("id", "")) in ids]


def answer_sources(sample: dict[str, Any]) -> set[str]:
    meta = sample.get("meta", {}) or {}
    return {str(x) for x in meta.get("answer_session_ids", [])}


def question_type(sample: dict[str, Any], row: dict[str, Any]) -> str:
    return str(row.get("question_type") or (sample.get("meta", {}) or {}).get("question_type") or "")


def locomo_category(sample: dict[str, Any]) -> str:
    value = (sample.get("meta", {}) or {}).get("locomo_category", "")
    return str(value)


def is_operation_query(question: object, qtype: str, lc: str) -> bool:
    q = normalize(question)
    if qtype == "multi-session" or lc == "3":
        return True
    patterns = [
        r"\bhow many\b",
        r"\bhow much\b",
        r"\btotal\b",
        r"\bsum\b",
        r"\bcount\b",
        r"\bduration\b",
        r"\blongest\b",
        r"\bmost\b",
        r"\bwhich .* most\b",
        r"\blist\b",
    ]
    return any(re.search(p, q) for p in patterns)


def is_temporal_query(question: object, qtype: str, lc: str) -> bool:
    q = normalize(question)
    if qtype == "temporal-reasoning" or lc == "2":
        return True
    patterns = [
        r"\bwhen\b",
        r"\bdate\b",
        r"\byesterday\b",
        r"\blast week\b",
        r"\blast month\b",
        r"\bafter\b",
        r"\bbefore\b",
        r"\bfirst\b",
        r"\blast\b",
    ]
    return any(re.search(p, q) for p in patterns)


def method_operator_used(row: dict[str, Any]) -> bool:
    info = row.get("relative_time_info")
    if isinstance(info, dict) and info.get("operator_used"):
        return True
    for key in ("comparator_used", "count_operator_used", "operator_used"):
        if row.get(key):
            return True
    return False


def classify_bottleneck(sample: dict[str, Any], method_row: dict[str, Any], baseline_row: dict[str, Any]) -> tuple[str, str]:
    if is_correct(method_row):
        return "correct", "method prediction is judged correct"
    if is_correct(baseline_row):
        return "method_regression", "baseline is correct while method is wrong"

    qtype = question_type(sample, method_row)
    lc = locomo_category(sample)
    sources = answer_sources(sample)
    selected = selected_memories(sample, method_row)
    selected_source_ids = {source_id(m.get("id", "")) for m in selected}
    source_hits = sources & selected_source_ids
    selected_text = "\n".join(str(m.get("text", "")) for m in selected)
    value_hit = contains_answer_value(selected_text, sample.get("answer", ""))
    full_cover = bool(sources) and sources <= selected_source_ids
    partial_cover = bool(source_hits) and not full_cover
    op_query = is_operation_query(sample.get("question", ""), qtype, lc)
    temporal_query = is_temporal_query(sample.get("question", ""), qtype, lc)
    operator_used = method_operator_used(method_row)

    if sources and not source_hits and not value_hit:
        return "selector_miss", "gold evidence source/value is absent from selected memories"
    if partial_cover:
        return "schema_miss", "only part of the required evidence chain is selected"
    if op_query and (source_hits or value_hit):
        return "operator_or_schema_miss", "operation-style question has evidence but readout/schema failed"
    if temporal_query and (source_hits or value_hit) and not operator_used:
        return "operator_miss", "temporal evidence is present but no temporal operator/readout fired"
    if operator_used and not is_correct(method_row):
        return "operator_miss", "operator fired but final answer is still judged wrong"
    if source_hits or value_hit or full_cover:
        return "reader_miss", "answer evidence appears present, but reader produced a wrong answer"
    return "unknown_evidence_miss", "no reliable gold-source/value signal was detected"


def selected_evidence_lines(sample: dict[str, Any], row: dict[str, Any], snippet_chars: int) -> list[str]:
    sources = answer_sources(sample)
    lines: list[str] = []
    for m in selected_memories(sample, row):
        mid = str(m.get("id", ""))
        text = str(m.get("text", ""))
        hit = source_id(mid) in sources or contains_answer_value(text, sample.get("answer", ""))
        if hit:
            lines.append(f"- `{mid}` time={m.get('time')} tokens={m.get('tokens')}: {short(text, snippet_chars)}")
    if not lines:
        lines.append("- No selected gold-source/value evidence detected.")
    return lines


def make_row(
    qid: str,
    sample: dict[str, Any],
    method_row: dict[str, Any],
    baseline_row: dict[str, Any],
) -> dict[str, Any]:
    qtype = question_type(sample, method_row)
    lc = locomo_category(sample)
    sources = answer_sources(sample)
    selected = selected_memories(sample, method_row)
    selected_source_ids = {source_id(m.get("id", "")) for m in selected}
    source_hits = sources & selected_source_ids
    selected_text = "\n".join(str(m.get("text", "")) for m in selected)
    value_hit = contains_answer_value(selected_text, sample.get("answer", ""))
    bottleneck, reason = classify_bottleneck(sample, method_row, baseline_row)
    outcome = "both_wrong"
    if is_correct(method_row) and is_correct(baseline_row):
        outcome = "both_correct"
    elif is_correct(method_row):
        outcome = "method_wins"
    elif is_correct(baseline_row):
        outcome = "baseline_wins"
    return {
        "qid": qid,
        "outcome": outcome,
        "bottleneck": bottleneck,
        "bottleneck_reason": reason,
        "question_type": qtype,
        "locomo_category": lc,
        "locomo_category_name": LOCOMO_CATEGORY_NAMES.get(lc, ""),
        "method_correct": int(is_correct(method_row)),
        "baseline_correct": int(is_correct(baseline_row)),
        "answer_source_count": len(sources),
        "answer_source_hit_count": len(source_hits),
        "answer_source_recall": round(len(source_hits) / len(sources), 4) if sources else 0.0,
        "answer_value_hit_in_selected": int(value_hit),
        "operator_used": int(method_operator_used(method_row)),
        "num_selected": method_row.get("num_selected", len(selected_ids(method_row))),
        "estimated_input_tokens": method_row.get("estimated_input_tokens", ""),
        "question": sample.get("question", ""),
        "gold": sample.get("answer", ""),
        "method_prediction": method_row.get("prediction", ""),
        "baseline_prediction": baseline_row.get("prediction", ""),
        "method_judge_reason": method_row.get("judge_reason", ""),
        "baseline_judge_reason": baseline_row.get("judge_reason", ""),
        "answer_sources": " | ".join(sorted(sources)),
        "selected_ids": " | ".join(selected_ids(method_row)),
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize_counts(rows: list[dict[str, Any]], key: str) -> Counter[str]:
    return Counter(str(r.get(key, "")) for r in rows)


def render_count_table(counter: Counter[str], total: int) -> list[str]:
    lines = ["| Label | Count | Rate |", "| --- | ---: | ---: |"]
    for label, count in counter.most_common():
        rate = count / total if total else 0.0
        lines.append(f"| `{label}` | {count} | {rate:.4f} |")
    return lines


def render_case(
    idx: int,
    row: dict[str, Any],
    sample: dict[str, Any],
    method_row: dict[str, Any],
    baseline_row: dict[str, Any],
    method_name: str,
    baseline_name: str,
    snippet_chars: int,
) -> list[str]:
    lines = [
        f"### Case {idx}: `{row['qid']}`",
        "",
        f"- Bottleneck: `{row['bottleneck']}`",
        f"- Reason: {row['bottleneck_reason']}",
        f"- Question type: `{row['question_type']}`",
        f"- LoCoMo category: `{row['locomo_category_name'] or row['locomo_category']}`",
        f"- Question: **{sample.get('question', '')}**",
        f"- Gold: `{sample.get('answer', '')}`",
        f"- Answer sources: `{row['answer_sources']}`",
        f"- Source recall in {method_name}: `{row['answer_source_recall']}`",
        f"- Answer value hit in selected: `{row['answer_value_hit_in_selected']}`",
        f"- Operator used: `{row['operator_used']}`",
        "",
        f"**{method_name}**",
        "",
        f"- Prediction: `{short(method_row.get('prediction', ''), 260)}`",
        f"- Judge: `{method_row.get('judge_label', '')}` {short(method_row.get('judge_reason', ''), 360)}",
        "",
        f"**{baseline_name}**",
        "",
        f"- Prediction: `{short(baseline_row.get('prediction', ''), 260)}`",
        f"- Judge: `{baseline_row.get('judge_label', '')}` {short(baseline_row.get('judge_reason', ''), 360)}",
        "",
        f"**Selected Gold/Value Evidence in {method_name}**",
        "",
        *selected_evidence_lines(sample, method_row, snippet_chars),
        "",
    ]
    return lines


def write_md(
    rows: list[dict[str, Any]],
    data: dict[str, dict[str, Any]],
    method: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    path: Path,
    method_name: str,
    baseline_name: str,
    max_cases: int,
    snippet_chars: int,
) -> None:
    both_wrong = [r for r in rows if r["outcome"] == "both_wrong"]
    lines = [
        "# Both-Wrong Bottleneck Taxonomy",
        "",
        f"- Method: `{method_name}`",
        f"- Baseline: `{baseline_name}`",
        f"- Compared samples: `{len(rows)}`",
        f"- Both wrong samples: `{len(both_wrong)}`",
        "",
        "## Outcomes",
        "",
        *render_count_table(summarize_counts(rows, "outcome"), len(rows)),
        "",
        "## Bottlenecks on Both-Wrong Samples",
        "",
        *render_count_table(summarize_counts(both_wrong, "bottleneck"), len(both_wrong)),
        "",
        "## Bottlenecks by Question Type / Category",
        "",
    ]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in both_wrong:
        group = r["question_type"]
        if r["locomo_category_name"]:
            group = f"locomo_{r['locomo_category_name']}"
        grouped[group].append(r)
    for group, group_rows in sorted(grouped.items()):
        lines.extend(
            [
                f"### `{group}`",
                "",
                *render_count_table(summarize_counts(group_rows, "bottleneck"), len(group_rows)),
                "",
            ]
        )
    lines.extend(["## Representative Both-Wrong Cases", ""])
    for i, row in enumerate(both_wrong[:max_cases], start=1):
        qid = str(row["qid"])
        lines.extend(
            render_case(
                i,
                row,
                data[qid],
                method[qid],
                baseline[qid],
                method_name,
                baseline_name,
                snippet_chars,
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    data = load_jsonl_map(Path(args.data))
    method = load_jsonl_map(Path(args.method_predictions))
    baseline = load_jsonl_map(Path(args.baseline_predictions))
    qids = [qid for qid in method if qid in baseline and qid in data]
    rows = [make_row(qid, data[qid], method[qid], baseline[qid]) for qid in qids]

    write_csv(rows, Path(args.output_csv))
    write_md(
        rows,
        data,
        method,
        baseline,
        Path(args.output_md),
        args.method_name,
        args.baseline_name,
        args.max_cases,
        args.snippet_chars,
    )

    both_wrong = [r for r in rows if r["outcome"] == "both_wrong"]
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")
    print(f"compared={len(rows)} both_wrong={len(both_wrong)}")
    print("outcomes:", dict(summarize_counts(rows, "outcome")))
    print("both_wrong_bottlenecks:", dict(summarize_counts(both_wrong, "bottleneck")))


if __name__ == "__main__":
    main()
