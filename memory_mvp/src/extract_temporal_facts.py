from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Set


DATE_PATTERN = re.compile(
    r"\b(?:\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*\d{4})?|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*(?:\s+\d{4})?|"
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|"
    r"\b(?:today|yesterday|tomorrow|last week|next week|last month|next month|"
    r"last friday|last saturday|last sunday|last monday|last tuesday|last wednesday|last thursday|"
    r"this week|this month|a couple of days ago|two weeks ago|three weeks ago|four weeks ago)\b)",
    flags=re.IGNORECASE,
)

RELATIVE_TIME_PATTERN = re.compile(
    r"\b(?:today|yesterday|tomorrow|last|next|ago|couple of days|weeks? ago|months? ago|days? ago)\b",
    flags=re.IGNORECASE,
)

TEMPORAL_VERB_PATTERN = re.compile(
    r"\b(?:first|before|after|earlier|later|then|finally|ago|previous|next|"
    r"received|bought|met|started|posted|arrived|attended|participated|joined|"
    r"moved|visited|harvested|watered|planted|cancelled|sold|tested|ordered|"
    r"purchased|went|took|decided|mentioned|listened)\b",
    flags=re.IGNORECASE,
)

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "between",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "happened",
    "how",
    "i",
    "in",
    "is",
    "it",
    "last",
    "many",
    "me",
    "my",
    "of",
    "on",
    "or",
    "order",
    "passed",
    "the",
    "three",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", default="", help="Optional predictions file; if provided, only selected chunks are analyzed.")
    parser.add_argument("--scope", default="gold_sources", choices=["gold_sources", "selected", "all_memory"])
    parser.add_argument("--facts_jsonl", required=True)
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument("--cases_md", default="")
    parser.add_argument("--max_cases", type=int, default=12)
    parser.add_argument("--min_overlap", type=int, default=2)
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def content_tokens(text: str) -> Set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2}


def split_sentences(text: str) -> List[str]:
    compact = " ".join(text.split())
    if not compact:
        return []
    parts = re.split(r"(?<=[.!?])\s+|(?:\s+(?=user:|assistant:))", compact)
    return [p.strip() for p in parts if p.strip()]


def source_id_for_memory(memory: Dict) -> str:
    if memory.get("source_memory_id"):
        return str(memory["source_memory_id"])
    mid = str(memory.get("id", ""))
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def classify_question(question: str) -> str:
    q = question.lower()
    if "how many days" in q:
        return "duration_days"
    if "how many weeks" in q:
        return "duration_weeks"
    if "how many months" in q:
        return "duration_months"
    if "which event happened first" in q or "which" in q and " first" in q:
        return "which_first"
    if "order of" in q or "earliest to latest" in q:
        return "ordering"
    if "ago" in q:
        return "relative_ago"
    return "other_temporal"


def build_data_index(data_rows: List[Dict]) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for row in data_rows:
        memory_by_id = {str(m["id"]): m for m in row.get("memory_bank", [])}
        source_to_ids: Dict[str, List[str]] = {}
        for mid, memory in memory_by_id.items():
            source_to_ids.setdefault(source_id_for_memory(memory), []).append(mid)
        out[str(row["qid"])] = {
            "row": row,
            "memory_by_id": memory_by_id,
            "source_to_ids": source_to_ids,
            "gold_sources": {str(x) for x in row.get("meta", {}).get("answer_session_ids", [])},
        }
    return out


def selected_ids_for_sample(sample: Dict, pred: Dict | None, scope: str) -> List[str]:
    if scope == "selected":
        return [str(x) for x in (pred or {}).get("selected_memory_ids", [])]
    if scope == "all_memory":
        return list(sample["memory_by_id"].keys())
    ids: List[str] = []
    for source in sample["gold_sources"]:
        ids.extend(sample["source_to_ids"].get(source, []))
    return ids


def extract_facts_for_memory(qid: str, question: str, memory: Dict, is_gold_source: bool, min_overlap: int) -> List[Dict]:
    q_tokens = content_tokens(question)
    facts: List[Dict] = []
    for sentence_index, sent in enumerate(split_sentences(str(memory.get("text", "")))):
        s_tokens = content_tokens(sent)
        overlap_terms = sorted(q_tokens & s_tokens)
        date_matches = [m.group(0) for m in DATE_PATTERN.finditer(sent)]
        has_relative = bool(RELATIVE_TIME_PATTERN.search(sent))
        has_temporal_verb = bool(TEMPORAL_VERB_PATTERN.search(sent))
        if not date_matches and not has_relative and not has_temporal_verb and len(overlap_terms) < min_overlap:
            continue
        facts.append(
            {
                "qid": qid,
                "source_id": source_id_for_memory(memory),
                "chunk_id": str(memory.get("id", "")),
                "time": int(memory.get("time", 0)),
                "date": memory.get("date", ""),
                "sentence_index": sentence_index,
                "sentence": sent,
                "date_texts": date_matches,
                "has_explicit_date": bool(date_matches),
                "has_relative_time": has_relative,
                "has_temporal_verb": has_temporal_verb,
                "question_overlap": len(overlap_terms),
                "overlap_terms": overlap_terms,
                "is_gold_source": is_gold_source,
            }
        )
    return facts


def summarize(rows: List[Dict]) -> Dict[str, object]:
    n = len(rows)
    return {
        "group": rows[0]["group"] if rows else "empty",
        "n": n,
        "fact_hit_rate": round(sum(float(r["fact_count"] > 0) for r in rows) / n, 4) if n else 0.0,
        "explicit_date_hit_rate": round(sum(float(r["explicit_date_fact_count"] > 0) for r in rows) / n, 4) if n else 0.0,
        "relative_time_hit_rate": round(sum(float(r["relative_time_fact_count"] > 0) for r in rows) / n, 4) if n else 0.0,
        "temporal_verb_hit_rate": round(sum(float(r["temporal_verb_fact_count"] > 0) for r in rows) / n, 4) if n else 0.0,
        "avg_fact_count": round(sum(float(r["fact_count"]) for r in rows) / n, 2) if n else 0.0,
        "avg_explicit_date_fact_count": round(sum(float(r["explicit_date_fact_count"]) for r in rows) / n, 2) if n else 0.0,
    }


def summarize_named(rows: List[Dict], name: str) -> Dict[str, object]:
    renamed = [{**row, "group": name} for row in rows]
    return summarize(renamed)


def short(text: object, width: int = 280) -> str:
    s = " ".join(str(text).split())
    if len(s) <= width:
        return s
    return s[: width - 3].rstrip() + "..."


def render_cases(rows: List[Dict], facts_by_qid: Dict[str, List[Dict]], title: str, max_cases: int) -> List[str]:
    lines = [f"## {title}", ""]
    for idx, row in enumerate(rows[:max_cases], start=1):
        qid = str(row["qid"])
        facts = facts_by_qid.get(qid, [])[:6]
        lines.extend(
            [
                f"### Case {idx}: `{qid}`",
                "",
                f"- Question: **{row['question']}**",
                f"- Answer: `{row['answer']}`",
                f"- Question subtype: `{row['question_subtype']}`",
                f"- Facts: `{row['fact_count']}`, explicit-date facts: `{row['explicit_date_fact_count']}`",
                "",
            ]
        )
        if not facts:
            lines.append("- No facts extracted.")
        for fact in facts:
            lines.extend(
                [
                    f"- `{fact['source_id']}` / `{fact['chunk_id']}` / date_texts=`{', '.join(fact['date_texts']) or 'none'}` / overlap=`{fact['question_overlap']}`",
                    f"  - {short(fact['sentence'])}",
                ]
            )
        lines.append("")
    return lines


def main() -> None:
    args = parse_args()
    data = build_data_index(load_jsonl(Path(args.data)))
    predictions = {str(r["qid"]): r for r in load_jsonl(Path(args.predictions))} if args.predictions else {}

    fact_rows: List[Dict] = []
    detail_rows: List[Dict] = []
    facts_by_qid: Dict[str, List[Dict]] = {}

    for qid, sample in data.items():
        row = sample["row"]
        pred = predictions.get(qid)
        selected_ids = selected_ids_for_sample(sample, pred, args.scope)
        selected_memories = [sample["memory_by_id"][mid] for mid in selected_ids if mid in sample["memory_by_id"]]
        facts: List[Dict] = []
        for memory in selected_memories:
            facts.extend(
                extract_facts_for_memory(
                    qid=qid,
                    question=str(row.get("question", "")),
                    memory=memory,
                    is_gold_source=source_id_for_memory(memory) in sample["gold_sources"],
                    min_overlap=args.min_overlap,
                )
            )
        facts.sort(
            key=lambda f: (
                not bool(f["has_explicit_date"]),
                -int(f["question_overlap"]),
                int(f["time"]),
                str(f["chunk_id"]),
                int(f["sentence_index"]),
            )
        )
        facts_by_qid[qid] = facts
        fact_rows.extend(facts)
        detail_rows.append(
            {
                "group": args.scope,
                "qid": qid,
                "question": row.get("question", ""),
                "answer": row.get("answer", ""),
                "question_subtype": classify_question(str(row.get("question", ""))),
                "selected_memory_count": len(selected_memories),
                "fact_count": len(facts),
                "explicit_date_fact_count": sum(1 for f in facts if f["has_explicit_date"]),
                "relative_time_fact_count": sum(1 for f in facts if f["has_relative_time"]),
                "temporal_verb_fact_count": sum(1 for f in facts if f["has_temporal_verb"]),
                "gold_source_count": len(sample["gold_sources"]),
                "prediction_correct": float((pred or {}).get("judge_correct", 0.0)) if pred else "",
            }
        )

    facts_out = Path(args.facts_jsonl)
    facts_out.parent.mkdir(parents=True, exist_ok=True)
    with facts_out.open("w", encoding="utf-8") as f:
        for fact in fact_rows:
            f.write(json.dumps(fact, ensure_ascii=False) + "\n")

    summary_rows = [summarize(detail_rows)]
    if predictions:
        correct_rows = [row for row in detail_rows if row["prediction_correct"] != "" and float(row["prediction_correct"]) >= 1.0]
        wrong_rows = [row for row in detail_rows if row["prediction_correct"] != "" and float(row["prediction_correct"]) < 1.0]
        summary_rows.append(summarize_named(correct_rows, "correct"))
        summary_rows.append(summarize_named(wrong_rows, "wrong"))
    by_subtype: Dict[str, List[Dict]] = {}
    for row in detail_rows:
        by_subtype.setdefault(str(row["question_subtype"]), []).append({**row, "group": str(row["question_subtype"])})
    for subtype_rows in sorted(by_subtype.values(), key=lambda rs: str(rs[0]["group"])):
        summary_rows.append(summarize(subtype_rows))

    summary_out = Path(args.summary_csv)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with summary_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    for row in summary_rows:
        print(
            f"{row['group']}: n={row['n']} fact_hit={row['fact_hit_rate']} "
            f"explicit_date_hit={row['explicit_date_hit_rate']} avg_facts={row['avg_fact_count']}"
        )
    print(f"[saved] facts={facts_out}")
    print(f"[saved] summary={summary_out}")

    if args.cases_md:
        no_fact = [r for r in detail_rows if int(r["fact_count"]) == 0]
        no_explicit = [r for r in detail_rows if int(r["explicit_date_fact_count"]) == 0]
        many_facts = sorted(detail_rows, key=lambda r: int(r["fact_count"]), reverse=True)
        lines = [
            "# Temporal Fact Extraction Diagnosis",
            "",
            f"- Scope: `{args.scope}`",
            f"- Predictions: `{args.predictions or 'none'}`",
            "",
            "## Summary",
            "",
            "| Group | n | Fact Hit | Explicit Date Hit | Relative Time Hit | Avg Facts | Avg Explicit Date Facts |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in summary_rows:
            lines.append(
                f"| {row['group']} | {row['n']} | {row['fact_hit_rate']} | {row['explicit_date_hit_rate']} | {row['relative_time_hit_rate']} | {row['avg_fact_count']} | {row['avg_explicit_date_fact_count']} |"
            )
        lines.extend(["", *render_cases(no_fact, facts_by_qid, "No Facts Extracted", args.max_cases)])
        lines.extend(render_cases(no_explicit, facts_by_qid, "No Explicit Date Facts Extracted", args.max_cases))
        lines.extend(render_cases(many_facts, facts_by_qid, "Many Extracted Facts", args.max_cases))
        md_out = Path(args.cases_md)
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[saved] cases={md_out}")


if __name__ == "__main__":
    main()
