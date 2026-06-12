from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Set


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
    "day",
    "days",
    "did",
    "do",
    "does",
    "event",
    "events",
    "first",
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
    "month",
    "months",
    "my",
    "of",
    "on",
    "or",
    "order",
    "passed",
    "the",
    "time",
    "to",
    "was",
    "week",
    "weeks",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose temporal event-source discovery with hard-negative categories.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--facts_jsonl", required=True)
    parser.add_argument("--topks", nargs="+", default=["1", "2", "4", "8"])
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument("--detail_csv", required=True)
    parser.add_argument("--cases_md", default="")
    parser.add_argument("--max_cases", type=int, default=16)
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def content_tokens(text: str) -> Set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2}


def clean_slot(text: str) -> str:
    text = re.sub(r"^(?:the|my|a|an)\s+", "", str(text).strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ?.,")


def relation_type(question: str) -> str:
    q = question.lower()
    if "how many days" in q:
        return "duration_days"
    if "how many weeks" in q:
        return "duration_weeks"
    if "how many months" in q:
        return "duration_months"
    if "which event happened first" in q or ("which" in q and " first" in q):
        return "which_first"
    if "order of" in q or "earliest to latest" in q:
        return "ordering"
    if "ago" in q:
        return "relative_ago"
    return "other_temporal"


def parse_slots(question: str) -> List[Dict[str, object]]:
    compact = " ".join(str(question).split())
    relation = relation_type(compact)
    slots: List[str] = []
    patterns = [
        r"\bbetween\s+(?:the\s+day\s+)?(.+?)\s+and\s+(?:the\s+day\s+)?(.+?)(?:\?|$)",
        r"\bwhich event happened first,\s*(.+?)\s+or\s+(.+?)(?:\?|$)",
        r"\bfirst,\s*(.+?)\s+or\s+(.+?)(?:\?|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, compact, flags=re.IGNORECASE)
        if match:
            slots = [clean_slot(match.group(1)), clean_slot(match.group(2))]
            break
    if not slots and relation == "ordering":
        match = re.search(r"\border of\s+(.+?)(?:,| from |\?|$)", compact, flags=re.IGNORECASE)
        if match:
            parts = re.split(r"\s*,\s*|\s+and\s+", match.group(1))
            slots = [clean_slot(p) for p in parts if clean_slot(p)]
    if not slots:
        slots = [clean_slot(compact)]
    return [
        {
            "slot_id": f"E{i}",
            "slot_text": slot,
            "slot_tokens": sorted(content_tokens(slot)),
            "relation": relation,
        }
        for i, slot in enumerate(slots[:6], start=1)
    ]


def fact_sentence_tokens(fact: Dict) -> Set[str]:
    return content_tokens(str(fact.get("sentence", "")))


def fact_dates(fact: Dict) -> Set[str]:
    return {str(x).lower() for x in fact.get("date_texts", []) if str(x).strip()}


def fact_score(fact: Dict, slot_tokens: Set[str], question_tokens: Set[str]) -> float:
    s_tokens = fact_sentence_tokens(fact)
    slot_overlap = len(slot_tokens & s_tokens)
    question_overlap = len(question_tokens & s_tokens)
    return (
        6.0 * slot_overlap
        + 0.8 * question_overlap
        + 2.0 * float(bool(fact.get("has_explicit_date")))
        + 1.0 * float(bool(fact.get("has_relative_time")))
        + 0.7 * float(bool(fact.get("has_temporal_verb")))
        + 0.2 * int(fact.get("question_overlap", 0))
        + 0.0001 * int(fact.get("time", 0))
    )


def negative_category(top_fact: Dict | None, slot_tokens: Set[str], gold_facts: List[Dict]) -> str:
    if not top_fact:
        return "no_candidate"
    top_tokens = fact_sentence_tokens(top_fact)
    top_dates = fact_dates(top_fact)
    gold_dates = set().union(*(fact_dates(f) for f in gold_facts)) if gold_facts else set()
    gold_tokens = set().union(*(fact_sentence_tokens(f) for f in gold_facts)) if gold_facts else set()

    slot_overlap = len(slot_tokens & top_tokens)
    shares_gold_date = bool(top_dates & gold_dates)
    shares_gold_topic = bool(top_tokens & gold_tokens)
    if slot_overlap > 0 and shares_gold_date:
        return "same_event_and_date_wrong_source"
    if slot_overlap > 0:
        return "same_event_wrong_date_or_source"
    if shares_gold_date:
        return "same_date_wrong_event"
    if shares_gold_topic:
        return "same_topic_wrong_event"
    if bool(top_fact.get("has_explicit_date")) or bool(top_fact.get("has_temporal_verb")):
        return "temporal_distractor"
    return "other_distractor"


def summarize(rows: List[Dict], group: str, topk: int) -> Dict[str, object]:
    n = len(rows)
    return {
        "group": group,
        "topk": topk,
        "n": n,
        "slot_hit_rate": round(sum(float(r["slot_hit"]) for r in rows) / n, 4) if n else 0.0,
        "sample_all_slots_hit_rate": round(
            sum(float(r["sample_all_slots_hit"]) for r in rows if r["slot_index"] == 1)
            / max(1, sum(1 for r in rows if r["slot_index"] == 1)),
            4,
        ),
        "avg_top_score": round(sum(float(r["top_score"]) for r in rows) / n, 3) if n else 0.0,
    }


def short(text: object, width: int = 260) -> str:
    s = " ".join(str(text).split())
    if len(s) <= width:
        return s
    return s[: width - 3].rstrip() + "..."


def main() -> None:
    args = parse_args()
    data_rows = {str(r["qid"]): r for r in load_jsonl(Path(args.data))}
    facts_by_qid: Dict[str, List[Dict]] = {}
    for fact in load_jsonl(Path(args.facts_jsonl)):
        facts_by_qid.setdefault(str(fact["qid"]), []).append(fact)

    topks = [int(x) for x in args.topks]
    detail_rows: List[Dict[str, object]] = []

    for qid, sample in data_rows.items():
        question = str(sample.get("question", ""))
        question_tokens = content_tokens(question)
        gold_sources = {str(x) for x in sample.get("meta", {}).get("answer_session_ids", [])}
        facts = facts_by_qid.get(qid, [])
        gold_facts = [f for f in facts if str(f.get("source_id", "")) in gold_sources]
        slots = parse_slots(question)
        ranked_by_slot: List[List[Dict]] = []
        for slot in slots:
            slot_tokens = set(str(x) for x in slot["slot_tokens"])
            ranked = sorted(
                facts,
                key=lambda f: (
                    -fact_score(f, slot_tokens, question_tokens),
                    int(f.get("time", 0)),
                    str(f.get("chunk_id", "")),
                    int(f.get("sentence_index", 0)),
                ),
            )
            ranked_by_slot.append(ranked)

        for topk in topks:
            slot_hits: List[bool] = []
            temp_rows: List[Dict[str, object]] = []
            for slot_index, (slot, ranked) in enumerate(zip(slots, ranked_by_slot), start=1):
                slot_tokens = set(str(x) for x in slot["slot_tokens"])
                top = ranked[:topk]
                top_sources = {str(f.get("source_id", "")) for f in top}
                hit = bool(top_sources & gold_sources)
                slot_hits.append(hit)
                top_fact = top[0] if top else None
                top_score = fact_score(top_fact, slot_tokens, question_tokens) if top_fact else 0.0
                temp_rows.append(
                    {
                        "qid": qid,
                        "question": question,
                        "answer": sample.get("answer", ""),
                        "relation": slot["relation"],
                        "topk": topk,
                        "slot_index": slot_index,
                        "num_slots": len(slots),
                        "slot_id": slot["slot_id"],
                        "slot_text": slot["slot_text"],
                        "slot_tokens": " ".join(str(x) for x in slot["slot_tokens"]),
                        "slot_hit": 1.0 if hit else 0.0,
                        "top_sources": " ".join(sorted(top_sources)),
                        "gold_sources": " ".join(sorted(gold_sources)),
                        "top_source": str(top_fact.get("source_id", "")) if top_fact else "",
                        "top_chunk": str(top_fact.get("chunk_id", "")) if top_fact else "",
                        "top_score": round(top_score, 4),
                        "top_dates": " ".join(sorted(fact_dates(top_fact))) if top_fact else "",
                        "negative_category": "" if hit else negative_category(top_fact, slot_tokens, gold_facts),
                        "top_sentence": str(top_fact.get("sentence", "")) if top_fact else "",
                    }
                )
            all_hit = bool(slot_hits) and all(slot_hits)
            for row in temp_rows:
                row["sample_all_slots_hit"] = 1.0 if all_hit else 0.0
                detail_rows.append(row)

    summary_rows: List[Dict[str, object]] = []
    for topk in topks:
        rows = [r for r in detail_rows if int(r["topk"]) == topk]
        summary_rows.append(summarize(rows, "overall", topk))
        by_relation: Dict[str, List[Dict]] = {}
        for row in rows:
            by_relation.setdefault(str(row["relation"]), []).append(row)
        for relation, rel_rows in sorted(by_relation.items()):
            summary_rows.append(summarize(rel_rows, relation, topk))

    summary_out = Path(args.summary_csv)
    detail_out = Path(args.detail_csv)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    detail_out.parent.mkdir(parents=True, exist_ok=True)
    with summary_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    with detail_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    for row in summary_rows:
        if row["group"] == "overall":
            print(
                f"overall@{row['topk']}: slot_hit={row['slot_hit_rate']} "
                f"all_slots={row['sample_all_slots_hit_rate']} n_slots={row['n']}"
            )
    print(f"[saved] summary={summary_out}")
    print(f"[saved] detail={detail_out}")

    if args.cases_md:
        rows = [r for r in detail_rows if int(r["topk"]) == max(topks) and float(r["slot_hit"]) < 1.0]
        by_cat: Dict[str, List[Dict]] = {}
        for row in rows:
            by_cat.setdefault(str(row["negative_category"]), []).append(row)
        lines = [
            "# Temporal Event-Source Discovery Hard Negatives",
            "",
            f"- Data: `{args.data}`",
            f"- Facts: `{args.facts_jsonl}`",
            f"- Cases shown at topk={max(topks)}",
            "",
            "## Negative Categories",
            "",
        ]
        for cat, cat_rows in sorted(by_cat.items(), key=lambda x: (-len(x[1]), x[0])):
            lines.append(f"- `{cat}`: {len(cat_rows)}")
        for cat, cat_rows in sorted(by_cat.items(), key=lambda x: (-len(x[1]), x[0])):
            lines.extend(["", f"## {cat}", ""])
            for idx, row in enumerate(cat_rows[: args.max_cases], start=1):
                lines.extend(
                    [
                        f"### Case {idx}: `{row['qid']}` / `{row['slot_id']}`",
                        "",
                        f"- Question: **{row['question']}**",
                        f"- Slot: `{row['slot_text']}`",
                        f"- Gold sources: `{row['gold_sources']}`",
                        f"- Top sources: `{row['top_sources']}`",
                        f"- Top source: `{row['top_source']}` / dates=`{row['top_dates']}` / score=`{row['top_score']}`",
                        f"- Top sentence: {short(row['top_sentence'])}",
                        "",
                    ]
                )
        md = Path(args.cases_md)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[saved] cases={md}")


if __name__ == "__main__":
    main()
