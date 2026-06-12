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
    "did",
    "do",
    "does",
    "event",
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
    "time",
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
    parser.add_argument("--facts_jsonl", required=True)
    parser.add_argument("--predictions", default="")
    parser.add_argument("--topks", nargs="+", default=["1", "2", "4"])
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


def tokenize(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def content_tokens(text: str) -> Set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2}


def clean_slot(text: str) -> str:
    text = re.sub(r"^(?:the|my|a|an)\s+", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ?.,")


def classify_relation(question: str) -> str:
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
    compact = " ".join(question.split())
    relation = classify_relation(compact)
    slots: List[str] = []

    patterns = [
        r"\bbetween\s+(?:the\s+day\s+)?(.+?)\s+and\s+(?:the\s+day\s+)?(.+?)(?:\?|$)",
        r"\bfirst,\s*(.+?)\s+or\s+(.+?)(?:\?|$)",
        r"\bfirst,\s*(.+?)\s+or\s+(.+?)(?:\?|$)",
        r"\bfirst,\s*(.+?)\s+or\s+(.+?)(?:\?|$)",
        r"\bwhich event happened first,\s*(.+?)\s+or\s+(.+?)(?:\?|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, compact, flags=re.IGNORECASE)
        if match:
            slots = [clean_slot(match.group(1)), clean_slot(match.group(2))]
            break

    if not slots and relation == "ordering":
        match = re.search(r"\border of\s+(.+?)(?:,| from |\\?|$)", compact, flags=re.IGNORECASE)
        if match:
            raw = match.group(1)
            parts = re.split(r"\s*,\s*|\s+and\s+", raw)
            slots = [clean_slot(p) for p in parts if clean_slot(p)]

    if not slots and relation == "relative_ago":
        match = re.search(r"\b(?:did I|I)\s+(.+?)(?:\?|$)", compact, flags=re.IGNORECASE)
        if match:
            slots = [clean_slot(match.group(1))]

    if not slots:
        slots = [clean_slot(compact)]

    out = []
    for idx, slot in enumerate(slots[:6], start=1):
        out.append(
            {
                "slot_id": f"E{idx}",
                "slot_text": slot,
                "slot_tokens": sorted(content_tokens(slot)),
                "relation": relation,
            }
        )
    return out


def load_gold_sources(path: Path) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[str(row["qid"])] = {str(x) for x in row.get("meta", {}).get("answer_session_ids", [])}
    return out


def fact_slot_score(fact: Dict, slot_tokens: Set[str], question_tokens: Set[str]) -> float:
    fact_tokens = set(str(x) for x in fact.get("overlap_terms", []))
    sentence_tokens = content_tokens(str(fact.get("sentence", "")))
    slot_overlap = len(slot_tokens & sentence_tokens)
    question_overlap = len(question_tokens & sentence_tokens)
    return (
        5.0 * slot_overlap
        + 1.0 * question_overlap
        + 2.0 * float(bool(fact.get("has_explicit_date")))
        + 1.0 * float(bool(fact.get("has_relative_time")))
        + 0.5 * float(bool(fact.get("has_temporal_verb")))
        + 0.2 * len(fact_tokens)
    )


def summarize(rows: List[Dict], group: str, topk: int) -> Dict[str, object]:
    n = len(rows)
    return {
        "group": group,
        "topk": topk,
        "n": n,
        "all_slots_hit_rate": round(sum(float(r["all_slots_hit"]) for r in rows) / n, 4) if n else 0.0,
        "any_slot_hit_rate": round(sum(float(r["any_slot_hit"]) for r in rows) / n, 4) if n else 0.0,
        "mean_slot_hit_rate": round(sum(float(r["slot_hit_rate"]) for r in rows) / n, 4) if n else 0.0,
        "avg_slots": round(sum(float(r["num_slots"]) for r in rows) / n, 2) if n else 0.0,
    }


def short(text: object, width: int = 260) -> str:
    s = " ".join(str(text).split())
    if len(s) <= width:
        return s
    return s[: width - 3].rstrip() + "..."


def main() -> None:
    args = parse_args()
    data_rows = {str(r["qid"]): r for r in load_jsonl(Path(args.data))}
    gold_sources = load_gold_sources(Path(args.data))
    pred_rows = {str(r["qid"]): r for r in load_jsonl(Path(args.predictions))} if args.predictions else {}
    topks = [int(x) for x in args.topks]

    facts_by_qid: Dict[str, List[Dict]] = {}
    for fact in load_jsonl(Path(args.facts_jsonl)):
        facts_by_qid.setdefault(str(fact["qid"]), []).append(fact)

    output_rows: List[Dict[str, object]] = []
    case_rows: List[Dict] = []
    for topk in topks:
        detail: List[Dict] = []
        for qid, sample in data_rows.items():
            question = str(sample.get("question", ""))
            question_tokens = content_tokens(question)
            slots = parse_slots(question)
            facts = facts_by_qid.get(qid, [])
            gold = gold_sources.get(qid, set())
            slot_results = []
            for slot in slots:
                slot_tokens = set(str(x) for x in slot["slot_tokens"])
                ranked = sorted(
                    facts,
                    key=lambda f: (
                        -fact_slot_score(f, slot_tokens, question_tokens),
                        int(f.get("time", 0)),
                        str(f.get("chunk_id", "")),
                    ),
                )
                top = ranked[:topk]
                top_sources = {str(f.get("source_id", "")) for f in top}
                hit = bool(gold & top_sources)
                slot_results.append(
                    {
                        **slot,
                        "hit": hit,
                        "top_sources": sorted(top_sources),
                        "top_facts": top[:3],
                    }
                )
            num_slots = len(slot_results)
            hit_count = sum(1 for r in slot_results if r["hit"])
            pred = pred_rows.get(qid, {})
            row = {
                "qid": qid,
                "question": question,
                "answer": sample.get("answer", ""),
                "relation": slots[0]["relation"] if slots else "unknown",
                "topk": topk,
                "num_slots": num_slots,
                "slot_hit_rate": hit_count / num_slots if num_slots else 0.0,
                "all_slots_hit": 1.0 if num_slots and hit_count == num_slots else 0.0,
                "any_slot_hit": 1.0 if hit_count else 0.0,
                "prediction_correct": float(pred.get("judge_correct", 0.0)) if pred else "",
                "slot_results": slot_results,
            }
            detail.append(row)
            if topk == max(topks):
                case_rows.append(row)

        output_rows.append(summarize(detail, "all", topk))
        if pred_rows:
            correct = [r for r in detail if r["prediction_correct"] != "" and float(r["prediction_correct"]) >= 1.0]
            wrong = [r for r in detail if r["prediction_correct"] != "" and float(r["prediction_correct"]) < 1.0]
            output_rows.append(summarize(correct, "correct", topk))
            output_rows.append(summarize(wrong, "wrong", topk))
        by_relation: Dict[str, List[Dict]] = {}
        for row in detail:
            by_relation.setdefault(str(row["relation"]), []).append(row)
        for relation, rows in sorted(by_relation.items()):
            output_rows.append(summarize(rows, relation, topk))

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)

    for row in output_rows:
        if row["group"] in {"all", "correct", "wrong"}:
            print(
                f"{row['group']}@{row['topk']}: all_slots={row['all_slots_hit_rate']} "
                f"any_slot={row['any_slot_hit_rate']} mean_slot={row['mean_slot_hit_rate']}"
            )
    print(f"[saved] {out}")

    if args.cases_md:
        failures = [r for r in case_rows if not r["all_slots_hit"]]
        failures.sort(key=lambda r: (float(r["slot_hit_rate"]), str(r["relation"]), str(r["qid"])))
        lines = [
            "# Temporal Event Slot Ranking Diagnosis",
            "",
            f"- Facts: `{args.facts_jsonl}`",
            f"- Top-k for cases: `{max(topks)}`",
            "",
            "## Summary",
            "",
            "| Group | Top-k | n | All Slots Hit | Any Slot Hit | Mean Slot Hit |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in output_rows:
            if row["group"] in {"all", "correct", "wrong"}:
                lines.append(
                    f"| {row['group']} | {row['topk']} | {row['n']} | {row['all_slots_hit_rate']} | {row['any_slot_hit_rate']} | {row['mean_slot_hit_rate']} |"
                )
        lines.extend(["", "## Slot Miss Cases", ""])
        for idx, row in enumerate(failures[: args.max_cases], start=1):
            lines.extend(
                [
                    f"### Case {idx}: `{row['qid']}`",
                    "",
                    f"- Relation: `{row['relation']}`",
                    f"- Question: **{row['question']}**",
                    f"- Answer: `{row['answer']}`",
                    f"- Slot hit rate: `{row['slot_hit_rate']}`",
                    "",
                ]
            )
            for slot in row["slot_results"]:
                lines.append(
                    f"- {slot['slot_id']} `{slot['slot_text']}` hit=`{slot['hit']}` top_sources=`{', '.join(slot['top_sources'])}`"
                )
                for fact in slot["top_facts"][:2]:
                    lines.append(f"  - {short(fact.get('sentence', ''))}")
            lines.append("")
        md = Path(args.cases_md)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[saved] {md}")


if __name__ == "__main__":
    main()
