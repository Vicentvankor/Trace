from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.run_temporal_comparator import MONTHS, WEEKDAYS, add_months, parse_date_text


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "last",
    "many",
    "of",
    "on",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "would",
}

DATE_TEXT_PATTERN = re.compile(
    r"\b(?:"
    r"\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?|"
    r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*(?:,\s*)?(?:\d{4})?|"
    r"today|yesterday|tomorrow|"
    r"this week|last week|next week|this month|last month|next month|this year|last year|next year|"
    r"this past weekend|past weekend|this weekend|last weekend|next weekend|"
    r"last monday|last tuesday|last wednesday|last thursday|last friday|last saturday|last sunday|"
    r"next monday|next tuesday|next wednesday|next thursday|next friday|next saturday|next sunday|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?:day|days|week|weeks|month|months|year|years)\s+ago|"
    r"in\s+(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?:day|days|week|weeks|month|months|year|years)"
    r")\b",
    flags=re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize relative temporal evidence into answerable date phrases.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--scope", default="selected", choices=["selected", "all_memory"])
    parser.add_argument("--min_score", type=float, default=5.0)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2}


def split_evidence_units(text: str) -> list[str]:
    units: list[str] = []
    for line in str(text).splitlines():
        line = line.strip()
        if not line or line.lower().startswith("session date:"):
            continue
        parts = re.split(r"(?<=[.!?])\s+", line)
        units.extend(part.strip() for part in parts if part.strip())
    return units


def parse_month_name_date(text: str) -> datetime | None:
    s = " ".join(str(text).replace(",", " ").split()).lower()
    match = re.search(r"(\d{1,2})\s+([a-z]+)\s+(\d{4})", s)
    if match and match.group(2) in MONTHS:
        return datetime(int(match.group(3)), MONTHS[match.group(2)], int(match.group(1)))
    match = re.search(r"([a-z]+)\s+(\d{1,2})\s+(\d{4})", s)
    if match and match.group(1) in MONTHS:
        return datetime(int(match.group(3)), MONTHS[match.group(1)], int(match.group(2)))
    match = re.search(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", s)
    if match:
        return datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    return None


def parse_memory_base_date(memory: dict[str, Any]) -> datetime | None:
    for candidate in (memory.get("date", ""), memory.get("text", "")):
        parsed = parse_month_name_date(str(candidate))
        if parsed:
            return parsed
    return None


def format_date(date: datetime) -> str:
    return f"{date.day} {date.strftime('%B')} {date.year}"


def format_month(date: datetime) -> str:
    return f"{date.strftime('%B')} {date.year}"


def normalized_relative_phrase(date_text: str, base_date: datetime | None, question: str) -> str:
    text = " ".join(date_text.lower().split())
    q = question.lower()
    if not base_date:
        return date_text

    if text in {"today", "yesterday", "tomorrow"}:
        parsed = safe_parse_date_text(text, base_date)
        return format_date(parsed) if parsed else date_text

    if text in {"this week", "last week", "next week"}:
        direction = {"this week": "the week of", "last week": "the week before", "next week": "the week after"}[text]
        return f"{direction} {format_date(base_date)}"

    if text in {"this month", "last month", "next month"}:
        delta = {"this month": 0, "last month": -1, "next month": 1}[text]
        return format_month(add_months(base_date, delta))

    if text in {"this year", "last year", "next year"}:
        delta = {"this year": 0, "last year": -1, "next year": 1}[text]
        return str(base_date.year + delta)

    if text in {"this past weekend", "past weekend", "last weekend"}:
        return f"the weekend before {format_date(base_date)}"
    if text == "this weekend":
        return f"the weekend of {format_date(base_date)}"
    if text == "next weekend":
        return f"the weekend after {format_date(base_date)}"

    match = re.fullmatch(r"(last|next)\s+([a-z]+)", text)
    if match and match.group(2) in WEEKDAYS:
        relation = "before" if match.group(1) == "last" else "after"
        return f"the {match.group(2).capitalize()} {relation} {format_date(base_date)}"

    if text in WEEKDAYS:
        parsed = safe_parse_date_text(text, base_date)
        return format_date(parsed) if parsed else date_text

    match = re.fullmatch(r"(a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(day|days|week|weeks|month|months|year|years)\s+ago", text)
    if match:
        # Duration questions usually want the duration phrase, while "when" questions
        # need the anchored calendar value.
        if "how long" in q or "how many" in q:
            return text
        if match.group(2).startswith("year") and base_date:
            number = parse_number(match.group(1))
            if number is not None:
                return str(base_date.year - number)
        parsed = safe_parse_date_text(text, base_date)
        return format_date(parsed) if parsed else date_text

    match = re.fullmatch(r"in\s+(a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(day|days|week|weeks|month|months|year|years)", text)
    if match:
        parsed = safe_parse_date_text(text, base_date)
        return format_date(parsed) if parsed else date_text

    parsed = safe_parse_date_text(text, base_date)
    return format_date(parsed) if parsed else date_text


def safe_parse_date_text(date_text: str, base_date: datetime | None) -> datetime | None:
    try:
        return parse_date_text(date_text, base_date)
    except ValueError:
        return None


def parse_number(text: str) -> int | None:
    words = {
        "a": 1,
        "an": 1,
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    s = text.lower()
    if s.isdigit():
        return int(s)
    return words.get(s)


def supported_question(row: dict[str, Any]) -> bool:
    q = str(row.get("question", "")).lower()
    meta = row.get("meta", {}) or {}
    benchmark = str(meta.get("benchmark", ""))
    question_type = str(meta.get("question_type", ""))
    unsupported_temporal_readouts = (
        "how long",
        "how many days",
        "how many weeks",
        "how many months",
        "order of",
        "which event happened first",
        "from first to last",
    )
    direct_date_markers = (
        "when did",
        "when is",
        "when was",
        "what date",
        "which date",
        "which day",
        "on what date",
    )
    if benchmark == "locomo" and str(meta.get("locomo_category", "")) == "2":
        if any(marker in q for marker in unsupported_temporal_readouts):
            return False
        return any(marker in q for marker in direct_date_markers)
    if question_type == "temporal-reasoning":
        # LongMemEval temporal includes duration/order questions; this operator
        # should only answer direct date anchoring questions.
        if any(marker in q for marker in unsupported_temporal_readouts):
            return False
        return any(marker in q for marker in direct_date_markers)
    if question_type and question_type != "locomo-qa":
        return False
    if any(marker in q for marker in unsupported_temporal_readouts):
        return False
    return any(marker in q for marker in direct_date_markers)


def selected_memories(sample: dict[str, Any], fallback: dict[str, Any], scope: str) -> list[dict[str, Any]]:
    memory_by_id = {str(m.get("id", "")): m for m in sample.get("memory_bank", [])}
    if scope == "all_memory":
        return list(memory_by_id.values())
    ids = [str(x) for x in fallback.get("composed_memory_ids") or fallback.get("selected_memory_ids") or []]
    selected = [memory_by_id[mid] for mid in ids if mid in memory_by_id]
    return selected or list(memory_by_id.values())


def candidate_score(question: str, sentence: str, date_text: str) -> float:
    q_tokens = content_tokens(question)
    s_tokens = content_tokens(sentence)
    overlap = len(q_tokens & s_tokens)
    relative_bonus = 2.0 if re.search(r"\b(today|yesterday|tomorrow|last|next|ago|past)\b", date_text, flags=re.I) else 0.0
    return 3.0 * overlap + 2.0 + relative_bonus


def find_prediction(sample: dict[str, Any], fallback: dict[str, Any], scope: str, min_score: float) -> tuple[str | None, dict[str, Any]]:
    question = str(sample.get("question", ""))
    best: tuple[float, str, dict[str, Any], str, str] | None = None
    for memory in selected_memories(sample, fallback, scope):
        base_date = parse_memory_base_date(memory)
        for sentence in split_evidence_units(str(memory.get("text", ""))):
            date_matches = [m.group(0) for m in DATE_TEXT_PATTERN.finditer(sentence)]
            if not date_matches:
                continue
            for date_text in date_matches:
                score = candidate_score(question, sentence, date_text)
                if best is None or score > best[0]:
                    normalized = normalized_relative_phrase(date_text, base_date, question)
                    best = (score, normalized, memory, sentence, date_text)

    if best is None or best[0] < min_score:
        return None, {"operator_used": False, "reason": "no_supported_temporal_evidence"}
    score, normalized, memory, sentence, date_text = best
    return normalized, {
        "operator_used": True,
        "score": round(score, 3),
        "source_id": str(memory.get("id", "")),
        "raw_date_text": date_text,
        "normalized_date_text": normalized,
        "base_date": format_date(parse_memory_base_date(memory)) if parse_memory_base_date(memory) else "",
        "evidence": sentence,
    }


def main() -> None:
    args = parse_args()
    data = {str(row["qid"]): row for row in load_jsonl(Path(args.data))}
    fallback_rows = load_jsonl(Path(args.fallback_predictions))

    out_rows: list[dict[str, Any]] = []
    supported = 0
    used = 0
    for fallback in fallback_rows:
        qid = str(fallback.get("qid", ""))
        sample = data.get(qid)
        row = dict(fallback)
        if not sample:
            out_rows.append(row)
            continue
        if supported_question(sample):
            supported += 1
            pred, info = find_prediction(sample, fallback, args.scope, args.min_score)
            if pred:
                row["prediction"] = pred
                used += 1
            row["relative_time_info"] = info
        else:
            row["relative_time_info"] = {"operator_used": False, "reason": "unsupported_question"}
        row["method"] = "relative_time_normalization_operator"
        out_rows.append(row)

    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {out}")
    print(f"supported={supported} used={used} total={len(out_rows)}")


if __name__ == "__main__":
    main()
