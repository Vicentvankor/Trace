from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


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

MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

NUMBER_WORDS = {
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
    "couple": 2,
    "few": 3,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--facts_jsonl", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument(
        "--relations",
        nargs="+",
        default=[
            "duration_days",
            "duration_weeks",
            "duration_months",
            "relative_days_ago",
            "relative_weeks_ago",
            "relative_months_ago",
            "which_first",
            "which_recent",
            "ordering",
        ],
        choices=[
            "duration_days",
            "duration_weeks",
            "duration_months",
            "relative_days_ago",
            "relative_weeks_ago",
            "relative_months_ago",
            "which_first",
            "which_recent",
            "ordering",
        ],
    )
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
    text = re.sub(r"^(?:day\s+)?(?:i|we)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ?.,")


def relation_type(question: str) -> str:
    q = question.lower()
    if "order of" in q or "from earliest to latest" in q or "from first to last" in q:
        return "ordering"
    if re.search(r"\bfirst,\s*second\b|\bfirst,\s*second\s+and\s+third\b|\bfirst, second and third\b", q):
        return "ordering"
    if "how many days" in q:
        if "ago" in q or ("have passed since" in q and " when " not in q):
            return "relative_days_ago"
        return "duration_days"
    if "how many weeks" in q:
        if "ago" in q or ("have passed since" in q and " when " not in q):
            return "relative_weeks_ago"
        return "duration_weeks"
    if "how many months" in q:
        if "ago" in q or ("have passed since" in q and " when " not in q):
            return "relative_months_ago"
        return "duration_months"
    if "most recently" in q and " or " in q:
        return "which_recent"
    if "which event happened first" in q or (("which" in q or "who" in q or "what" in q) and " first" in q):
        return "which_first"
    return "unsupported"


def quoted_items(text: str) -> List[str]:
    items: List[str] = []
    for match in re.finditer(r"'([^']+)'|\"([^\"]+)\"", text):
        value = clean_slot(match.group(1) or match.group(2) or "")
        if value:
            items.append(value)
    return items


def dedupe_slots(slots: List[str], limit: int = 6) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for slot in slots:
        cleaned = clean_slot(slot)
        key = " ".join(cleaned.lower().split())
        if not key or key in seen:
            continue
        out.append(cleaned)
        seen.add(key)
        if len(out) >= limit:
            break
    return out


def split_event_list(text: str) -> List[str]:
    quoted = quoted_items(text)
    if len(quoted) >= 2:
        return quoted
    normalized = re.sub(r"\b(?:the\s+)?day\s+I\s+", "I ", text, flags=re.IGNORECASE)
    normalized = re.sub(r"\bfrom earliest to latest\b|\bfrom first to last\b", "", normalized, flags=re.IGNORECASE)
    return dedupe_slots(re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", normalized))


def parse_slots(question: str) -> List[str]:
    compact = " ".join(question.split())
    quoted = quoted_items(compact)
    if len(quoted) >= 2 and re.search(r"\b(?:order|first|before|between|recent|which)\b", compact, flags=re.IGNORECASE):
        return dedupe_slots(quoted)

    colon_match = re.search(
        r"\b(?:order|from first to last|from earliest to latest)\b[^:]*:\s*(.+?)(?:\?|$)",
        compact,
        flags=re.IGNORECASE,
    )
    if colon_match:
        slots = split_event_list(colon_match.group(1))
        if len(slots) >= 2:
            return slots

    patterns = [
        r"\bbetween\s+(?:the\s+day\s+)?(.+?)\s+and\s+(?:the\s+day\s+)?(.+?)(?:\?|$)",
        r"\bpassed\s+between\s+(?:the\s+day\s+)?(.+?)\s+and\s+(?:the\s+day\s+)?(.+?)(?:\?|$)",
        r"\bsince\s+(.+?)\s+when\s+(.+?)(?:\?|$)",
        r"\bsince\s+(.+?)\s+by\s+the\s+time\s+(.+?)(?:\?|$)",
        r"\bbeen\s+(.+?)\s+when\s+(?:I|we)\s+(.+?)(?:\?|$)",
        r"\bbefore\s+(.+?)\s+did\s+(?:I|we)\s+(.+?)(?:\?|$)",
        r"\bbefore\s+(.+?)\s+did\s+(.+?)(?:\?|$)",
        r"\btake\s+for\s+me\s+to\s+(.+?)\s+after\s+(.+?)(?:\?|$)",
        r"\btake\s+me\s+to\s+(.+?)\s+after\s+(.+?)(?:\?|$)",
        r"\bwhich event happened first,\s*(.+?)\s+or\s+(.+?)(?:\?|$)",
        r"\bfirst(?:[^,]*)?,\s*(.+?)\s+or\s+(.+?)(?:\?|$)",
        r"\bmost recently,\s*(.+?)\s+or\s+(.+?)(?:\?|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, compact, flags=re.IGNORECASE)
        if match:
            return dedupe_slots([match.group(1), match.group(2)])

    among_match = re.search(r"\bamong\s+(.+?)(?:\?|$)", compact, flags=re.IGNORECASE)
    if among_match and re.search(r"\bfirst\b|\border\b|earliest|latest", compact, flags=re.IGNORECASE):
        slots = split_event_list(among_match.group(1))
        if len(slots) >= 2:
            return slots

    single_patterns = [
        r"\b(?:days|weeks|months)\s+ago\s+did\s+(?:I|we)\s+(.+?)(?:\?|$)",
        r"\b(?:days|weeks|months)\s+ago\s+did\s+(.+?)(?:\?|$)",
        r"\b(?:have|had)\s+passed\s+since\s+(.+?)(?:\?|$)",
    ]
    for pattern in single_patterns:
        match = re.search(pattern, compact, flags=re.IGNORECASE)
        if match:
            return dedupe_slots([match.group(1)], limit=1)
    return []


def parse_memory_date(text: str) -> Optional[datetime]:
    match = re.search(r"(\d{4})/(\d{1,2})/(\d{1,2})", text or "")
    if not match:
        return None
    y, m, d = (int(match.group(i)) for i in range(1, 4))
    return datetime(y, m, d)


def add_months(date: datetime, delta: int) -> datetime:
    month0 = date.month - 1 + delta
    year = date.year + month0 // 12
    month = month0 % 12 + 1
    days_in_month = [31, 29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    day = min(date.day, days_in_month[month - 1])
    return datetime(year, month, day)


def parse_number(text: str) -> Optional[int]:
    text = text.strip().lower()
    if text.isdigit():
        return int(text)
    return NUMBER_WORDS.get(text)


def previous_weekday(base_date: datetime, weekday: int) -> datetime:
    delta = (base_date.weekday() - weekday) % 7
    if delta == 0:
        delta = 7
    return base_date - timedelta(days=delta)


def nearest_weekday(base_date: datetime, weekday: int) -> datetime:
    forward = (weekday - base_date.weekday()) % 7
    backward = (base_date.weekday() - weekday) % 7
    if backward <= forward:
        return base_date - timedelta(days=backward)
    return base_date + timedelta(days=forward)


def parse_date_text(date_text: str, base_date: Optional[datetime]) -> Optional[datetime]:
    s = (date_text or "").strip().lower()
    s = re.sub(r"^(?:about|around|roughly|approximately)\s+", "", s)
    s = re.sub(r"^a\s+couple\s+of\s+", "couple ", s)
    s = re.sub(r"(\d{1,2})(st|nd|rd|th)\b", r"\1", s)
    if not s or s == "not explicit":
        return base_date
    if s == "today":
        return base_date
    if s == "yesterday" and base_date:
        return base_date - timedelta(days=1)
    if s == "tomorrow" and base_date:
        return base_date + timedelta(days=1)
    if base_date:
        if s in {"this week", "this month"}:
            return base_date
        if s == "last week":
            return base_date - timedelta(days=7)
        if s == "next week":
            return base_date + timedelta(days=7)
        if s == "last month":
            return add_months(base_date, -1)
        if s == "next month":
            return add_months(base_date, 1)
        match = re.match(r"(last|next)\s+([a-z]+)$", s)
        if match and match.group(2) in WEEKDAYS:
            weekday = WEEKDAYS[match.group(2)]
            if match.group(1) == "last":
                return previous_weekday(base_date, weekday)
            forward = (weekday - base_date.weekday()) % 7
            if forward == 0:
                forward = 7
            return base_date + timedelta(days=forward)
        if s in WEEKDAYS:
            return nearest_weekday(base_date, WEEKDAYS[s])
        match = re.match(r"(\d+|[a-z]+)\s+(day|days|week|weeks|month|months)\s+ago$", s)
        if match:
            number = parse_number(match.group(1))
            if number is None:
                return None
            unit = match.group(2)
            if unit.startswith("day"):
                return base_date - timedelta(days=number)
            if unit.startswith("week"):
                return base_date - timedelta(days=7 * number)
            return add_months(base_date, -number)
        match = re.match(r"in\s+(\d+|[a-z]+)\s+(day|days|week|weeks|month|months)$", s)
        if match:
            number = parse_number(match.group(1))
            if number is None:
                return None
            unit = match.group(2)
            if unit.startswith("day"):
                return base_date + timedelta(days=number)
            if unit.startswith("week"):
                return base_date + timedelta(days=7 * number)
            return add_months(base_date, number)
    match = re.match(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", s)
    if match:
        return datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    match = re.match(r"(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})", s)
    if match:
        a, b, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if y < 100:
            y += 2000
        return datetime(y, a, b)
    match = re.match(r"([a-z]+)\s+(\d{1,2})(?:,\s*(\d{4}))?", s)
    if match and match.group(1) in MONTHS:
        if not match.group(3) and not base_date:
            return None
        year = int(match.group(3)) if match.group(3) else base_date.year
        return datetime(year, MONTHS[match.group(1)], int(match.group(2)))
    match = re.match(r"(\d{1,2})\s+([a-z]+)(?:\s+(\d{4}))?", s)
    if match and match.group(2) in MONTHS:
        if not match.group(3) and not base_date:
            return None
        year = int(match.group(3)) if match.group(3) else base_date.year
        return datetime(year, MONTHS[match.group(2)], int(match.group(1)))
    return None


def fact_score(fact: Dict, slot_tokens: Set[str], question_tokens: Set[str]) -> float:
    sentence_tokens = content_tokens(str(fact.get("sentence", "")))
    slot_overlap = len(slot_tokens & sentence_tokens)
    question_overlap = len(question_tokens & sentence_tokens)
    phrase_hit = bool(slot_tokens) and slot_tokens <= sentence_tokens
    return (
        5.0 * slot_overlap
        + 1.0 * question_overlap
        + 2.0 * float(bool(fact.get("has_explicit_date")))
        + 1.0 * float(bool(fact.get("has_relative_time")))
        + 0.5 * float(bool(fact.get("has_temporal_verb")))
        + 2.0 * float(phrase_hit)
    )


def best_slot_date(facts: List[Dict], slot: str, question: str, topk: int) -> Tuple[Optional[datetime], Optional[Dict]]:
    slot_tokens = content_tokens(slot)
    question_tokens = content_tokens(question)
    ranked = sorted(facts, key=lambda f: (-fact_score(f, slot_tokens, question_tokens), int(f.get("time", 0))))
    for fact in ranked[:topk]:
        base_date = parse_memory_date(str(fact.get("date", "")))
        date_texts = fact.get("date_texts") or []
        candidates = list(date_texts) if date_texts else ["not explicit"]
        for date_text in candidates:
            parsed = parse_date_text(str(date_text), base_date)
            if parsed:
                return parsed, fact
    return None, ranked[0] if ranked else None


def months_between(a: datetime, b: datetime) -> int:
    return abs((a.year - b.year) * 12 + (a.month - b.month))


def fact_identity(fact: Optional[Dict]) -> str:
    if not fact:
        return ""
    qid = str(fact.get("qid", ""))
    memory_id = str(fact.get("memory_id", "") or fact.get("source_memory_id", ""))
    sentence = " ".join(str(fact.get("sentence", "")).lower().split())
    return f"{qid}|{memory_id}|{sentence[:180]}"


def distinguishable_pair(
    a_date: Optional[datetime],
    b_date: Optional[datetime],
    a_fact: Optional[Dict],
    b_fact: Optional[Dict],
) -> bool:
    """Return whether a temporal comparison exposes executable structure.

    Pairwise ordering is high-risk when both slots map to the same extracted
    fact or to indistinguishable dates.  In that case the typed decoder should
    not override the LLM reader; the evidence code has not reduced temporal
    ambiguity enough to support deterministic decoding.
    """

    if not a_date or not b_date:
        return False
    if fact_identity(a_fact) == fact_identity(b_fact):
        return False
    if a_date.date() == b_date.date():
        return False
    return True


def comparator_prediction(
    question: str,
    facts: List[Dict],
    topk: int,
    enabled_relations: Set[str],
    question_date: str = "",
) -> Tuple[Optional[str], Dict[str, object]]:
    relation = relation_type(question)
    slots = parse_slots(question)
    debug: Dict[str, object] = {"relation": relation, "slots": slots, "used_comparator": False}
    if relation == "unsupported" or relation not in enabled_relations:
        return None, debug

    if relation.startswith("relative_"):
        if len(slots) < 1:
            return None, debug
        reference_date = parse_memory_date(question_date)
        event_date, event_fact = best_slot_date(facts, slots[0], question, topk)
        debug.update(
            {
                "slot_a_date": event_date.date().isoformat() if event_date else "",
                "slot_b_date": reference_date.date().isoformat() if reference_date else "",
                "slot_a_fact": event_fact.get("sentence", "") if event_fact else "",
                "slot_b_fact": "question_date",
            }
        )
        if not event_date or not reference_date:
            return None, debug
        debug["used_comparator"] = True
        delta_days = abs((reference_date - event_date).days)
        if relation == "relative_days_ago":
            return f"{delta_days} days", debug
        if relation == "relative_weeks_ago":
            weeks = round(delta_days / 7)
            return f"{weeks} weeks" if weeks != 1 else "1 week", debug
        if relation == "relative_months_ago":
            months = months_between(reference_date, event_date)
            return f"{months} months" if months != 1 else "1 month", debug
        return None, debug

    if len(slots) < 2:
        return None, debug
    slot_dates: List[Tuple[str, Optional[datetime], Optional[Dict]]] = []
    for slot in slots:
        slot_date, slot_fact = best_slot_date(facts, slot, question, topk)
        slot_dates.append((slot, slot_date, slot_fact))
    a_date, a_fact = slot_dates[0][1], slot_dates[0][2]
    b_date, b_fact = slot_dates[1][1], slot_dates[1][2]
    debug.update(
        {
            "slot_a_date": a_date.date().isoformat() if a_date else "",
            "slot_b_date": b_date.date().isoformat() if b_date else "",
            "slot_a_fact": a_fact.get("sentence", "") if a_fact else "",
            "slot_b_fact": b_fact.get("sentence", "") if b_fact else "",
        }
    )
    if not a_date or not b_date:
        return None, debug
    if relation.startswith("duration_") and fact_identity(a_fact) == fact_identity(b_fact) and a_date.date() == b_date.date():
        debug["rejected_reason"] = "same_fact_duration"
        return None, debug
    if relation in {"which_first", "which_recent"} and not distinguishable_pair(a_date, b_date, a_fact, b_fact):
        debug["rejected_reason"] = "undistinguishable_pair"
        return None, debug
    if relation == "ordering":
        identities = {fact_identity(fact) for _slot, _date, fact in slot_dates if fact}
        dates = {date.date().isoformat() for _slot, date, _fact in slot_dates if date}
        if len(identities) < min(2, len(slots)) or len(dates) < min(2, len(slots)):
            debug["rejected_reason"] = "undistinguishable_ordering"
            return None, debug
    debug["used_comparator"] = True
    if relation == "which_first":
        return (slots[0] if a_date <= b_date else slots[1]), debug
    if relation == "which_recent":
        return (slots[0] if a_date >= b_date else slots[1]), debug
    if relation == "ordering":
        dated = [(slot, date) for slot, date, _fact in slot_dates if date is not None]
        if len(dated) < 2:
            return None, debug
        dated.sort(key=lambda item: item[1])
        return ", ".join(slot for slot, _date in dated), debug
    delta_days = abs((a_date - b_date).days)
    if relation == "duration_days":
        return f"{delta_days} days", debug
    if relation == "duration_weeks":
        weeks = round(delta_days / 7)
        return f"{weeks} weeks" if weeks != 1 else "1 week", debug
    if relation == "duration_months":
        months = months_between(a_date, b_date)
        return f"{months} months" if months != 1 else "1 month", debug
    return None, debug


def main() -> None:
    args = parse_args()
    data_rows = {str(r["qid"]): r for r in load_jsonl(Path(args.data))}
    fallback = {str(r["qid"]): r for r in load_jsonl(Path(args.fallback_predictions))}
    facts_by_qid: Dict[str, List[Dict]] = {}
    for fact in load_jsonl(Path(args.facts_jsonl)):
        facts_by_qid.setdefault(str(fact["qid"]), []).append(fact)

    out_rows: List[Dict] = []
    used = 0
    supported = 0
    enabled_relations = set(args.relations)
    for qid, sample in data_rows.items():
        base = dict(fallback.get(qid, {}))
        if not base:
            base = {"qid": qid, "question": sample.get("question", ""), "gold": sample.get("answer", "")}
        pred, debug = comparator_prediction(
            str(sample.get("question", "")),
            facts_by_qid.get(qid, []),
            args.topk,
            enabled_relations,
            str(sample.get("meta", {}).get("question_date", "")),
        )
        if debug["relation"] != "unsupported":
            supported += 1
        if pred is not None:
            base["prediction"] = pred
            used += 1
        base["method"] = "temporal_comparator_fallback"
        base["comparator_prediction"] = pred or ""
        base["comparator_used"] = bool(pred is not None)
        base["comparator_relation"] = debug.get("relation", "")
        base["comparator_slots"] = debug.get("slots", [])
        base["comparator_slot_a_date"] = debug.get("slot_a_date", "")
        base["comparator_slot_b_date"] = debug.get("slot_b_date", "")
        base["comparator_slot_a_fact"] = debug.get("slot_a_fact", "")
        base["comparator_slot_b_fact"] = debug.get("slot_b_fact", "")
        out_rows.append(base)

    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {out}")
    print(f"supported={supported} comparator_used={used} total={len(out_rows)}")


if __name__ == "__main__":
    main()
