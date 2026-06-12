from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, List

from src.dataset_loader import MemoryItem


@dataclass(frozen=True)
class TraceRateDistortionSelection:
    """Selected evidence plus an auditable rate-distortion decision trace."""

    selected: list[MemoryItem]
    trace: dict[str, Any]


def select_full_context(memory_bank: List[MemoryItem]) -> List[MemoryItem]:
    return sorted(memory_bank, key=lambda m: m.time)


def select_recency_topk(memory_bank: List[MemoryItem], k: int) -> List[MemoryItem]:
    if k <= 0:
        return []
    recent = sorted(memory_bank, key=lambda m: m.time, reverse=True)[:k]
    return sorted(recent, key=lambda m: m.time)


def _take_ranked_under_token_budget(
    ranked: List[MemoryItem],
    token_budget: int,
    min_items: int = 0,
) -> List[MemoryItem]:
    """Take ranked memories greedily while respecting an estimated token budget."""
    if token_budget <= 0:
        return []

    selected: List[MemoryItem] = []
    used = 0
    for m in ranked:
        cost = max(1, int(m.tokens))
        if used + cost <= token_budget:
            selected.append(m)
            used += cost
        if used >= token_budget and len(selected) >= min_items:
            break
    return sorted(selected, key=lambda m: m.time)


def select_recency_token_budget(memory_bank: List[MemoryItem], token_budget: int) -> List[MemoryItem]:
    ranked = sorted(memory_bank, key=lambda m: m.time, reverse=True)
    return _take_ranked_under_token_budget(ranked, token_budget)


@lru_cache(maxsize=20000)
def _tokenize_cached(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", text.lower()))


def _tokenize(text: str) -> List[str]:
    return list(_tokenize_cached(text))


def _token_set(text: str) -> set[str]:
    return set(_tokenize(text))


_STOPWORDS = {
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
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
}


def _content_token_set(text: str) -> set[str]:
    return {t for t in _tokenize(text) if t not in _STOPWORDS and len(t) > 1}


_TEMPORAL_DATE_PATTERN = re.compile(
    r"\b(?:\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?|"
    r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*(?:\s+\d{4})?|"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(?:today|yesterday|tomorrow|last week|next week|last month|next month|"
    r"last friday|last saturday|last sunday|last monday|last tuesday|last wednesday|last thursday|"
    r"this week|this month|a couple of days ago|two weeks ago|three weeks ago|four weeks ago))\b",
    flags=re.IGNORECASE,
)

_TEMPORAL_VERB_PATTERN = re.compile(
    r"\b(?:first|before|after|earlier|later|then|finally|ago|previous|next|"
    r"received|bought|met|started|posted|arrived|attended|participated|joined|"
    r"moved|visited|harvested|watered|planted|cancelled|sold|tested|ordered|"
    r"purchased|went|took|decided|mentioned|listened|helped|prepared|picked|"
    r"shipped|delivered|booked|reserved|visited)\b",
    flags=re.IGNORECASE,
)

_TEMPORAL_SLOT_GENERIC = {
    "after",
    "ago",
    "before",
    "day",
    "days",
    "did",
    "event",
    "events",
    "first",
    "happened",
    "last",
    "week",
    "weeks",
    "month",
    "months",
    "passed",
    "order",
    "since",
    "time",
    "when",
}

_TEMPORAL_NUMBER_WORDS = {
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

_TEMPORAL_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def _clean_temporal_slot(text: str) -> str:
    text = re.sub(r"^(?:the|my|a|an)\s+", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"^(?:day\s+)?(?:i|we)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ?.,")


def _temporal_slot_tokens(text: str) -> set[str]:
    return {
        t
        for t in _content_token_set(text)
        if t not in _TEMPORAL_SLOT_GENERIC and len(t) > 2
    }


def _quoted_temporal_items(text: str) -> list[str]:
    items: list[str] = []
    for match in re.finditer(r"'([^']+)'|\"([^\"]+)\"", text):
        value = match.group(1) or match.group(2) or ""
        value = _clean_temporal_slot(value)
        if value:
            items.append(value)
    return items


def _dedupe_temporal_slots(slots: list[str], limit: int = 6) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for slot in slots:
        cleaned = _clean_temporal_slot(slot)
        key = " ".join(cleaned.lower().split())
        if not key or key in seen:
            continue
        if len(_temporal_slot_tokens(cleaned)) == 0 and len(cleaned.split()) < 2:
            continue
        out.append(cleaned)
        seen.add(key)
        if len(out) >= limit:
            break
    return out


def _split_temporal_event_list(text: str) -> list[str]:
    quoted = _quoted_temporal_items(text)
    if len(quoted) >= 2:
        return quoted
    normalized = re.sub(r"\b(?:the\s+)?day\s+I\s+", "I ", text, flags=re.IGNORECASE)
    normalized = re.sub(r"\bfrom earliest to latest\b|\bfrom first to last\b", "", normalized, flags=re.IGNORECASE)
    parts = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", normalized)
    return _dedupe_temporal_slots(parts)


def _parse_temporal_slots(question: str) -> list[str]:
    compact = " ".join(str(question).split())
    quoted = _quoted_temporal_items(compact)
    if len(quoted) >= 2 and re.search(r"\b(?:order|first|before|between|recent|which)\b", compact, flags=re.IGNORECASE):
        return _dedupe_temporal_slots(quoted)

    colon_match = re.search(
        r"\b(?:order|from first to last|from earliest to latest)\b[^:]*:\s*(.+?)(?:\?|$)",
        compact,
        flags=re.IGNORECASE,
    )
    if colon_match:
        slots = _split_temporal_event_list(colon_match.group(1))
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
            return _dedupe_temporal_slots([match.group(1), match.group(2)])

    among_match = re.search(r"\bamong\s+(.+?)(?:\?|$)", compact, flags=re.IGNORECASE)
    if among_match and re.search(r"\bfirst\b|\border\b|earliest|latest", compact, flags=re.IGNORECASE):
        slots = _split_temporal_event_list(among_match.group(1))
        if len(slots) >= 2:
            return slots

    match = re.search(r"\border of\s+(.+?)(?:,| from |\?|$)", compact, flags=re.IGNORECASE)
    if match:
        slots = _split_temporal_event_list(match.group(1))
        if len(slots) >= 2:
            return slots[:4]

    single_patterns = [
        r"\b(?:days|weeks|months)\s+ago\s+did\s+(?:I|we)\s+(.+?)(?:\?|$)",
        r"\b(?:days|weeks|months)\s+ago\s+did\s+(.+?)(?:\?|$)",
        r"\b(?:have|had)\s+passed\s+since\s+(.+?)(?:\?|$)",
        r"\b(?:did I|I)\s+(.+?)(?:\?|$)",
    ]
    for pattern in single_patterns:
        match = re.search(pattern, compact, flags=re.IGNORECASE)
        if match:
            slots = _dedupe_temporal_slots([match.group(1)], limit=1)
            if slots:
                return slots
    return []


def _parse_source_date(date_text: str) -> datetime | None:
    match = re.search(r"(\d{4})/(\d{1,2})/(\d{1,2})", date_text or "")
    if not match:
        return None
    return datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _add_months(date: datetime, delta: int) -> datetime:
    month0 = date.month - 1 + delta
    year = date.year + month0 // 12
    month = month0 % 12 + 1
    days_in_month = [31, 29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return datetime(year, month, min(date.day, days_in_month[month - 1]))


def _parse_temporal_number(text: str) -> int | None:
    text = text.strip().lower()
    if text.isdigit():
        return int(text)
    return _TEMPORAL_NUMBER_WORDS.get(text)


def _previous_weekday(base_date: datetime, weekday: int) -> datetime:
    delta = (base_date.weekday() - weekday) % 7
    if delta == 0:
        delta = 7
    return base_date - timedelta(days=delta)


def _nearest_weekday(base_date: datetime, weekday: int) -> datetime:
    forward = (weekday - base_date.weekday()) % 7
    backward = (base_date.weekday() - weekday) % 7
    if backward <= forward:
        return base_date - timedelta(days=backward)
    return base_date + timedelta(days=forward)


def _question_anchor_date(question: str, question_date: str = "") -> datetime | None:
    base_date = _parse_source_date(question_date)
    if not base_date:
        return None
    q = " ".join(str(question).lower().split())
    if "today" in q:
        return base_date
    if "yesterday" in q:
        return base_date - timedelta(days=1)
    if "last week" in q:
        return base_date - timedelta(days=7)
    if "last month" in q:
        return _add_months(base_date, -1)
    if "past weekend" in q:
        return _previous_weekday(base_date, 5)
    match = re.search(r"\b(last|next)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", q)
    if match:
        weekday = _TEMPORAL_WEEKDAYS[match.group(2)]
        if match.group(1) == "last":
            return _previous_weekday(base_date, weekday)
        forward = (weekday - base_date.weekday()) % 7
        return base_date + timedelta(days=forward or 7)
    match = re.search(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", q)
    if match:
        return _nearest_weekday(base_date, _TEMPORAL_WEEKDAYS[match.group(1)])
    match = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|couple|few)\s+(day|days|week|weeks|month|months)\s+ago\b", q)
    if match:
        number = _parse_temporal_number(match.group(1))
        if number is None:
            return None
        unit = match.group(2)
        if unit.startswith("day"):
            return base_date - timedelta(days=number)
        if unit.startswith("week"):
            return base_date - timedelta(days=7 * number)
        return _add_months(base_date, -number)
    return None


def _relevance_score(question: str, memory_text: str) -> float:
    q = _tokenize(question)
    m = _tokenize(memory_text)
    if not q or not m:
        return 0.0
    qset = set(q)
    mset = set(m)
    overlap = len(qset & mset)
    # Jaccard-like normalized overlap.
    denom = len(qset | mset)
    return overlap / max(1, denom)


def _split_sentences(text: str) -> list[str]:
    compact = " ".join(str(text).split())
    if not compact:
        return []
    parts = re.split(r"(?<=[.!?])\s+|(?:\s+(?=user:|assistant:))", compact)
    return [p.strip() for p in parts if p.strip()]


_PREFERENCE_CUE_PATTERN = re.compile(
    r"\b(?:prefer|preference|favorite|favourite|like|love|enjoy|interested in|"
    r"looking for|want|need|recommend|suggest|tailored|compatible|specific|"
    r"advanced|high-quality|quality|views?|rooftop|balcony|language|spanish|"
    r"french|adobe|premiere|sony|healthcare|medical|deep learning)\b",
    flags=re.IGNORECASE,
)


_PREFERENCE_GENERIC_TOKENS = {
    "about",
    "advice",
    "any",
    "around",
    "been",
    "can",
    "choose",
    "could",
    "current",
    "extra",
    "feeling",
    "find",
    "for",
    "happening",
    "interesting",
    "like",
    "me",
    "might",
    "more",
    "need",
    "new",
    "one",
    "recommend",
    "recommendation",
    "recommendations",
    "resources",
    "should",
    "some",
    "something",
    "suggest",
    "suggestion",
    "suggestions",
    "sure",
    "that",
    "thinking",
    "this",
    "tonight",
    "upcoming",
    "would",
    "you",
}


_PREFERENCE_DOMAIN_EXPANSIONS = {
    frozenset({"coffee", "creamer"}): {
        "almond",
        "creamer",
        "honey",
        "milk",
        "sugar",
        "sweetener",
        "vanilla",
    },
    frozenset({"show", "movie", "watch"}): {
        "comedy",
        "comedian",
        "netflix",
        "special",
        "stand",
        "storytelling",
    },
    frozenset({"cocktail", "drink"}): {
        "cocktail",
        "drink",
        "gin",
        "hendrick",
        "mixology",
        "pimm",
        "summer",
    },
    frozenset({"cookie", "cookies"}): {
        "baking",
        "chocolate",
        "cookie",
        "cookies",
        "sugar",
        "turbinado",
    },
    frozenset({"commute", "work"}): {
        "audiobook",
        "commute",
        "history",
        "podcast",
        "science",
        "true",
    },
    frozenset({"meal", "prep", "recipe", "recipes"}): {
        "healthy",
        "meal",
        "protein",
        "quinoa",
        "recipe",
        "roasted",
        "vegetables",
    },
    frozenset({"accessories", "photography", "setup"}): {
        "accessories",
        "camera",
        "flash",
        "gear",
        "photography",
        "sony",
    },
    frozenset({"publication", "publications", "conference", "conferences"}): {
        "ai",
        "conference",
        "deep",
        "healthcare",
        "image",
        "learning",
        "medical",
        "publication",
    },
    frozenset({"connected", "colleagues"}): {
        "collaboration",
        "colleagues",
        "remote",
        "social",
        "team",
        "virtual",
    },
}


_PERSONAL_FACT_GENERIC_TOKENS = {
    "about",
    "can",
    "could",
    "did",
    "do",
    "does",
    "how",
    "long",
    "many",
    "much",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}

_ASSISTANT_RECALL_GENERIC_TOKENS = {
    "about",
    "after",
    "again",
    "back",
    "can",
    "chat",
    "clarify",
    "conversation",
    "could",
    "did",
    "discussion",
    "do",
    "earlier",
    "going",
    "looking",
    "mentioned",
    "previous",
    "previously",
    "provided",
    "recall",
    "recommend",
    "recommended",
    "remember",
    "remind",
    "said",
    "suggested",
    "that",
    "through",
    "told",
    "was",
    "were",
    "what",
    "when",
    "which",
    "wondering",
    "wrote",
    "you",
}


_ASSISTANT_ANSWER_VALUE_PATTERN = re.compile(
    r"(?:\b\d+(?:[:./-]\d+)*\b|\"[^\"]+\"|'[^']+'|"
    r"\b(?:chapter|book|song|brand|dish|move|name|title|year|date|called|wearing|named)\b)",
    flags=re.IGNORECASE,
)


_ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
}


def _requested_ordinal(question: str) -> int | None:
    q = str(question).lower()
    match = re.search(r"\b(\d+)(?:st|nd|rd|th)\b", q)
    if match:
        return int(match.group(1))
    for word, value in _ORDINAL_WORDS.items():
        if re.search(rf"\b{word}\b", q):
            return value
    return None


def _assistant_recall_phrase_bonus(question: str, text: str) -> float:
    q_tokens = _tokenize(question)
    normalized_text = " ".join(str(text).lower().split())
    best = 0.0
    for n in (6, 5, 4, 3):
        for i in range(0, max(0, len(q_tokens) - n + 1)):
            phrase_tokens = q_tokens[i : i + n]
            content_hits = [
                t
                for t in phrase_tokens
                if t not in _STOPWORDS and t not in _ASSISTANT_RECALL_GENERIC_TOKENS and len(t) > 2
            ]
            if len(content_hits) < 2:
                continue
            phrase = " ".join(phrase_tokens)
            if phrase in normalized_text:
                best = max(best, min(2.4, 0.4 * n))
    return best


_PERSONAL_FACT_CUE_PATTERN = re.compile(
    r"\b(?:i am|i'm|i was|i have|i've|i had|my|me|mine|graduated|degree|"
    r"commute|work|job|office|school|university|college|live|moved|bought|"
    r"purchased|redeemed|coupon|used|using|paid|ordered|visited|attended|"
    r"membership|subscription|appointment|doctor|dentist|target|walmart|"
    r"costco|amazon|starbucks)\b",
    flags=re.IGNORECASE,
)


_PERSONAL_FACT_VALUE_PATTERN = re.compile(
    r"\b(?:\d+(?::\d+)?|\$[\d,]+|minutes?|hours?|days?|weeks?|months?|years?|"
    r"degree|bachelor|master|phd|mba|target|walmart|costco|amazon|starbucks|"
    r"boston|seattle|new york|chicago|miami|office|school|university|college)\b",
    flags=re.IGNORECASE,
)


_MULTI_SESSION_GENERIC_TOKENS = {
    "about",
    "across",
    "all",
    "amount",
    "different",
    "did",
    "do",
    "does",
    "each",
    "from",
    "have",
    "how",
    "many",
    "much",
    "need",
    "overall",
    "past",
    "since",
    "total",
    "types",
    "used",
    "what",
    "which",
}


_MULTI_SESSION_CUE_PATTERN = re.compile(
    r"\b(?:bought|buy|purchased|ordered|spent|paid|returned|return|pick up|pickup|"
    r"used|visited|attended|worked on|completed|acquired|got|received|booked|"
    r"reserved|planted|harvested|installed|replaced|donated|sold|rented|"
    r"trip|trips|project|projects|item|items|clothing|clothes|recipe|recipes|"
    r"expense|expenses|bike|plant|plants|store|stores)\b",
    flags=re.IGNORECASE,
)


_MULTI_SESSION_VALUE_PATTERN = re.compile(
    r"\b(?:\d+(?::\d+)?|\$[\d,]+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"items?|projects?|trips?|days?|weeks?|months?|years?|plants?|clothes|"
    r"clothing|shirts?|pants|dress|dresses|recipes?|expenses?|bike|bikes?)\b",
    flags=re.IGNORECASE,
)


def _preference_query_tokens(question: str) -> set[str]:
    tokens = _content_token_set(question) or _token_set(question)
    filtered = {t for t in tokens if t not in _PREFERENCE_GENERIC_TOKENS and len(t) > 2}
    return filtered or tokens


def _light_stem(token: str) -> str:
    token = token.lower()
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 4 and token.endswith("s"):
        return token[:-1]
    return token


def _stemmed_tokens(tokens: set[str]) -> set[str]:
    return {_light_stem(t) for t in tokens}


def _preference_expanded_query_tokens(question: str) -> set[str]:
    base = _stemmed_tokens(_preference_query_tokens(question))
    expanded = set(base)
    for triggers, additions in _PREFERENCE_DOMAIN_EXPANSIONS.items():
        stemmed_triggers = {_light_stem(t) for t in triggers}
        if base & stemmed_triggers:
            expanded |= {_light_stem(t) for t in additions}
    return expanded or base


def _personal_fact_query_tokens(question: str) -> set[str]:
    tokens = _content_token_set(question) or _token_set(question)
    filtered = {t for t in tokens if t not in _PERSONAL_FACT_GENERIC_TOKENS and len(t) > 2}
    return filtered or tokens


def _assistant_recall_query_tokens(question: str) -> set[str]:
    tokens = _content_token_set(question) or _token_set(question)
    filtered = {t for t in tokens if t not in _ASSISTANT_RECALL_GENERIC_TOKENS and len(t) > 2}
    stemmed = _stemmed_tokens(filtered or tokens)
    return {t for t in stemmed if t not in _ASSISTANT_RECALL_GENERIC_TOKENS} or stemmed


def _multi_session_query_tokens(question: str) -> set[str]:
    tokens = _content_token_set(question) or _token_set(question)
    filtered = {t for t in tokens if t not in _MULTI_SESSION_GENERIC_TOKENS and len(t) > 2}
    return filtered or tokens


def _preference_cue_score(text: str) -> float:
    matches = _PREFERENCE_CUE_PATTERN.findall(text)
    return min(1.0, len(matches) / 8.0)


def _preference_compact_cost(memory: MemoryItem, question: str) -> int:
    q_tokens = _preference_query_tokens(question)
    useful = 0
    for sent in _split_sentences(memory.text):
        s_tokens = _content_token_set(sent) or _token_set(sent)
        overlap = len(q_tokens & s_tokens)
        if overlap >= 2 or _PREFERENCE_CUE_PATTERN.search(sent):
            useful += 1
        if useful >= 10:
            break
    return 96 + 120 * max(1, useful)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def _explicit_old_version_record(text: str) -> tuple[str, str] | None:
    """Extract explicit old-version records from stress/update memories.

    This is a V3-lite structured parser for records like:
    "Earlier record for this preference or fact: <attribute>
     The stored answer was <value>."
    """
    normalized = " ".join(text.split())
    match = re.search(
        r"earlier record for this preference or fact:\s*(.*?)\s*assistant:\s*the stored answer was\s*(.*?)(?:\.?$|$)",
        normalized,
        flags=re.IGNORECASE,
    )
    if not match:
        natural_patterns = (
            r"older note about this question:\s*(.*?)\s*assistant:\s*at that time,\s*the answer recorded was\s*(.*?)(?:\.?$|$)",
            r"previous memory related to this:\s*(.*?)\s*assistant:\s*the old saved value was\s*(.*?)(?:\.?$|$)",
            r"before my latest update,\s*my record for this was:\s*(.*?)\s*assistant:\s*it used to be\s*(.*?)(?:\.?$|$)",
            r"outdated profile note mentioned this question:\s*(.*?)\s*assistant:\s*the earlier answer in that note was\s*(.*?)(?:\.?$|$)",
        )
        for pattern in natural_patterns:
            match = re.search(pattern, normalized, flags=re.IGNORECASE)
            if match:
                break
        else:
            return None
    attribute = match.group(1).strip()
    value = match.group(2).strip()
    return attribute, value


def _is_historical_query(question: str) -> bool:
    text = " ".join(_tokenize(question))
    tokens = set(text.split())
    historical_markers = {
        "before",
        "previous",
        "previously",
        "prior",
        "earlier",
        "old",
        "original",
        "first",
        "initial",
        "during",
    }
    return bool(tokens & historical_markers)


def _recency_score(time_value: int, min_time: int, max_time: int) -> float:
    if max_time <= min_time:
        return 1.0
    return (time_value - min_time) / (max_time - min_time)


def _conflict_score(a: str, b: str) -> float:
    ta = set(_tokenize(a))
    tb = set(_tokenize(b))
    if not ta or not tb:
        return 0.0

    overlap = len(ta & tb) / max(1, min(len(ta), len(tb)))
    if overlap < 0.25:
        return 0.0

    nums_a = set(re.findall(r"\d+", a))
    nums_b = set(re.findall(r"\d+", b))
    conflict = 0.0
    if nums_a and nums_b and nums_a != nums_b:
        conflict += 0.7
    if ("not" in ta) ^ ("not" in tb):
        conflict += 0.3
    return min(1.0, conflict)


def select_relevance_topk(memory_bank: List[MemoryItem], question: str, k: int) -> List[MemoryItem]:
    if k <= 0:
        return []
    ranked = sorted(
        memory_bank,
        key=lambda m: (_relevance_score(question, m.text), m.time),
        reverse=True,
    )[:k]
    return sorted(ranked, key=lambda m: m.time)


def select_relevance_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
) -> List[MemoryItem]:
    ranked = sorted(
        memory_bank,
        key=lambda m: (_relevance_score(question, m.text), m.time),
        reverse=True,
    )
    return _take_ranked_under_token_budget(ranked, token_budget)


def select_preference_evidence_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    alpha: float = 1.0,
    beta: float = 0.8,
    gamma: float = 0.2,
) -> List[MemoryItem]:
    """Preference-aware evidence selector under compact evidence budget.

    Preference answers often live inside long sessions. A raw token budget
    incorrectly rejects these answer-bearing sessions, so this selector budgets
    by the estimated compact preference evidence table cost.
    """
    if token_budget <= 0 or not memory_bank:
        return []

    q_tokens = _preference_query_tokens(question)
    candidate_tokens = {m.id: _content_token_set(m.text) or _token_set(m.text) for m in memory_bank}
    compact_costs = {m.id: _preference_compact_cost(m, question) for m in memory_bank}

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(memory_bank)
    used = 0
    while remaining:
        best_idx = -1
        best_value = float("-inf")
        best_cost = 0
        for i, m in enumerate(remaining):
            cost = compact_costs[m.id]
            if used + cost > token_budget:
                continue
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            coverage_gain = len((m_tokens & q_tokens) - covered_query_tokens) / max(1, len(q_tokens))
            preference = _preference_cue_score(m.text)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            utility = alpha * rel + beta * coverage_gain + 0.7 * preference - gamma * redundancy
            value = utility / math.sqrt(cost)
            if value > best_value:
                best_value = value
                best_idx = i
                best_cost = cost

        if best_idx < 0:
            break
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        used += best_cost
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)


def _preference_session_score(memory: MemoryItem, question: str) -> float:
    """Score an entire session as a possible source of user preferences.

    Preference questions often ask for a profile transfer, e.g. a Miami hotel
    recommendation can depend on prior Seattle hotel preferences. Normalized
    relevance under-scores these long sessions, so this score rewards absolute
    domain overlap and the best local evidence span.
    """
    q_tokens = _preference_expanded_query_tokens(question)
    text = memory.text
    m_tokens = _stemmed_tokens(_content_token_set(text) or _token_set(text))
    if not q_tokens or not m_tokens:
        return 0.0

    domain_overlap = len(q_tokens & m_tokens) / max(1, len(q_tokens))
    best_sentence_overlap = 0.0
    best_sentence_raw_hits = 0
    for sent in _split_sentences(text):
        s_tokens = _stemmed_tokens(_content_token_set(sent) or _token_set(sent))
        if not s_tokens:
            continue
        overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
        raw_hits = len(q_tokens & s_tokens)
        cue_bonus = 0.25 if _PREFERENCE_CUE_PATTERN.search(sent) else 0.0
        best_sentence_overlap = max(best_sentence_overlap, overlap + cue_bonus)
        best_sentence_raw_hits = max(best_sentence_raw_hits, raw_hits)

    cue_score = _preference_cue_score(text)
    raw_overlap_bonus = min(1.0, len(q_tokens & m_tokens) / 4.0)
    local_anchor_bonus = min(1.0, best_sentence_raw_hits / 3.0)
    return (
        2.4 * domain_overlap
        + 1.8 * best_sentence_overlap
        + 0.8 * cue_score
        + 0.9 * raw_overlap_bonus
        + 0.9 * local_anchor_bonus
    )


def select_preference_session_evidence_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
) -> List[MemoryItem]:
    """Session-level preference source discovery under compact evidence budget."""
    if token_budget <= 0 or not memory_bank:
        return []

    ranked = sorted(
        memory_bank,
        key=lambda m: (_preference_session_score(m, question), m.time),
        reverse=True,
    )

    selected: List[MemoryItem] = []
    used = 0
    for memory in ranked:
        score = _preference_session_score(memory, question)
        if score <= 0:
            continue
        cost = _preference_compact_cost(memory, question)
        if used + cost > token_budget:
            continue
        selected.append(memory)
        used += cost

    return sorted(selected, key=lambda m: m.time)


def select_preference_session_evidence_adaptive_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    max_sessions: int = 4,
    min_relative_score: float = 0.55,
) -> List[MemoryItem]:
    """Session-level preference selector with reader-aware early stopping.

    Preference profiles are easy to dilute with extra sessions. This variant
    treats the token budget as an upper bound and stops after a small number of
    high-confidence sessions or when the next session score drops sharply.
    """
    if token_budget <= 0 or not memory_bank or max_sessions <= 0:
        return []

    scored = [
        (_preference_session_score(memory, question), memory)
        for memory in memory_bank
    ]
    scored = [(score, memory) for score, memory in scored if score > 0]
    scored.sort(key=lambda x: (x[0], x[1].time), reverse=True)
    if not scored:
        return []

    best_score = scored[0][0]
    selected: List[MemoryItem] = []
    used = 0
    for score, memory in scored:
        if len(selected) >= max_sessions:
            break
        if score < best_score * min_relative_score:
            break
        cost = _preference_compact_cost(memory, question)
        if used + cost > token_budget:
            continue
        selected.append(memory)
        used += cost

    return sorted(selected, key=lambda m: m.time)


def _personal_fact_compact_cost(memory: MemoryItem, question: str) -> int:
    q_tokens = _personal_fact_query_tokens(question)
    useful = 0
    for sent in _split_sentences(memory.text):
        s_tokens = _content_token_set(sent) or _token_set(sent)
        overlap = len(q_tokens & s_tokens)
        if overlap >= 2 or (_PERSONAL_FACT_CUE_PATTERN.search(sent) and overlap >= 1):
            useful += 1
        if useful >= 8:
            break
    return 96 + 120 * max(1, useful)


def _personal_fact_session_score(memory: MemoryItem, question: str) -> float:
    q_tokens = _personal_fact_query_tokens(question)
    text = memory.text
    m_tokens = _content_token_set(text) or _token_set(text)
    if not q_tokens or not m_tokens:
        return 0.0

    domain_overlap = len(q_tokens & m_tokens) / max(1, len(q_tokens))
    best_sentence = 0.0
    for sent in _split_sentences(text):
        s_tokens = _content_token_set(sent) or _token_set(sent)
        if not s_tokens:
            continue
        overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
        cue_bonus = 0.35 if _PERSONAL_FACT_CUE_PATTERN.search(sent) else 0.0
        value_bonus = 0.25 if _PERSONAL_FACT_VALUE_PATTERN.search(sent) else 0.0
        best_sentence = max(best_sentence, overlap + cue_bonus + value_bonus)

    cue_score = min(1.0, len(_PERSONAL_FACT_CUE_PATTERN.findall(text)) / 8.0)
    value_score = min(1.0, len(_PERSONAL_FACT_VALUE_PATTERN.findall(text)) / 6.0)
    raw_overlap_bonus = min(1.0, len(q_tokens & m_tokens) / 4.0)
    return 1.8 * domain_overlap + 1.7 * best_sentence + 0.7 * cue_score + 0.7 * value_score + 0.6 * raw_overlap_bonus


def select_personal_fact_evidence_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    max_sessions: int = 5,
    min_relative_score: float = 0.45,
) -> List[MemoryItem]:
    """Select sessions likely to contain concrete user-specific facts."""
    if token_budget <= 0 or not memory_bank or max_sessions <= 0:
        return []

    scored = [
        (_personal_fact_session_score(memory, question), memory)
        for memory in memory_bank
    ]
    scored = [(score, memory) for score, memory in scored if score > 0]
    scored.sort(key=lambda x: (x[0], x[1].time), reverse=True)
    if not scored:
        return []

    best_score = scored[0][0]
    selected: List[MemoryItem] = []
    used = 0
    for score, memory in scored:
        if len(selected) >= max_sessions:
            break
        if score < best_score * min_relative_score:
            break
        cost = _personal_fact_compact_cost(memory, question)
        if used + cost > token_budget:
            continue
        selected.append(memory)
        used += cost

    return sorted(selected, key=lambda m: m.time)


def _assistant_turn_spans(text: str) -> list[str]:
    compact = " ".join(str(text).split())
    spans = [
        match.strip()
        for match in re.findall(r"assistant:\s*(.*?)(?=\s+user:|$)", compact, flags=re.IGNORECASE)
        if match.strip()
    ]
    return spans or _split_sentences(text)


def _assistant_recall_compact_cost(memory: MemoryItem, question: str) -> int:
    q_tokens = _assistant_recall_query_tokens(question)
    useful = 0
    for span in _assistant_turn_spans(memory.text):
        span_tokens = _stemmed_tokens(_content_token_set(span) or _token_set(span))
        overlap = len(q_tokens & span_tokens)
        if overlap >= 1 or _ASSISTANT_ANSWER_VALUE_PATTERN.search(span):
            useful += 1
        if useful >= 6:
            break
    return 96 + 100 * max(1, useful)


def _assistant_recall_session_score(memory: MemoryItem, question: str) -> float:
    """Score sessions for direct recall of what the assistant previously said.

    Assistant-recall answers often live in long assistant turns. Whole-session
    normalized relevance under-ranks these sources, so this score rewards
    absolute query-term hits and the best assistant-local answer span.
    """
    q_tokens = _assistant_recall_query_tokens(question)
    text = memory.text
    m_tokens = _stemmed_tokens(_content_token_set(text) or _token_set(text))
    if not q_tokens or not m_tokens:
        return 0.0

    domain_overlap = len(q_tokens & m_tokens) / max(1, len(q_tokens))
    raw_overlap_bonus = min(1.0, len(q_tokens & m_tokens) / 4.0)
    phrase_bonus = _assistant_recall_phrase_bonus(question, text)
    best_span = 0.0
    best_hits = 0
    value_bonus = 0.0
    ordinal = _requested_ordinal(question)
    ordinal_bonus = 0.0
    if ordinal is not None and re.search(rf"\b{ordinal}\s*[\).:-]", text):
        ordinal_bonus = 1.6
    final_query = bool(re.search(r"\b(?:final|finally|decided|settled|name|named|called)\b", question, flags=re.IGNORECASE))
    final_bonus = 0.0
    for span in _assistant_turn_spans(text):
        span_tokens = _stemmed_tokens(_content_token_set(span) or _token_set(span))
        if not span_tokens:
            continue
        hits = len(q_tokens & span_tokens)
        local = hits / max(1, len(q_tokens))
        if _ASSISTANT_ANSWER_VALUE_PATTERN.search(span):
            local += 0.25
            value_bonus = max(value_bonus, 1.0)
        if final_query and re.search(r"\b(?:final|finally|decided|settled|name|named|called|how about)\b", span, flags=re.IGNORECASE):
            local += 0.35
            final_bonus = max(final_bonus, 1.0)
        best_span = max(best_span, local)
        best_hits = max(best_hits, hits)

    assistant_turn_bonus = 0.4 if re.search(r"\bassistant:", text, flags=re.IGNORECASE) else 0.0
    recency = 0.0001 * float(getattr(memory, "time", 0))
    return (
        2.2 * domain_overlap
        + 2.4 * best_span
        + 0.8 * raw_overlap_bonus
        + 0.7 * min(1.0, best_hits / 3.0)
        + 0.4 * value_bonus
        + ordinal_bonus
        + phrase_bonus
        + 0.5 * final_bonus
        + assistant_turn_bonus
        + recency
    )


def select_assistant_recall_evidence_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    max_sessions: int = 10,
    min_relative_score: float = 0.18,
) -> List[MemoryItem]:
    """High-recall source proposal for "what did you say/write" questions."""
    if token_budget <= 0 or not memory_bank or max_sessions <= 0:
        return []

    base_scored = [
        (_assistant_recall_session_score(memory, question), memory)
        for memory in memory_bank
    ]
    base_scored = [(score, memory) for score, memory in base_scored if score > 0]
    if not base_scored:
        return select_adaptive_stale_filtered_relevance_token_budget(memory_bank, question, token_budget, threshold=0.05)

    base_scored.sort(key=lambda x: (x[0], x[1].time), reverse=True)
    seed_terms = set().union(
        *[
            _stemmed_tokens(_content_token_set(memory.text) or _token_set(memory.text))
            for _score, memory in base_scored[:6]
        ]
    )
    q_tokens = _assistant_recall_query_tokens(question)
    rescored: list[tuple[float, MemoryItem]] = []
    for score, memory in base_scored:
        m_tokens = _stemmed_tokens(_content_token_set(memory.text) or _token_set(memory.text))
        neighbor_boost = len(seed_terms & m_tokens) / max(1, len(seed_terms | q_tokens))
        rescored.append((score + 0.45 * neighbor_boost, memory))

    rescored.sort(key=lambda x: (x[0], x[1].time), reverse=True)
    best_score = rescored[0][0]
    selected: List[MemoryItem] = []
    used = 0
    for score, memory in rescored:
        if len(selected) >= max_sessions:
            break
        if selected and score < best_score * min_relative_score:
            break
        cost = _assistant_recall_compact_cost(memory, question)
        if used + cost > token_budget:
            continue
        selected.append(memory)
        used += cost

    return sorted(selected, key=lambda m: m.time)


def _multi_session_compact_cost(memory: MemoryItem, question: str) -> int:
    q_tokens = _multi_session_query_tokens(question)
    useful = 0
    for sent in _split_sentences(memory.text):
        s_tokens = _content_token_set(sent) or _token_set(sent)
        overlap = len(q_tokens & s_tokens)
        has_cue = bool(_MULTI_SESSION_CUE_PATTERN.search(sent))
        has_value = bool(_MULTI_SESSION_VALUE_PATTERN.search(sent))
        if overlap >= 2 or (overlap >= 1 and (has_cue or has_value)):
            useful += 1
        if useful >= 8:
            break
    return 96 + 130 * max(1, useful)


def _multi_session_chain_score(memory: MemoryItem, question: str) -> float:
    """Score sessions for aggregate questions that require evidence chains.

    Multi-session questions often need several separate sessions. This score
    rewards absolute domain overlap and local value-bearing evidence instead
    of normalized whole-session similarity, which is diluted by long dialogs.
    """
    q_tokens = _multi_session_query_tokens(question)
    text = memory.text
    m_tokens = _content_token_set(text) or _token_set(text)
    if not q_tokens or not m_tokens:
        return 0.0

    domain_overlap = len(q_tokens & m_tokens) / max(1, len(q_tokens))
    raw_overlap_bonus = min(1.0, len(q_tokens & m_tokens) / 4.0)
    cue_score = min(1.0, len(_MULTI_SESSION_CUE_PATTERN.findall(text)) / 8.0)
    value_score = min(1.0, len(_MULTI_SESSION_VALUE_PATTERN.findall(text)) / 8.0)

    best_sentence = 0.0
    useful_sentences = 0
    for sent in _split_sentences(text):
        s_tokens = _content_token_set(sent) or _token_set(sent)
        if not s_tokens:
            continue
        overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
        has_cue = bool(_MULTI_SESSION_CUE_PATTERN.search(sent))
        has_value = bool(_MULTI_SESSION_VALUE_PATTERN.search(sent))
        local = overlap + (0.30 if has_cue else 0.0) + (0.30 if has_value else 0.0)
        best_sentence = max(best_sentence, local)
        if overlap > 0 and (has_cue or has_value):
            useful_sentences += 1

    density_bonus = min(1.0, useful_sentences / 4.0)
    return (
        1.6 * domain_overlap
        + 1.7 * best_sentence
        + 0.7 * raw_overlap_bonus
        + 0.6 * cue_score
        + 0.7 * value_score
        + 0.5 * density_bonus
    )


def _multi_session_source_features(memory: MemoryItem, question: str) -> tuple[set[str], float, int]:
    """Return aggregation-relevant facets for one source session.

    Multi-session questions often need several independent evidence sources.
    Whole-session relevance tends to rank one long topical session highly, so
    this helper extracts source-level facets that a set-cover objective can use:
    query overlap terms, value-bearing terms, and the number of useful local
    evidence rows.
    """
    q_tokens = _multi_session_query_tokens(question)
    facets: set[str] = set()
    useful_rows = 0
    best_local = 0.0
    for sent in _split_sentences(memory.text):
        s_tokens = _content_token_set(sent) or _token_set(sent)
        if not s_tokens:
            continue
        overlap_terms = q_tokens & s_tokens
        has_cue = bool(_MULTI_SESSION_CUE_PATTERN.search(sent))
        has_value = bool(_MULTI_SESSION_VALUE_PATTERN.search(sent))
        if overlap_terms:
            facets |= {f"q:{t}" for t in overlap_terms}
        if has_value and (overlap_terms or has_cue):
            value_terms = {
                _light_stem(t)
                for t in _tokenize(sent)
                if _MULTI_SESSION_VALUE_PATTERN.search(t) or t.isdigit()
            }
            facets |= {f"v:{t}" for t in value_terms}
        if overlap_terms and (has_cue or has_value):
            useful_rows += 1
            best_local = max(
                best_local,
                len(overlap_terms) / max(1, len(q_tokens))
                + (0.25 if has_cue else 0.0)
                + (0.25 if has_value else 0.0),
            )
    return facets, best_local, useful_rows


def select_multi_session_chain_evidence_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    max_sessions: int = 10,
    min_relative_score: float = 0.28,
) -> List[MemoryItem]:
    """Select multiple compact source sessions for aggregate reasoning."""
    if token_budget <= 0 or not memory_bank or max_sessions <= 0:
        return []

    scored = [
        (_multi_session_chain_score(memory, question), memory)
        for memory in memory_bank
    ]
    scored = [(score, memory) for score, memory in scored if score > 0]
    scored.sort(key=lambda x: (x[0], x[1].time), reverse=True)
    if not scored:
        return []

    best_score = scored[0][0]
    selected: List[MemoryItem] = []
    used = 0
    for score, memory in scored:
        if len(selected) >= max_sessions:
            break
        if score < best_score * min_relative_score:
            break
        cost = _multi_session_compact_cost(memory, question)
        if used + cost > token_budget:
            continue
        selected.append(memory)
        used += cost

    return sorted(selected, key=lambda m: m.time)


def select_multi_source_coverage_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    max_sessions: int = 16,
) -> List[MemoryItem]:
    """Budgeted multi-source selector for multi-session aggregation.

    This keeps the robust chain score as the primary ranking signal, but uses a
    lower compiled-cost estimate so the budget can cover more independent
    sources. A pure set-cover objective was too easily distracted by noisy
    facets in long sessions.
    """
    if token_budget <= 0 or not memory_bank or max_sessions <= 0:
        return []

    scored: list[tuple[float, MemoryItem, int]] = []
    for memory in memory_bank:
        base = _multi_session_chain_score(memory, question)
        facets, best_local, useful_rows = _multi_session_source_features(memory, question)
        if base <= 0 and useful_rows <= 0:
            continue
        # Estimate the eventual evidence-chain footprint, not the raw source
        # chunk. Cap useful rows so one long source cannot consume the budget.
        cost = 80 + 80 * max(1, min(4, useful_rows))
        score = base + 0.35 * best_local + 0.25 * min(1.0, useful_rows / 3.0)
        scored.append((score, memory, cost))

    if not scored:
        return []

    scored.sort(key=lambda x: (x[0], x[1].time), reverse=True)
    used = 0
    selected: list[MemoryItem] = []
    for _score, memory, cost in scored:
        if len(selected) >= max_sessions:
            break
        if used + cost > token_budget:
            continue
        selected.append(memory)
        used += cost

    return sorted(selected, key=lambda m: m.time)


def _dedupe_memories(memories) -> list[MemoryItem]:
    out: list[MemoryItem] = []
    seen: set[str] = set()
    for memory in memories:
        mid = str(memory.id)
        if mid in seen:
            continue
        out.append(memory)
        seen.add(mid)
    return out


def _trace_rd_temporal_cost(memory: MemoryItem, question: str) -> int:
    q_tokens = _content_token_set(question) or _token_set(question)
    useful = 0
    for sent in _split_sentences(memory.text):
        s_tokens = _content_token_set(sent) or _token_set(sent)
        overlap = len(q_tokens & s_tokens)
        has_date = bool(_TEMPORAL_DATE_PATTERN.search(sent) or str(getattr(memory, "date", "") or ""))
        has_event = bool(_TEMPORAL_VERB_PATTERN.search(sent))
        if has_date or (overlap >= 1 and has_event):
            useful += 1
        if useful >= 8:
            break
    return 80 + 90 * max(1, useful)


def _trace_rd_compact_cost(memory: MemoryItem, question: str, route_label: str) -> int:
    if route_label == "assistant-recall":
        return _assistant_recall_compact_cost(memory, question)
    if route_label == "single-session-preference":
        return _preference_compact_cost(memory, question)
    if route_label == "multi-session":
        return _multi_session_compact_cost(memory, question)
    if route_label == "temporal-reasoning":
        return _trace_rd_temporal_cost(memory, question)
    if route_label == "knowledge-update":
        return _personal_fact_compact_cost(memory, question)
    return _compact_evidence_cost(memory, question)


def _trace_rd_facets(memory: MemoryItem, question: str, route_label: str) -> set[str]:
    text = memory.text
    if route_label == "assistant-recall":
        q_tokens = _assistant_recall_query_tokens(question)
        facets = {
            f"q:{token}"
            for token in q_tokens & _stemmed_tokens(_content_token_set(text) or _token_set(text))
        }
        for idx, span in enumerate(_assistant_turn_spans(text)[:8]):
            span_tokens = _stemmed_tokens(_content_token_set(span) or _token_set(span))
            if q_tokens & span_tokens or _ASSISTANT_ANSWER_VALUE_PATTERN.search(span):
                facets.add(f"assistant-span:{idx}")
        return facets
    if route_label == "single-session-preference":
        q_tokens = _preference_expanded_query_tokens(question)
        facets = {
            f"pref:{token}"
            for token in q_tokens & _stemmed_tokens(_content_token_set(text) or _token_set(text))
        }
        if _PREFERENCE_CUE_PATTERN.search(text):
            facets.add("preference-cue")
        return facets
    if route_label == "multi-session":
        facets, _best, useful_rows = _multi_session_source_features(memory, question)
        if useful_rows:
            facets.add(f"source:{memory.id}")
        return facets
    if route_label == "temporal-reasoning":
        facets: set[str] = set()
        slots = _parse_temporal_slots(question)
        text_tokens = _content_token_set(text) or _token_set(text)
        for slot in slots:
            slot_tokens = _temporal_slot_tokens(slot)
            if slot_tokens & text_tokens:
                facets.add(f"event:{' '.join(sorted(slot_tokens & text_tokens))}")
        if _TEMPORAL_DATE_PATTERN.search(text) or str(getattr(memory, "date", "") or ""):
            facets.add("date-anchor")
        if _TEMPORAL_VERB_PATTERN.search(text):
            facets.add("event-verb")
        return facets
    q_tokens = _personal_fact_query_tokens(question)
    facets = {f"slot:{token}" for token in q_tokens & (_content_token_set(text) or _token_set(text))}
    if _PERSONAL_FACT_VALUE_PATTERN.search(text):
        facets.add("value-bearing")
    if _explicit_old_version_record(text) is not None:
        facets.add("explicit-stale-alternative")
    return facets


def _trace_rd_base_gain(memory: MemoryItem, question: str, route_label: str) -> float:
    if route_label == "assistant-recall":
        return _assistant_recall_session_score(memory, question)
    if route_label == "single-session-preference":
        return _preference_session_score(memory, question)
    if route_label == "multi-session":
        facets, best_local, useful_rows = _multi_session_source_features(memory, question)
        return (
            _multi_session_chain_score(memory, question)
            + 0.35 * best_local
            + 0.20 * min(1.0, useful_rows / 3.0)
            + 0.05 * len(facets)
        )
    if route_label == "temporal-reasoning":
        slots = _parse_temporal_slots(question)
        if slots:
            return max(_temporal_pair_slot_score(memory, slot, question) for slot in slots)
        return (
            1.5 * _relevance_score(question, memory.text)
            + 1.0 * float(bool(_TEMPORAL_DATE_PATTERN.search(memory.text) or str(getattr(memory, "date", "") or "")))
            + 0.7 * float(bool(_TEMPORAL_VERB_PATTERN.search(memory.text)))
        )
    if route_label == "knowledge-update":
        return _personal_fact_session_score(memory, question)
    return _relevance_score(question, memory.text)


def _trace_rd_candidate_pool(
    memory_bank: list[MemoryItem],
    question: str,
    token_budget: int,
    route_label: str,
    question_date: str = "",
) -> list[MemoryItem]:
    q_tokens = _content_token_set(question) or _token_set(question)
    min_t = min((m.time for m in memory_bank), default=0)
    max_t = max((m.time for m in memory_bank), default=0)
    temporal_slots = _parse_temporal_slots(question) if route_label == "temporal-reasoning" else []

    def cheap_score(memory: MemoryItem) -> float:
        text = memory.text
        tokens = _content_token_set(text) or _token_set(text)
        overlap = len(q_tokens & tokens) / max(1, len(q_tokens))
        rel = _relevance_score(question, text)
        recency = _recency_score(memory.time, min_t, max_t)
        score = 2.0 * rel + 0.8 * overlap + 0.05 * recency
        if route_label == "assistant-recall":
            score += 0.6 * float(bool(re.search(r"\bassistant:", text, flags=re.IGNORECASE)))
            score += 0.4 * float(bool(_ASSISTANT_ANSWER_VALUE_PATTERN.search(text)))
        elif route_label == "single-session-preference":
            score += 0.6 * _preference_cue_score(text)
        elif route_label == "multi-session":
            score += 0.35 * float(bool(_MULTI_SESSION_CUE_PATTERN.search(text)))
            score += 0.35 * float(bool(_MULTI_SESSION_VALUE_PATTERN.search(text)))
        elif route_label == "temporal-reasoning":
            score += 0.45 * float(bool(_TEMPORAL_DATE_PATTERN.search(text) or str(getattr(memory, "date", "") or "")))
            score += 0.35 * float(bool(_TEMPORAL_VERB_PATTERN.search(text)))
            for slot in temporal_slots:
                slot_tokens = _temporal_slot_tokens(slot)
                if slot_tokens & tokens:
                    score += 0.30
        elif route_label == "knowledge-update":
            score += 0.35 * float(bool(_PERSONAL_FACT_CUE_PATTERN.search(text)))
            score += 0.35 * float(bool(_PERSONAL_FACT_VALUE_PATTERN.search(text)))
            score += 0.20 * recency
            if _explicit_old_version_record(text) is not None and not _is_historical_query(question):
                score -= 0.8
        return score

    ranked = sorted(memory_bank, key=lambda m: (cheap_score(m), m.time), reverse=True)
    paths: list[list[MemoryItem]] = [ranked[:48], sorted(memory_bank, key=lambda m: m.time, reverse=True)[:10]]

    if route_label == "temporal-reasoning":
        date_ranked = sorted(
            memory_bank,
            key=lambda m: (
                float(bool(_TEMPORAL_DATE_PATTERN.search(m.text) or str(getattr(m, "date", "") or ""))),
                cheap_score(m),
                m.time,
            ),
            reverse=True,
        )
        paths.append(date_ranked[:16])
    elif route_label == "assistant-recall":
        assistant_ranked = sorted(
            memory_bank,
            key=lambda m: (
                float(bool(re.search(r"\bassistant:", m.text, flags=re.IGNORECASE))),
                cheap_score(m),
                m.time,
            ),
            reverse=True,
        )
        paths.append(assistant_ranked[:16])

    return _dedupe_memories(memory for path in paths for memory in path)[:64]


def select_trace_rate_distortion_token_budget(
    memory_bank: list[MemoryItem],
    question: str,
    token_budget: int,
    route_label: str = "default",
    question_date: str = "",
    min_value: float = 0.015,
) -> list[MemoryItem]:
    """Select a compact evidence view by a rate-distortion proxy.

    Marginal gain rewards route-specific evidence coverage, uncertainty
    reduction (dates, values, countable rows, assistant spans), and source
    diversity. Rate is the estimated rendered evidence footprint.
    """
    if token_budget <= 0 or not memory_bank:
        return []

    route_label = route_label or "default"
    if route_label == "multi-session":
        return select_multi_session_chain_evidence_token_budget(memory_bank, question, token_budget)

    pool = _trace_rd_candidate_pool(memory_bank, question, token_budget, route_label, question_date=question_date)
    if not pool:
        return []
    pool = sorted(
        pool,
        key=lambda m: (
            _trace_rd_base_gain(m, question, route_label),
            _relevance_score(question, m.text),
            m.time,
        ),
        reverse=True,
    )[:40]

    q_tokens = _content_token_set(question) or _token_set(question)
    candidate_tokens = {m.id: _content_token_set(m.text) or _token_set(m.text) for m in pool}
    candidate_facets = {m.id: _trace_rd_facets(m, question, route_label) for m in pool}
    candidate_costs = {m.id: _trace_rd_compact_cost(m, question, route_label) for m in pool}
    candidate_base_gains = {m.id: _trace_rd_base_gain(m, question, route_label) for m in pool}
    min_t = min(m.time for m in pool)
    max_t = max(m.time for m in pool)
    if route_label in {"knowledge-update", "default"}:
        stale_penalty = _versioned_stale_penalties(pool, question, candidate_tokens)
    else:
        stale_penalty = {m.id: 0.0 for m in pool}

    selected: list[MemoryItem] = []
    selected_ids: set[str] = set()
    covered_facets: set[str] = set()
    covered_query_tokens: set[str] = set()
    used = 0
    remaining = list(pool)
    max_selected_by_route = {
        "knowledge-update": 8,
        "single-session-preference": 6,
        "assistant-recall": 10,
        "multi-session": 14,
        "temporal-reasoning": 12,
    }
    max_selected = max_selected_by_route.get(route_label, 8)

    # The first codewords should protect answer-source recall.  A pure
    # utility-per-rate choice can over-discount long but decisive sessions whose
    # rendered evidence will later be compacted.  Seed from the highest
    # distortion-drop candidates, then spend the remaining budget on marginal
    # coverage.
    seed_count_by_route = {
        "knowledge-update": 3,
        "single-session-preference": 2,
        "assistant-recall": 2,
        "multi-session": 5,
        "temporal-reasoning": 3,
    }
    seed_count = min(seed_count_by_route.get(route_label, 2), max_selected)
    for memory in sorted(
        pool,
        key=lambda m: (
            candidate_base_gains[m.id],
            len(candidate_facets[m.id]),
            _relevance_score(question, m.text),
            m.time,
        ),
        reverse=True,
    ):
        if len(selected) >= seed_count:
            break
        cost = max(1, candidate_costs[memory.id])
        if used + cost > token_budget:
            continue
        selected.append(memory)
        selected_ids.add(str(memory.id))
        used += cost
        covered_facets |= candidate_facets[memory.id]
        covered_query_tokens |= candidate_tokens[memory.id] & q_tokens

    if selected_ids:
        remaining = [m for m in remaining if str(m.id) not in selected_ids]

    while remaining:
        if len(selected) >= max_selected:
            break
        best_idx = -1
        best_value = float("-inf")
        best_cost = 0
        for i, memory in enumerate(remaining):
            cost = max(1, candidate_costs[memory.id])
            if used + cost > token_budget:
                continue

            m_tokens = candidate_tokens[memory.id]
            facets = candidate_facets[memory.id]
            base = candidate_base_gains[memory.id]
            normalized_base = base / (1.0 + abs(base))
            query_gain = len((m_tokens & q_tokens) - covered_query_tokens) / max(1, len(q_tokens))
            facet_gain = len(facets - covered_facets) / max(1, len(facets | covered_facets))
            source_gain = 0.20 if str(memory.id) not in selected_ids else 0.0
            recency = _recency_score(memory.time, min_t, max_t)
            recency_gain = 0.15 * recency if route_label in {"knowledge-update", "single-session-preference"} else 0.03 * recency
            temporal_exec_gain = 0.0
            if route_label == "temporal-reasoning":
                temporal_exec_gain = (
                    0.35 * float("date-anchor" in facets)
                    + 0.20 * float("event-verb" in facets)
                    + 0.10 * min(1.0, len(facets) / 3.0)
                )
            aggregation_gain = 0.0
            if route_label == "multi-session":
                aggregation_gain = 0.10 * min(1.0, len(facets - covered_facets) / 4.0)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            old_record_penalty = 0.7 if _explicit_old_version_record(memory.text) is not None and not _is_historical_query(question) else 0.0
            risk = stale_penalty.get(memory.id, 0.0) + old_record_penalty
            distortion_drop = (
                1.15 * normalized_base
                + 0.75 * query_gain
                + 1.05 * facet_gain
                + source_gain
                + recency_gain
                + temporal_exec_gain
                + aggregation_gain
                - 0.45 * redundancy
                - 0.85 * risk
            )
            value = distortion_drop / (float(cost) ** 0.35)
            if value > best_value:
                best_value = value
                best_idx = i
                best_cost = cost

        if best_idx < 0:
            break
        if selected and best_value < min_value:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        selected_ids.add(str(chosen.id))
        used += best_cost
        covered_facets |= candidate_facets[chosen.id]
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    if not selected:
        return _take_ranked_under_token_budget(
            sorted(pool, key=lambda m: (_trace_rd_base_gain(m, question, route_label), m.time), reverse=True),
            token_budget,
        )
    return sorted(selected, key=lambda m: m.time)


def _trace_rd_float(value: float) -> float:
    return round(float(value), 6)


def _trace_rd_component_score(
    memory: MemoryItem,
    *,
    question: str,
    route_label: str,
    q_tokens: set[str],
    candidate_tokens: dict[str, set[str]],
    candidate_facets: dict[str, set[str]],
    candidate_costs: dict[str, int],
    candidate_base_gains: dict[str, float],
    stale_penalty: dict[str, float],
    selected: list[MemoryItem],
    covered_facets: set[str],
    covered_query_tokens: set[str],
    selected_ids: set[str],
    min_t: int,
    max_t: int,
    rate_exponent: float,
    rd_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Return explicit rate-distortion score components for one candidate.

    The score is intentionally decomposed into the terms used by the paper:
    rate is the rendered evidence cost, information gain is the query-aligned
    and contract-aligned evidence signal, risk is stale/conflicting or
    redundant evidence, and expected_distortion_reduction is the marginal
    reader-error reduction proxy.
    """

    mid = str(memory.id)
    m_tokens = candidate_tokens[mid]
    facets = candidate_facets[mid]
    base = candidate_base_gains[mid]
    rate = max(1, candidate_costs[mid])
    normalized_base = base / (1.0 + abs(base))
    query_information_gain = len((m_tokens & q_tokens) - covered_query_tokens) / max(1, len(q_tokens))
    slot_coverage_gain = len(facets - covered_facets) / max(1, len(facets | covered_facets))
    source_diversity_gain = 0.20 if mid not in selected_ids else 0.0
    recency = _recency_score(memory.time, min_t, max_t)
    recency_gain = 0.15 * recency if route_label in {"knowledge-update", "single-session-preference"} else 0.03 * recency

    temporal_operator_gain = 0.0
    if route_label == "temporal-reasoning":
        temporal_operator_gain = (
            0.35 * float("date-anchor" in facets)
            + 0.20 * float("event-verb" in facets)
            + 0.10 * min(1.0, len(facets) / 3.0)
        )

    aggregation_operator_gain = 0.0
    if route_label == "multi-session":
        aggregation_operator_gain = 0.10 * min(1.0, len(facets - covered_facets) / 4.0)

    if selected:
        redundancy_risk = max(_jaccard(m_tokens, candidate_tokens[str(s.id)]) for s in selected)
    else:
        redundancy_risk = 0.0
    old_record_penalty = 0.7 if _explicit_old_version_record(memory.text) is not None and not _is_historical_query(question) else 0.0
    conflict_staleness_risk = stale_penalty.get(mid, 0.0) + old_record_penalty

    information_gain = normalized_base + query_information_gain
    decoder_support_gain = source_diversity_gain + recency_gain + temporal_operator_gain + aggregation_operator_gain
    weights = {
        "base": 1.15,
        "information": 0.75,
        "coverage": 1.05,
        "decoder_support": 1.0,
        "redundancy": 0.45,
        "staleness": 0.85,
    }
    if rd_weights:
        weights.update({key: float(value) for key, value in rd_weights.items()})
    expected_distortion_reduction = (
        weights["base"] * normalized_base
        + weights["information"] * query_information_gain
        + weights["coverage"] * slot_coverage_gain
        + weights["decoder_support"] * decoder_support_gain
        - weights["redundancy"] * redundancy_risk
        - weights["staleness"] * conflict_staleness_risk
    )
    utility_per_rate = expected_distortion_reduction / (float(rate) ** rate_exponent)

    return {
        "memory_id": mid,
        "time": int(memory.time),
        "rate": int(rate),
        "raw_tokens": int(max(1, getattr(memory, "tokens", 1))),
        "base_contract_gain": _trace_rd_float(base),
        "normalized_contract_gain": _trace_rd_float(normalized_base),
        "query_information_gain": _trace_rd_float(query_information_gain),
        "slot_coverage_gain": _trace_rd_float(slot_coverage_gain),
        "source_diversity_gain": _trace_rd_float(source_diversity_gain),
        "recency_gain": _trace_rd_float(recency_gain),
        "temporal_operator_gain": _trace_rd_float(temporal_operator_gain),
        "aggregation_operator_gain": _trace_rd_float(aggregation_operator_gain),
        "information_gain": _trace_rd_float(information_gain),
        "decoder_support_gain": _trace_rd_float(decoder_support_gain),
        "redundancy_risk": _trace_rd_float(redundancy_risk),
        "conflict_staleness_risk": _trace_rd_float(conflict_staleness_risk),
        "expected_distortion_reduction": _trace_rd_float(expected_distortion_reduction),
        "utility_per_rate": _trace_rd_float(utility_per_rate),
        "facets": sorted(facets)[:24],
    }


def select_trace_rate_distortion_code_token_budget(
    memory_bank: list[MemoryItem],
    question: str,
    token_budget: int,
    route_label: str = "default",
    question_date: str = "",
    min_value: float = 0.015,
    rate_exponent: float = 0.35,
    max_trace_candidates: int = 5,
    candidate_pool: list[MemoryItem] | None = None,
    rd_weights: dict[str, float] | None = None,
    support_floor_scale: float = 1.0,
    internal_pool_cap: int = 40,
) -> TraceRateDistortionSelection:
    """Select a reader-aligned compressed evidence code with score trace.

    This is the explicit rate-distortion version of the TRACE selector.  Each
    candidate receives a rate, an information-gain proxy, coverage gains,
    conflict/redundancy risks, and an expected-distortion-reduction score.  The
    greedy encoder chooses codewords by distortion reduction per rate.
    """

    if token_budget <= 0 or not memory_bank:
        return TraceRateDistortionSelection(selected=[], trace={"steps": [], "candidate_count": 0})

    route_label = route_label or "default"
    pool = (
        list(candidate_pool)
        if candidate_pool is not None
        else _trace_rd_candidate_pool(memory_bank, question, token_budget, route_label, question_date=question_date)
    )
    if not pool:
        return TraceRateDistortionSelection(selected=[], trace={"steps": [], "candidate_count": 0})

    pool = sorted(
        pool,
        key=lambda m: (
            _trace_rd_base_gain(m, question, route_label),
            _relevance_score(question, m.text),
            m.time,
        ),
        reverse=True,
    )[: max(1, int(internal_pool_cap))]

    q_tokens = _content_token_set(question) or _token_set(question)
    candidate_tokens = {str(m.id): _content_token_set(m.text) or _token_set(m.text) for m in pool}
    candidate_facets = {str(m.id): _trace_rd_facets(m, question, route_label) for m in pool}
    candidate_costs = {str(m.id): _trace_rd_compact_cost(m, question, route_label) for m in pool}
    candidate_base_gains = {str(m.id): _trace_rd_base_gain(m, question, route_label) for m in pool}
    min_t = min(m.time for m in pool)
    max_t = max(m.time for m in pool)
    if route_label in {"knowledge-update", "default"}:
        stale_penalty = _versioned_stale_penalties(pool, question, candidate_tokens)
        stale_penalty = {str(k): float(v) for k, v in stale_penalty.items()}
    else:
        stale_penalty = {str(m.id): 0.0 for m in pool}

    selected: list[MemoryItem] = []
    selected_ids: set[str] = set()
    covered_facets: set[str] = set()
    covered_query_tokens: set[str] = set()
    used = 0
    remaining = list(pool)
    steps: list[dict[str, Any]] = []
    max_selected_by_route = {
        "knowledge-update": 8,
        "single-session-preference": 6,
        "assistant-recall": 10,
        "multi-session": 14,
        "temporal-reasoning": 12,
    }
    max_selected = max_selected_by_route.get(route_label, 8)

    # A pure utility-per-rate encoder can over-compress before it has enough
    # support to protect answer-source recall.  TRACE therefore first allocates
    # a small support floor using the same expected-distortion-reduction score,
    # then spends the remaining budget by distortion reduction per rate.
    support_floor_by_route = {
        "knowledge-update": 3,
        "single-session-preference": 2,
        "assistant-recall": 2,
        "multi-session": 5,
        "temporal-reasoning": 3,
    }
    support_floor = min(
        max(0, int(round(support_floor_by_route.get(route_label, 2) * support_floor_scale))),
        max_selected,
    )
    while remaining and len(selected) < support_floor:
        scored_candidates: list[tuple[float, int, dict[str, Any]]] = []
        for i, memory in enumerate(remaining):
            mid = str(memory.id)
            cost = max(1, candidate_costs[mid])
            if used + cost > token_budget:
                continue
            components = _trace_rd_component_score(
                memory,
                question=question,
                route_label=route_label,
                q_tokens=q_tokens,
                candidate_tokens=candidate_tokens,
                candidate_facets=candidate_facets,
                candidate_costs=candidate_costs,
                candidate_base_gains=candidate_base_gains,
                stale_penalty=stale_penalty,
                selected=selected,
                covered_facets=covered_facets,
                covered_query_tokens=covered_query_tokens,
                selected_ids=selected_ids,
                min_t=min_t,
                max_t=max_t,
                rate_exponent=rate_exponent,
                rd_weights=rd_weights,
            )
            scored_candidates.append((float(components["expected_distortion_reduction"]), i, components))

        if not scored_candidates:
            break
        scored_candidates.sort(key=lambda item: (item[0], item[2]["utility_per_rate"], item[2]["time"]), reverse=True)
        best_edr, best_idx, best_components = scored_candidates[0]
        if best_edr <= 0:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        selected_ids.add(str(chosen.id))
        used += int(best_components["rate"])
        covered_facets |= candidate_facets[str(chosen.id)]
        covered_query_tokens |= candidate_tokens[str(chosen.id)] & q_tokens

        steps.append(
            {
                "step": len(steps) + 1,
                "phase": "support_floor",
                "chosen": best_components,
                "cumulative_rate": int(used),
                "cumulative_expected_distortion_reduction": _trace_rd_float(
                    sum(float(step["chosen"]["expected_distortion_reduction"]) for step in steps)
                    + float(best_components["expected_distortion_reduction"])
                ),
                "covered_facet_count": len(covered_facets),
                "covered_query_token_count": len(covered_query_tokens),
                "top_rejected": [candidate for _value, _idx, candidate in scored_candidates[1 : 1 + max_trace_candidates]],
            }
        )

    while remaining and len(selected) < max_selected:
        scored_candidates: list[tuple[float, int, dict[str, Any]]] = []
        for i, memory in enumerate(remaining):
            mid = str(memory.id)
            cost = max(1, candidate_costs[mid])
            if used + cost > token_budget:
                continue
            components = _trace_rd_component_score(
                memory,
                question=question,
                route_label=route_label,
                q_tokens=q_tokens,
                candidate_tokens=candidate_tokens,
                candidate_facets=candidate_facets,
                candidate_costs=candidate_costs,
                candidate_base_gains=candidate_base_gains,
                stale_penalty=stale_penalty,
                selected=selected,
                covered_facets=covered_facets,
                covered_query_tokens=covered_query_tokens,
                selected_ids=selected_ids,
                min_t=min_t,
                max_t=max_t,
                rate_exponent=rate_exponent,
                rd_weights=rd_weights,
            )
            scored_candidates.append((float(components["utility_per_rate"]), i, components))

        if not scored_candidates:
            break
        scored_candidates.sort(key=lambda item: (item[0], item[2]["expected_distortion_reduction"], item[2]["time"]), reverse=True)
        best_value, best_idx, best_components = scored_candidates[0]
        if selected and best_value < min_value:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        selected_ids.add(str(chosen.id))
        used += int(best_components["rate"])
        covered_facets |= candidate_facets[str(chosen.id)]
        covered_query_tokens |= candidate_tokens[str(chosen.id)] & q_tokens

        steps.append(
            {
                "step": len(steps) + 1,
                "phase": "rate_distortion_greedy",
                "chosen": best_components,
                "cumulative_rate": int(used),
                "cumulative_expected_distortion_reduction": _trace_rd_float(
                    sum(float(step["chosen"]["expected_distortion_reduction"]) for step in steps)
                    + float(best_components["expected_distortion_reduction"])
                ),
                "covered_facet_count": len(covered_facets),
                "covered_query_token_count": len(covered_query_tokens),
                "top_rejected": [candidate for _value, _idx, candidate in scored_candidates[1 : 1 + max_trace_candidates]],
            }
        )

    if not selected:
        fallback = _take_ranked_under_token_budget(
            sorted(pool, key=lambda m: (_trace_rd_base_gain(m, question, route_label), m.time), reverse=True),
            token_budget,
        )
        return TraceRateDistortionSelection(
            selected=fallback,
            trace={
                "route_label": route_label,
                "candidate_count": len(pool),
                "token_budget": int(token_budget),
                "rate_exponent": _trace_rd_float(rate_exponent),
                "support_floor_scale": _trace_rd_float(support_floor_scale),
                "internal_pool_cap": int(internal_pool_cap),
                "rd_weights": rd_weights or {},
                "selection_rule": "fallback_contract_gain_under_budget",
                "steps": [],
                "total_rate": int(sum(_trace_rd_compact_cost(m, question, route_label) for m in fallback)),
                "selected_memory_ids": [str(m.id) for m in fallback],
            },
        )

    chronological = sorted(selected, key=lambda m: m.time)
    trace = {
        "route_label": route_label,
        "candidate_count": len(pool),
        "token_budget": int(token_budget),
        "rate_exponent": _trace_rd_float(rate_exponent),
        "support_floor_scale": _trace_rd_float(support_floor_scale),
        "internal_pool_cap": int(internal_pool_cap),
        "rd_weights": rd_weights or {},
        "selection_rule": "greedy_expected_distortion_reduction_per_rate",
        "steps": steps,
        "total_rate": int(sum(int(step["chosen"]["rate"]) for step in steps)),
        "total_expected_distortion_reduction": _trace_rd_float(
            sum(float(step["chosen"]["expected_distortion_reduction"]) for step in steps)
        ),
        "selected_memory_ids": [str(m.id) for m in chronological],
    }
    return TraceRateDistortionSelection(selected=chronological, trace=trace)


def _remove_explicit_old_version_records(memory_bank: List[MemoryItem]) -> List[MemoryItem]:
    filtered = [m for m in memory_bank if _explicit_old_version_record(m.text) is None]
    return filtered or list(memory_bank)


def select_stale_filtered_relevance_topk(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
) -> List[MemoryItem]:
    """Remove explicit stale/version records, then run relevance top-k."""
    if k <= 0 or not memory_bank:
        return []
    filtered = _remove_explicit_old_version_records(memory_bank)
    return select_relevance_topk(filtered, question, min(k, len(filtered)))


def select_stale_filtered_relevance_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
) -> List[MemoryItem]:
    """Remove explicit stale/version records, then run relevance token-budget selection."""
    if token_budget <= 0 or not memory_bank:
        return []
    filtered = _remove_explicit_old_version_records(memory_bank)
    return select_relevance_token_budget(filtered, question, token_budget)


def select_adaptive_stale_filtered_relevance_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    threshold: float = 0.35,
    min_items: int = 1,
) -> List[MemoryItem]:
    """Stale-filtered relevance with early stopping by relevance drop.

    The budget is a maximum, not a target. After stale old-version records are
    removed, chunks are ranked by relevance. Selection stops once relevance
    falls below `threshold * top_relevance`, which avoids filling the prompt
    with marginal chunks when the useful evidence is already covered.
    """
    if token_budget <= 0 or not memory_bank:
        return []

    filtered = _remove_explicit_old_version_records(memory_bank)
    scored = [
        (_relevance_score(question, m.text), m.time, m)
        for m in filtered
    ]
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if not scored:
        return []

    top_rel = scored[0][0]
    min_rel = top_rel * max(0.0, threshold)
    selected: List[MemoryItem] = []
    used = 0
    for rel, _time, m in scored:
        if len(selected) >= min_items and rel < min_rel:
            break
        cost = max(1, int(m.tokens))
        if used + cost <= token_budget:
            selected.append(m)
            used += cost
        if used >= token_budget:
            break

    return sorted(selected, key=lambda m: m.time)


def select_stale_filtered_coverage_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    alpha: float = 1.0,
    beta: float = 0.6,
    gamma: float = 0.4,
) -> List[MemoryItem]:
    """Stale filtering plus MMR-style coverage under a token budget.

    This targets chunk-level memory banks. Plain relevance can spend budget on
    near-duplicate chunks; this selector rewards query-token coverage and
    penalizes overlap with already selected chunks.
    """
    if token_budget <= 0 or not memory_bank:
        return []

    filtered = _remove_explicit_old_version_records(memory_bank)
    q_tokens = _content_token_set(question) or _token_set(question)
    candidate_tokens = {m.id: _content_token_set(m.text) or _token_set(m.text) for m in filtered}

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(filtered)
    used = 0

    while remaining:
        best_idx = -1
        best_value = float("-inf")
        for i, m in enumerate(remaining):
            cost = max(1, int(m.tokens))
            if used + cost > token_budget:
                continue

            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            coverage_gain = len((m_tokens & q_tokens) - covered_query_tokens) / max(1, len(q_tokens))
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            marginal = alpha * rel + beta * coverage_gain - gamma * redundancy
            value = marginal / math.sqrt(cost)
            if value > best_value:
                best_value = value
                best_idx = i

        if best_idx < 0:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        used += max(1, int(chosen.tokens))
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)


def _temporal_slot_score(memory: MemoryItem, slot_tokens: set[str], question_tokens: set[str]) -> float:
    text = str(memory.text)
    text_tokens = _content_token_set(text) or _token_set(text)
    slot_overlap = len(slot_tokens & text_tokens)
    question_overlap = len(question_tokens & text_tokens)
    source_date = str(getattr(memory, "date", "") or "")
    has_date = bool(_TEMPORAL_DATE_PATTERN.search(text) or source_date)
    has_temporal_verb = bool(_TEMPORAL_VERB_PATTERN.search(text))
    return (
        5.0 * slot_overlap
        + 0.8 * question_overlap
        + 2.0 * float(has_date)
        + 1.0 * float(has_temporal_verb)
        + 0.0001 * float(memory.time)
    )


def _temporal_pair_slot_score(memory: MemoryItem, slot: str, question: str) -> float:
    slot_tokens = _temporal_slot_tokens(slot)
    question_tokens = _content_token_set(question) or _token_set(question)
    base = _temporal_slot_score(memory, slot_tokens, question_tokens)
    text = " ".join(str(memory.text).lower().split())
    slot_text = " ".join(slot.lower().split())
    phrase_bonus = 0.0
    if slot_text and slot_text in text:
        phrase_bonus += min(8.0, 2.0 + 0.25 * len(slot_text.split()))
    quoted_terms = _quoted_temporal_items(slot)
    for term in quoted_terms:
        if term.lower() in text:
            phrase_bonus += 4.0
    source_date = str(getattr(memory, "date", "") or "")
    source_date_bonus = 1.5 if source_date else 0.0
    relative_bonus = 1.0 if re.search(r"\b(?:ago|last|next|today|yesterday|tomorrow)\b", text) else 0.0
    return base + phrase_bonus + source_date_bonus + relative_bonus


def select_temporal_pair_completion_evidence_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    question_date: str = "",
    per_slot_candidates: int = 3,
    max_slots: int = 6,
) -> List[MemoryItem]:
    """Select temporal evidence by completing all event slots before filling.

    Temporal failures are often pair-completion failures: the selector retrieves
    one salient event but misses the other event needed for elapsed-time or
    order reasoning. This v8 selector first gives each parsed event slot its own
    candidate allocation, then fills the remaining budget with high-scoring
    temporal bridge memories.
    """
    if token_budget <= 0 or not memory_bank:
        return []

    slots = _parse_temporal_slots(question)[:max_slots]
    if not slots:
        return select_stale_filtered_coverage_token_budget(memory_bank, question, token_budget)

    filtered = _remove_explicit_old_version_records(memory_bank)
    q_tokens = _content_token_set(question) or _token_set(question)
    anchor_date = _question_anchor_date(question, question_date)
    selected: List[MemoryItem] = []
    selected_ids: set[str] = set()
    used = 0

    if anchor_date is not None:
        anchor_ranked = sorted(
            filtered,
            key=lambda m: (
                -abs(((_parse_source_date(str(getattr(m, "date", "") or "")) or anchor_date) - anchor_date).days),
                1.5 * len(q_tokens & (_content_token_set(m.text) or _token_set(m.text)))
                + 1.0 * float(bool(_TEMPORAL_VERB_PATTERN.search(m.text)))
                + _relevance_score(question, m.text),
            ),
            reverse=True,
        )
        added_anchor = 0
        for memory in anchor_ranked:
            memory_date = _parse_source_date(str(getattr(memory, "date", "") or ""))
            if not memory_date:
                continue
            if abs((memory_date - anchor_date).days) > 3:
                continue
            cost = max(1, int(memory.tokens))
            if used + cost > token_budget:
                continue
            selected.append(memory)
            selected_ids.add(memory.id)
            used += cost
            added_anchor += 1
            if added_anchor >= 8:
                break

    for slot in slots:
        ranked = sorted(
            filtered,
            key=lambda m: (
                _temporal_pair_slot_score(m, slot, question),
                _relevance_score(slot, m.text),
                int(m.time),
            ),
            reverse=True,
        )
        added_for_slot = 0
        for memory in ranked:
            if memory.id in selected_ids:
                continue
            if _temporal_pair_slot_score(memory, slot, question) <= 1.0:
                break
            cost = max(1, int(memory.tokens))
            if used + cost > token_budget:
                continue
            selected.append(memory)
            selected_ids.add(memory.id)
            used += cost
            added_for_slot += 1
            if added_for_slot >= per_slot_candidates:
                break

    bridge_ranked = sorted(
        filtered,
        key=lambda m: (
            1.2 * len(q_tokens & (_content_token_set(m.text) or _token_set(m.text)))
            + 2.0 * float(bool(_TEMPORAL_DATE_PATTERN.search(m.text) or str(getattr(m, "date", "") or "")))
            + 1.5 * float(bool(_TEMPORAL_VERB_PATTERN.search(m.text)))
            + 0.0001 * float(m.time),
            _relevance_score(question, m.text),
        ),
        reverse=True,
    )
    for memory in bridge_ranked:
        if memory.id in selected_ids:
            continue
        cost = max(1, int(memory.tokens))
        if used + cost > token_budget:
            continue
        selected.append(memory)
        selected_ids.add(memory.id)
        used += cost

    return sorted(selected, key=lambda m: m.time)


def select_temporal_slot_evidence_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    per_slot_candidates: int = 3,
) -> List[MemoryItem]:
    """Select temporal evidence by covering each event slot in the question.

    Generic coverage can rank one event very highly and miss the competing
    event needed for elapsed-time/order questions. This selector first allocates
    budget across parsed event slots, then fills remaining budget with the
    existing stale-filtered coverage selector.
    """
    if token_budget <= 0 or not memory_bank:
        return []

    slots = _parse_temporal_slots(question)
    if not slots:
        return select_stale_filtered_coverage_token_budget(memory_bank, question, token_budget)

    filtered = _remove_explicit_old_version_records(memory_bank)
    question_tokens = _content_token_set(question) or _token_set(question)
    selected: List[MemoryItem] = []
    selected_ids: set[str] = set()
    used = 0

    for slot in slots:
        slot_tokens = _temporal_slot_tokens(slot)
        if not slot_tokens:
            continue
        ranked = sorted(
            filtered,
            key=lambda m: (
                _temporal_slot_score(m, slot_tokens, question_tokens),
                _relevance_score(slot, m.text),
                m.time,
            ),
            reverse=True,
        )
        added_for_slot = 0
        for memory in ranked:
            if memory.id in selected_ids:
                continue
            if _temporal_slot_score(memory, slot_tokens, question_tokens) <= 0:
                break
            cost = max(1, int(memory.tokens))
            if used + cost > token_budget:
                continue
            selected.append(memory)
            selected_ids.add(memory.id)
            used += cost
            added_for_slot += 1
            if added_for_slot >= per_slot_candidates:
                break

    if used < token_budget:
        remaining_budget = token_budget - used
        filler = select_stale_filtered_coverage_token_budget(filtered, question, remaining_budget)
        for memory in filler:
            if memory.id in selected_ids:
                continue
            cost = max(1, int(memory.tokens))
            if used + cost > token_budget:
                continue
            selected.append(memory)
            selected_ids.add(memory.id)
            used += cost

    return sorted(selected, key=lambda m: m.time)


def _base_score(
    memory: MemoryItem,
    question: str,
    min_time: int,
    max_time: int,
    selected: List[MemoryItem],
    alpha: float,
    beta: float,
    gamma: float,
) -> float:
    rel = _relevance_score(question, memory.text)
    rec = _recency_score(memory.time, min_time, max_time)
    if selected:
        conf = max(_conflict_score(memory.text, s.text) for s in selected)
    else:
        conf = 0.0
    return alpha * rel + beta * rec - gamma * conf


def _select_ours(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.2,
    gamma: float = 0.8,
    cost_mode: str = "ratio",
) -> List[MemoryItem]:
    if k <= 0 or not memory_bank:
        return []

    min_t = min(m.time for m in memory_bank)
    max_t = max(m.time for m in memory_bank)

    selected: List[MemoryItem] = []
    remaining = list(memory_bank)
    while remaining and len(selected) < k:
        best_idx = -1
        best_value = float("-inf")
        for i, m in enumerate(remaining):
            marginal = _base_score(m, question, min_t, max_t, selected, alpha, beta, gamma)
            if cost_mode == "none":
                value = marginal
            elif cost_mode == "sqrt":
                value = marginal / math.sqrt(max(1, m.tokens))
            elif cost_mode == "ratio":
                value = marginal / max(1, m.tokens)
            else:
                raise ValueError(f"Unsupported cost mode: {cost_mode}")
            if value > best_value:
                best_value = value
                best_idx = i

        selected.append(remaining.pop(best_idx))

    return sorted(selected, key=lambda m: m.time)


def select_ours_min(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.2,
    gamma: float = 0.8,
) -> List[MemoryItem]:
    return _select_ours(memory_bank, question, k, alpha, beta, gamma, cost_mode="ratio")


def select_ours_score(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.2,
    gamma: float = 0.8,
) -> List[MemoryItem]:
    return _select_ours(memory_bank, question, k, alpha, beta, gamma, cost_mode="none")


def select_ours_sqrt_cost(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.2,
    gamma: float = 0.8,
) -> List[MemoryItem]:
    return _select_ours(memory_bank, question, k, alpha, beta, gamma, cost_mode="sqrt")


def select_ours_coverage(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.5,
    gamma: float = 0.2,
) -> List[MemoryItem]:
    """Greedy MMR-style selector for count budgets.

    The MVP score/token selector performed badly on LongMemEval-S because long
    sessions often carry the answer. This variant keeps the budget as memory
    count and optimizes marginal evidence coverage instead of shortness.
    """
    if k <= 0 or not memory_bank:
        return []

    q_tokens = _token_set(question)
    candidate_tokens = {m.id: _token_set(m.text) for m in memory_bank}

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(memory_bank)
    while remaining and len(selected) < k:
        best_idx = -1
        best_value = float("-inf")
        for i, m in enumerate(remaining):
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            new_query_hits = (m_tokens & q_tokens) - covered_query_tokens
            coverage_gain = len(new_query_hits) / max(1, len(q_tokens))
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            value = alpha * rel + beta * coverage_gain - gamma * redundancy
            if value > best_value:
                best_value = value
                best_idx = i

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)


def select_ours_temporal(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    delta: float = 0.8,
) -> List[MemoryItem]:
    """Coverage selector with explicit recency bias.

    This is a V2.5 bridge between coverage-only selection and a future
    versioned memory graph. It targets update/conflict tasks where newer
    memories should often override stale high-overlap memories.
    """
    if k <= 0 or not memory_bank:
        return []

    q_tokens = _token_set(question)
    candidate_tokens = {m.id: _token_set(m.text) for m in memory_bank}
    min_t = min(m.time for m in memory_bank)
    max_t = max(m.time for m in memory_bank)

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(memory_bank)
    while remaining and len(selected) < k:
        best_idx = -1
        best_value = float("-inf")
        for i, m in enumerate(remaining):
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            new_query_hits = (m_tokens & q_tokens) - covered_query_tokens
            coverage_gain = len(new_query_hits) / max(1, len(q_tokens))
            recency = _recency_score(m.time, min_t, max_t)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            value = alpha * rel + beta * coverage_gain + delta * recency - gamma * redundancy
            if value > best_value:
                best_value = value
                best_idx = i

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)


def _stale_penalties(
    memory_bank: List[MemoryItem],
    question: str,
    candidate_tokens: dict[str, set[str]],
    rel_threshold: float = 0.02,
    overlap_threshold: float = 0.15,
) -> dict[str, float]:
    penalties: dict[str, float] = {}
    rels = {m.id: _relevance_score(question, m.text) for m in memory_bank}
    for m in memory_bank:
        penalty = 0.0
        m_tokens = candidate_tokens[m.id]
        if rels[m.id] < rel_threshold:
            penalties[m.id] = 0.0
            continue
        for newer in memory_bank:
            if newer.time <= m.time or rels[newer.id] < rel_threshold:
                continue
            overlap = _jaccard(m_tokens, candidate_tokens[newer.id])
            if overlap >= overlap_threshold:
                time_gap = newer.time - m.time
                penalty = max(penalty, overlap * (1.0 + min(1.0, time_gap / max(1, newer.time))))
        penalties[m.id] = min(1.0, penalty)
    return penalties


def _versioned_stale_penalties(
    memory_bank: List[MemoryItem],
    question: str,
    candidate_tokens: dict[str, set[str]],
    rel_threshold: float = 0.02,
    overlap_threshold: float = 0.15,
    attribute_threshold: float = 0.55,
) -> dict[str, float]:
    """Stale penalties with lightweight structured version records.

    This keeps the lexical stale detector as a fallback, then adds a structured
    penalty for explicit old-version records whose attribute matches the query.
    """
    penalties = _stale_penalties(
        memory_bank,
        question,
        candidate_tokens,
        rel_threshold=rel_threshold,
        overlap_threshold=overlap_threshold,
    )
    if _is_historical_query(question):
        return penalties

    q_attr = _content_token_set(question)
    if not q_attr:
        return penalties

    for m in memory_bank:
        record = _explicit_old_version_record(m.text)
        if record is None:
            continue
        attribute, _value = record
        attr_tokens = _content_token_set(attribute)
        attr_match = _jaccard(q_attr, attr_tokens)
        if attr_match >= attribute_threshold:
            penalties[m.id] = 1.0
    return penalties


def _has_query_matched_version_record(
    memory_bank: List[MemoryItem],
    question: str,
    attribute_threshold: float = 0.55,
) -> bool:
    if _is_historical_query(question):
        return False
    q_attr = _content_token_set(question)
    if not q_attr:
        return False
    for m in memory_bank:
        record = _explicit_old_version_record(m.text)
        if record is None:
            continue
        attribute, _value = record
        if _jaccard(q_attr, _content_token_set(attribute)) >= attribute_threshold:
            return True
    return False


def _query_matched_old_version_ids(
    memory_bank: List[MemoryItem],
    question: str,
    attribute_threshold: float = 0.55,
) -> set[str]:
    """Return old-version record ids whose attribute matches the current query."""
    if _is_historical_query(question):
        return set()
    q_attr = _content_token_set(question)
    if not q_attr:
        return set()
    out: set[str] = set()
    for m in memory_bank:
        record = _explicit_old_version_record(m.text)
        if record is None:
            continue
        attribute, _value = record
        if _jaccard(q_attr, _content_token_set(attribute)) >= attribute_threshold:
            out.add(m.id)
    return out


def _query_temporal_profile(question: str) -> tuple[float, float]:
    text = " ".join(_tokenize(question))
    tokens = set(text.split())

    historical_markers = {
        "before",
        "previous",
        "previously",
        "prior",
        "earlier",
        "old",
        "original",
        "first",
        "initial",
        "during",
    }
    current_markers = {
        "now",
        "current",
        "currently",
        "latest",
        "recent",
        "recently",
        "new",
        "updated",
        "changed",
        "final",
        "still",
        "today",
    }

    if tokens & historical_markers:
        return 0.0, 0.0
    if tokens & current_markers or "most recent" in text or "right now" in text:
        return 1.0, 1.0

    state_patterns = (
        r"\bwhat (is|are|was|were) my\b",
        r"\bwhere (do|did|am|was) i\b",
        r"\bwhich .* (do|did) i\b",
        r"\bwho (is|was) my\b",
        r"\bwhat .* did i\b",
        r"\bhow many .* (do|did|have) i\b",
    )
    if any(re.search(pattern, text) for pattern in state_patterns):
        return 0.7, 0.8

    return 0.25, 0.0


def _memory_conditioned_temporal_profile(
    memory_bank: List[MemoryItem],
    question: str,
    candidate_tokens: dict[str, set[str]],
    rel_threshold: float = 0.02,
    overlap_threshold: float = 0.15,
) -> tuple[float, float]:
    """Estimate temporal/stale pressure from both query and memory versions.

    Query-only temporal gating misses many update questions because they do not
    explicitly say "latest" or "current". This helper turns the gate on when
    query-relevant memories contain high-overlap candidates at different times,
    which is a lightweight proxy for competing versions of the same fact.
    """
    query_temporal, query_suppress = _query_temporal_profile(question)
    if query_temporal == 0.0 and query_suppress == 0.0:
        return 0.0, 0.0

    rels = {m.id: _relevance_score(question, m.text) for m in memory_bank}
    max_rel = max(rels.values(), default=0.0)
    if max_rel <= 0.0:
        return query_temporal, query_suppress

    effective_rel_threshold = max(rel_threshold, max_rel * 0.35)
    relevant = [m for m in memory_bank if rels[m.id] >= effective_rel_threshold]
    version_strength = 0.0

    for i, m in enumerate(relevant):
        for other in relevant[i + 1 :]:
            if m.time == other.time:
                continue
            overlap = _jaccard(candidate_tokens[m.id], candidate_tokens[other.id])
            if overlap >= overlap_threshold:
                version_strength = max(version_strength, overlap)

    if version_strength <= 0.0:
        return query_temporal, query_suppress

    memory_temporal = min(1.0, 0.4 + version_strength)
    memory_suppress = min(1.0, 0.5 + version_strength)
    return max(query_temporal, memory_temporal), max(query_suppress, memory_suppress)


def select_ours_temporal_suppress(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    delta: float = 0.8,
    eta: float = 1.0,
) -> List[MemoryItem]:
    """Temporal coverage with stale-memory suppression."""
    if k <= 0 or not memory_bank:
        return []

    q_tokens = _token_set(question)
    candidate_tokens = {m.id: _token_set(m.text) for m in memory_bank}
    stale = _stale_penalties(memory_bank, question, candidate_tokens)
    min_t = min(m.time for m in memory_bank)
    max_t = max(m.time for m in memory_bank)

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(memory_bank)
    while remaining and len(selected) < k:
        best_idx = -1
        best_value = float("-inf")
        for i, m in enumerate(remaining):
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            new_query_hits = (m_tokens & q_tokens) - covered_query_tokens
            coverage_gain = len(new_query_hits) / max(1, len(q_tokens))
            recency = _recency_score(m.time, min_t, max_t)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            value = (
                alpha * rel
                + beta * coverage_gain
                + delta * recency
                - gamma * redundancy
                - eta * stale[m.id]
            )
            if value > best_value:
                best_value = value
                best_idx = i

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)


def select_ours_memory_temporal(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    delta: float = 0.8,
    eta: float = 1.0,
) -> List[MemoryItem]:
    """Query + memory-conditioned temporal selection.

    Unlike `select_ours_query_temporal`, this selector enables recency and stale
    suppression when the memory bank itself contains query-relevant competing
    versions across time.
    """
    if k <= 0 or not memory_bank:
        return []

    candidate_tokens = {m.id: _token_set(m.text) for m in memory_bank}
    temporal_scale, suppress_scale = _memory_conditioned_temporal_profile(
        memory_bank,
        question,
        candidate_tokens,
    )
    return select_ours_temporal_suppress(
        memory_bank,
        question,
        k,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        delta=delta * temporal_scale,
        eta=eta * suppress_scale,
    )


def select_ours_versioned(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    delta: float = 0.8,
    eta: float = 1.2,
) -> List[MemoryItem]:
    """V3-lite selector with structured stale-version suppression.

    It parses explicit old-version records into an approximate
    (attribute, value, time) form and suppresses older values when the current
    query asks for the same attribute.
    """
    if k <= 0 or not memory_bank:
        return []

    q_tokens = _token_set(question)
    candidate_tokens = {m.id: _token_set(m.text) for m in memory_bank}
    stale = _versioned_stale_penalties(memory_bank, question, candidate_tokens)
    temporal_scale, suppress_scale = _memory_conditioned_temporal_profile(
        memory_bank,
        question,
        candidate_tokens,
    )
    suppress_scale = max(1.0, suppress_scale)
    min_t = min(m.time for m in memory_bank)
    max_t = max(m.time for m in memory_bank)

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(memory_bank)
    while remaining and len(selected) < k:
        best_idx = -1
        best_value = float("-inf")
        for i, m in enumerate(remaining):
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            new_query_hits = (m_tokens & q_tokens) - covered_query_tokens
            coverage_gain = len(new_query_hits) / max(1, len(q_tokens))
            recency = _recency_score(m.time, min_t, max_t)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            value = (
                alpha * rel
                + beta * coverage_gain
                + delta * temporal_scale * recency
                - gamma * redundancy
                - eta * suppress_scale * stale[m.id]
            )
            if value > best_value:
                best_value = value
                best_idx = i

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)


def select_ours_routed_versioned(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
) -> List[MemoryItem]:
    """Route between versioned and coverage selection.

    Versioned suppression is useful when an explicit version conflict is
    detected. Otherwise, fall back to coverage selection to avoid clean
    benchmark regression.
    """
    if _has_query_matched_version_record(memory_bank, question):
        return select_ours_versioned(
            memory_bank,
            question,
            k,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
    return select_ours_coverage(
        memory_bank,
        question,
        k,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )


def select_ours_versioned_strict(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
) -> List[MemoryItem]:
    """Versioned selector that removes query-matched stale records first."""
    if k <= 0 or not memory_bank:
        return []
    stale_ids = {m.id for m in memory_bank if _explicit_old_version_record(m.text) is not None}
    filtered = [m for m in memory_bank if m.id not in stale_ids]
    if not filtered:
        filtered = list(memory_bank)
    return select_ours_versioned(
        filtered,
        question,
        min(k, len(filtered)),
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )


def select_ours_versioned_strict_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    delta: float = 0.8,
    eta: float = 1.2,
) -> List[MemoryItem]:
    """Strict versioned selector under an estimated token budget."""
    if token_budget <= 0 or not memory_bank:
        return []

    stale_ids = {m.id for m in memory_bank if _explicit_old_version_record(m.text) is not None}
    filtered = [m for m in memory_bank if m.id not in stale_ids]
    if not filtered:
        filtered = list(memory_bank)

    q_tokens = _token_set(question)
    candidate_tokens = {m.id: _token_set(m.text) for m in filtered}
    stale = _versioned_stale_penalties(filtered, question, candidate_tokens)
    temporal_scale, suppress_scale = _memory_conditioned_temporal_profile(
        filtered,
        question,
        candidate_tokens,
    )
    suppress_scale = max(1.0, suppress_scale)
    min_t = min(m.time for m in filtered)
    max_t = max(m.time for m in filtered)

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(filtered)
    used = 0
    while remaining:
        best_idx = -1
        best_value = float("-inf")
        for i, m in enumerate(remaining):
            cost = max(1, int(m.tokens))
            if used + cost > token_budget:
                continue
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            new_query_hits = (m_tokens & q_tokens) - covered_query_tokens
            coverage_gain = len(new_query_hits) / max(1, len(q_tokens))
            recency = _recency_score(m.time, min_t, max_t)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            utility = (
                alpha * rel
                + beta * coverage_gain
                + delta * temporal_scale * recency
                - gamma * redundancy
                - eta * suppress_scale * stale[m.id]
            )
            value = utility / cost
            if value > best_value:
                best_value = value
                best_idx = i

        if best_idx < 0:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        used += max(1, int(chosen.tokens))
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens
        if used >= token_budget:
            break

    return sorted(selected, key=lambda m: m.time)


def select_ours_routed_versioned_strict(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
) -> List[MemoryItem]:
    """Route to strict stale filtering only when old-version records match."""
    if any(_explicit_old_version_record(m.text) is not None for m in memory_bank):
        return select_ours_versioned_strict(
            memory_bank,
            question,
            k,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
    return select_ours_coverage(
        memory_bank,
        question,
        k,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )


def select_ours_routed_versioned_strict_plus(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
) -> List[MemoryItem]:
    """Strict version filter with a relevance-heavy fallback.

    The strict selector works well when old-version records are present. Mixed
    temporal stress showed that the ordinary coverage fallback is weak for
    non-versioned multi-session distractors, where relevance top-k is stronger.
    This variant keeps strict filtering for versioned cases and falls back to
    relevance top-k otherwise.
    """
    if any(_explicit_old_version_record(m.text) is not None for m in memory_bank):
        return select_ours_versioned_strict(
            memory_bank,
            question,
            k,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
    return select_relevance_topk(memory_bank, question, k)


def select_ours_routed_versioned_strict_plus_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
) -> List[MemoryItem]:
    """Strict plus selector under an estimated token budget."""
    if any(_explicit_old_version_record(m.text) is not None for m in memory_bank):
        return select_ours_versioned_strict_token_budget(
            memory_bank,
            question,
            token_budget,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
    return select_relevance_token_budget(memory_bank, question, token_budget)


def select_versioned_latest_evidence(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.2,
    beta: float = 0.4,
    gamma: float = 0.15,
    delta: float = 1.0,
) -> List[MemoryItem]:
    """Version-aware selector that favors the latest query-relevant evidence.

    This is a V3-lite bridge toward a versioned memory graph. When explicit
    old-version records are present, removing them is not enough: the selector
    must actively prefer the latest evidence for the same queried attribute.
    """
    if k <= 0 or not memory_bank:
        return []

    filtered = [m for m in memory_bank if _explicit_old_version_record(m.text) is None]
    if not filtered:
        filtered = list(memory_bank)

    q_tokens = _content_token_set(question) or _token_set(question)
    candidate_tokens = {m.id: _content_token_set(m.text) or _token_set(m.text) for m in filtered}
    min_t = min(m.time for m in filtered)
    max_t = max(m.time for m in filtered)

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(filtered)
    while remaining and len(selected) < k:
        best_idx = -1
        best_value = float("-inf")
        for i, m in enumerate(remaining):
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            coverage_gain = len((m_tokens & q_tokens) - covered_query_tokens) / max(1, len(q_tokens))
            recency = _recency_score(m.time, min_t, max_t)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            # Relevance gates recency so unrelated recent memories do not win
            # purely because they are latest.
            recency_bonus = delta * recency * (0.25 + min(1.0, 8.0 * rel))
            value = alpha * rel + beta * coverage_gain + recency_bonus - gamma * redundancy
            if value > best_value:
                best_value = value
                best_idx = i

        if best_idx < 0:
            break
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)


def select_routed_versioned_latest_evidence(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.2,
    beta: float = 0.4,
    gamma: float = 0.15,
) -> List[MemoryItem]:
    """Use versioned-latest selection only when version records are present."""
    if any(_explicit_old_version_record(m.text) is not None for m in memory_bank):
        return select_versioned_latest_evidence(
            memory_bank,
            question,
            k,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
    return select_relevance_topk(memory_bank, question, k)


def select_versioned_latest_evidence_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    alpha: float = 1.2,
    beta: float = 0.4,
    gamma: float = 0.15,
    delta: float = 1.0,
) -> List[MemoryItem]:
    """Token-budget version of versioned latest evidence selection."""
    if token_budget <= 0 or not memory_bank:
        return []

    filtered = [m for m in memory_bank if _explicit_old_version_record(m.text) is None]
    if not filtered:
        filtered = list(memory_bank)

    q_tokens = _content_token_set(question) or _token_set(question)
    candidate_tokens = {m.id: _content_token_set(m.text) or _token_set(m.text) for m in filtered}
    min_t = min(m.time for m in filtered)
    max_t = max(m.time for m in filtered)

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(filtered)
    used = 0
    while remaining:
        best_idx = -1
        best_value = float("-inf")
        for i, m in enumerate(remaining):
            cost = max(1, int(m.tokens))
            if used + cost > token_budget:
                continue
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            coverage_gain = len((m_tokens & q_tokens) - covered_query_tokens) / max(1, len(q_tokens))
            recency = _recency_score(m.time, min_t, max_t)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            recency_bonus = delta * recency * (0.25 + min(1.0, 8.0 * rel))
            # For versioned updates, the answer often lives in long user
            # sessions. Strong cost normalization over-selects short
            # distractors, so the token budget is enforced as a hard
            # constraint rather than as a divisor in the objective.
            value = alpha * rel + beta * coverage_gain + recency_bonus - gamma * redundancy
            if value > best_value:
                best_value = value
                best_idx = i

        if best_idx < 0:
            break
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        used += max(1, int(chosen.tokens))
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens
        if used >= token_budget:
            break

    return sorted(selected, key=lambda m: m.time)


def select_routed_versioned_latest_evidence_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    alpha: float = 1.2,
    beta: float = 0.4,
    gamma: float = 0.15,
) -> List[MemoryItem]:
    """Use versioned-latest token-budget selection when version records exist."""
    if any(_explicit_old_version_record(m.text) is not None for m in memory_bank):
        return select_versioned_latest_evidence_token_budget(
            memory_bank,
            question,
            token_budget,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
    return select_relevance_token_budget(memory_bank, question, token_budget)


def _compact_evidence_cost(memory: MemoryItem, question: str) -> int:
    if _explicit_old_version_record(memory.text) is not None:
        return 48
    q_tokens = _content_token_set(question) or _token_set(question)
    sentences = re.split(r"(?<=[.!?])\s+|(?:\s+(?=user:|assistant:))", " ".join(memory.text.split()))
    useful = 0
    for sent in sentences:
        s_tokens = _content_token_set(sent) or _token_set(sent)
        overlap = len(q_tokens & s_tokens)
        has_value = bool(re.search(r"\b(?:\d+(?::\d+)?|\$[\d,]+|monday|tuesday|wednesday|thursday|friday|saturday|sunday|minutes?|hours?|days?|weeks?|months?|years?)\b", sent, flags=re.IGNORECASE))
        if overlap >= 2 or has_value:
            useful += 1
        if useful >= 3:
            break
    # Approximate the eventual evidence-table footprint, not the raw chunk.
    return 96 + 128 * useful


def select_versioned_compact_evidence_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    alpha: float = 1.2,
    beta: float = 0.4,
    gamma: float = 0.15,
    delta: float = 1.0,
) -> List[MemoryItem]:
    """Select memories by estimated compact evidence footprint.

    This is intended for `composition_mode=versioned_evidence_table`: long raw
    chunks are allowed when they can be compressed into a few relevant
    evidence rows.
    """
    if token_budget <= 0 or not memory_bank:
        return []

    filtered = [m for m in memory_bank if _explicit_old_version_record(m.text) is None]
    if not filtered:
        filtered = list(memory_bank)

    q_tokens = _content_token_set(question) or _token_set(question)
    candidate_tokens = {m.id: _content_token_set(m.text) or _token_set(m.text) for m in filtered}
    compact_costs = {m.id: _compact_evidence_cost(m, question) for m in filtered}
    min_t = min(m.time for m in filtered)
    max_t = max(m.time for m in filtered)

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(filtered)
    used = 0
    while remaining:
        best_idx = -1
        best_value = float("-inf")
        best_cost = 0
        for i, m in enumerate(remaining):
            cost = compact_costs[m.id]
            if used + cost > token_budget:
                continue
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            coverage_gain = len((m_tokens & q_tokens) - covered_query_tokens) / max(1, len(q_tokens))
            recency = _recency_score(m.time, min_t, max_t)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            recency_bonus = delta * recency * (0.25 + min(1.0, 8.0 * rel))
            utility = alpha * rel + beta * coverage_gain + recency_bonus - gamma * redundancy
            value = utility / math.sqrt(cost)
            if value > best_value:
                best_value = value
                best_idx = i
                best_cost = cost

        if best_idx < 0:
            break
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        used += best_cost
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)


def select_routed_versioned_compact_evidence_token_budget(
    memory_bank: List[MemoryItem],
    question: str,
    token_budget: int,
    alpha: float = 1.2,
    beta: float = 0.4,
    gamma: float = 0.15,
) -> List[MemoryItem]:
    """Route to compact-cost versioned selection when version records exist."""
    if any(_explicit_old_version_record(m.text) is not None for m in memory_bank):
        return select_versioned_compact_evidence_token_budget(
            memory_bank,
            question,
            token_budget,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
    return select_relevance_token_budget(memory_bank, question, token_budget)


def select_ours_query_temporal(
    memory_bank: List[MemoryItem],
    question: str,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    delta: float = 0.8,
    eta: float = 1.0,
) -> List[MemoryItem]:
    """Query-conditioned temporal selection.

    Recency and stale suppression are applied only when the query looks like it
    asks for a current/profile-like value. Historical queries disable the
    temporal override so older memories can still be selected.
    """
    temporal_scale, suppress_scale = _query_temporal_profile(question)
    return select_ours_temporal_suppress(
        memory_bank,
        question,
        k,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        delta=delta * temporal_scale,
        eta=eta * suppress_scale,
    )


def select_ours_adaptive(
    memory_bank: List[MemoryItem],
    question: str,
    max_k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.0,
    threshold: float = 0.05,
    min_k: int = 1,
) -> List[MemoryItem]:
    """Coverage selector with early stopping under a max memory budget.

    It uses the same objective as `select_ours_coverage`, but stops when the
    best candidate no longer adds enough marginal query coverage. This targets
    the observed over-retrieval failure mode where evidence recall improves
    while answer accuracy drops.
    """
    if max_k <= 0 or not memory_bank:
        return []

    q_tokens = _token_set(question)
    candidate_tokens = {m.id: _token_set(m.text) for m in memory_bank}

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(memory_bank)
    while remaining and len(selected) < max_k:
        best_idx = -1
        best_value = float("-inf")
        best_coverage_gain = 0.0
        for i, m in enumerate(remaining):
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            new_query_hits = (m_tokens & q_tokens) - covered_query_tokens
            coverage_gain = len(new_query_hits) / max(1, len(q_tokens))
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            value = alpha * rel + beta * coverage_gain - gamma * redundancy
            if value > best_value:
                best_value = value
                best_idx = i
                best_coverage_gain = coverage_gain

        if len(selected) >= min_k and best_coverage_gain < threshold:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)


def select_ours_memory_temporal_adaptive(
    memory_bank: List[MemoryItem],
    question: str,
    max_k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    delta: float = 0.8,
    eta: float = 1.0,
    threshold: float = 0.05,
    min_k: int = 1,
) -> List[MemoryItem]:
    """Memory-conditioned temporal selector with early stopping."""
    if max_k <= 0 or not memory_bank:
        return []

    candidate_tokens = {m.id: _token_set(m.text) for m in memory_bank}
    temporal_scale, suppress_scale = _memory_conditioned_temporal_profile(
        memory_bank,
        question,
        candidate_tokens,
    )
    return select_ours_temporal_suppress_adaptive(
        memory_bank,
        question,
        max_k,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        delta=delta * temporal_scale,
        eta=eta * suppress_scale,
        threshold=threshold,
        min_k=min_k,
    )


def select_ours_versioned_adaptive(
    memory_bank: List[MemoryItem],
    question: str,
    max_k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    delta: float = 0.8,
    eta: float = 1.2,
    threshold: float = 0.05,
    min_k: int = 1,
) -> List[MemoryItem]:
    """V3-lite versioned selector with early stopping."""
    if max_k <= 0 or not memory_bank:
        return []

    q_tokens = _token_set(question)
    candidate_tokens = {m.id: _token_set(m.text) for m in memory_bank}
    stale = _versioned_stale_penalties(memory_bank, question, candidate_tokens)
    temporal_scale, suppress_scale = _memory_conditioned_temporal_profile(
        memory_bank,
        question,
        candidate_tokens,
    )
    suppress_scale = max(1.0, suppress_scale)
    min_t = min(m.time for m in memory_bank)
    max_t = max(m.time for m in memory_bank)

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(memory_bank)
    while remaining and len(selected) < max_k:
        best_idx = -1
        best_value = float("-inf")
        best_gain = 0.0
        for i, m in enumerate(remaining):
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            new_query_hits = (m_tokens & q_tokens) - covered_query_tokens
            coverage_gain = len(new_query_hits) / max(1, len(q_tokens))
            recency = _recency_score(m.time, min_t, max_t)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            stale_penalty = eta * suppress_scale * stale[m.id]
            value = (
                alpha * rel
                + beta * coverage_gain
                + delta * temporal_scale * recency
                - gamma * redundancy
                - stale_penalty
            )
            gain = coverage_gain + delta * temporal_scale * recency - stale_penalty
            if value > best_value:
                best_value = value
                best_idx = i
                best_gain = gain

        if len(selected) >= min_k and best_gain < threshold:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)


def select_ours_routed_versioned_adaptive(
    memory_bank: List[MemoryItem],
    question: str,
    max_k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    threshold: float = 0.05,
    min_k: int = 1,
) -> List[MemoryItem]:
    """Routed versioned selector with early stopping fallback."""
    if _has_query_matched_version_record(memory_bank, question):
        return select_ours_versioned_adaptive(
            memory_bank,
            question,
            max_k,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            threshold=threshold,
            min_k=min_k,
        )
    return select_ours_adaptive(
        memory_bank,
        question,
        max_k,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        threshold=threshold,
        min_k=min_k,
    )


def select_ours_query_temporal_adaptive(
    memory_bank: List[MemoryItem],
    question: str,
    max_k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    delta: float = 0.8,
    eta: float = 1.0,
    threshold: float = 0.05,
    min_k: int = 1,
) -> List[MemoryItem]:
    """Query-conditioned temporal selection with early stopping."""
    temporal_scale, suppress_scale = _query_temporal_profile(question)
    return select_ours_temporal_suppress_adaptive(
        memory_bank,
        question,
        max_k,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        delta=delta * temporal_scale,
        eta=eta * suppress_scale,
        threshold=threshold,
        min_k=min_k,
    )


def select_ours_temporal_suppress_adaptive(
    memory_bank: List[MemoryItem],
    question: str,
    max_k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    delta: float = 0.8,
    eta: float = 1.0,
    threshold: float = 0.05,
    min_k: int = 1,
) -> List[MemoryItem]:
    """Temporal stale-suppression selector with early stopping."""
    if max_k <= 0 or not memory_bank:
        return []

    q_tokens = _token_set(question)
    candidate_tokens = {m.id: _token_set(m.text) for m in memory_bank}
    stale = _stale_penalties(memory_bank, question, candidate_tokens)
    min_t = min(m.time for m in memory_bank)
    max_t = max(m.time for m in memory_bank)

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(memory_bank)
    while remaining and len(selected) < max_k:
        best_idx = -1
        best_value = float("-inf")
        best_temporal_gain = 0.0
        for i, m in enumerate(remaining):
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            new_query_hits = (m_tokens & q_tokens) - covered_query_tokens
            coverage_gain = len(new_query_hits) / max(1, len(q_tokens))
            recency = _recency_score(m.time, min_t, max_t)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            value = (
                alpha * rel
                + beta * coverage_gain
                + delta * recency
                - gamma * redundancy
                - eta * stale[m.id]
            )
            temporal_gain = coverage_gain + delta * recency - eta * stale[m.id]
            if value > best_value:
                best_value = value
                best_idx = i
                best_temporal_gain = temporal_gain

        if len(selected) >= min_k and best_temporal_gain < threshold:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)


def select_ours_temporal_adaptive(
    memory_bank: List[MemoryItem],
    question: str,
    max_k: int,
    alpha: float = 1.0,
    beta: float = 0.25,
    gamma: float = 0.2,
    delta: float = 0.8,
    threshold: float = 0.05,
    min_k: int = 1,
) -> List[MemoryItem]:
    """Temporal coverage selector with early stopping."""
    if max_k <= 0 or not memory_bank:
        return []

    q_tokens = _token_set(question)
    candidate_tokens = {m.id: _token_set(m.text) for m in memory_bank}
    min_t = min(m.time for m in memory_bank)
    max_t = max(m.time for m in memory_bank)

    selected: List[MemoryItem] = []
    covered_query_tokens: set[str] = set()
    remaining = list(memory_bank)
    while remaining and len(selected) < max_k:
        best_idx = -1
        best_value = float("-inf")
        best_temporal_gain = 0.0
        for i, m in enumerate(remaining):
            m_tokens = candidate_tokens[m.id]
            rel = _relevance_score(question, m.text)
            new_query_hits = (m_tokens & q_tokens) - covered_query_tokens
            coverage_gain = len(new_query_hits) / max(1, len(q_tokens))
            recency = _recency_score(m.time, min_t, max_t)
            if selected:
                redundancy = max(_jaccard(m_tokens, candidate_tokens[s.id]) for s in selected)
            else:
                redundancy = 0.0
            value = alpha * rel + beta * coverage_gain + delta * recency - gamma * redundancy
            temporal_gain = coverage_gain + delta * recency
            if value > best_value:
                best_value = value
                best_idx = i
                best_temporal_gain = temporal_gain

        if len(selected) >= min_k and best_temporal_gain < threshold:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        covered_query_tokens |= candidate_tokens[chosen.id] & q_tokens

    return sorted(selected, key=lambda m: m.time)
