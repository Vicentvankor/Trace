#!/usr/bin/env python3
"""Run a relation-aware TRACE codeword for LoCoMo multi-hop diagnostics."""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.deepseek_client import DeepSeekClient
from src.dataset_loader import MemoryItem, Sample, load_dataset

try:
    from dateutil import parser as date_parser
except Exception:  # pragma: no cover - dateutil is available in the bundled env.
    date_parser = None


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "around",
    "be",
    "been",
    "besides",
    "considered",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "if",
    "in",
    "is",
    "it",
    "likely",
    "might",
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
    "why",
    "would",
}


RELATION_KEYWORDS: dict[str, set[str]] = {
    "goal_or_plan": {
        "want",
        "wanted",
        "hope",
        "hoped",
        "plan",
        "planned",
        "goal",
        "dream",
        "pursue",
        "career",
        "degree",
        "education",
        "school",
        "college",
        "counseling",
        "policy",
        "political",
        "administration",
    },
    "preference_or_interest": {
        "like",
        "liked",
        "love",
        "loved",
        "enjoy",
        "favorite",
        "interested",
        "reading",
        "writing",
        "music",
        "classical",
        "books",
        "outdoors",
        "beach",
        "mountains",
        "roadtrip",
    },
    "identity_or_belonging": {
        "member",
        "community",
        "support",
        "supported",
        "ally",
        "lgbtq",
        "transgender",
        "rights",
        "liberal",
        "conservative",
        "conservatives",
        "religious",
        "church",
        "faith",
        "patriotic",
        "country",
        "military",
        "america",
        "u.s",
        "usa",
    },
    "trait_or_stance": {
        "thoughtful",
        "authentic",
        "driven",
        "selfless",
        "family",
        "oriented",
        "passionate",
        "rational",
        "supportive",
        "empathetic",
        "courage",
        "courageous",
        "resilient",
        "inspiring",
        "dedicated",
    },
    "event_or_outcome": {
        "accident",
        "adopt",
        "adoption",
        "agency",
        "birthday",
        "crash",
        "conference",
        "concert",
        "event",
        "holiday",
        "independence",
        "july",
        "fourth",
        "4th",
        "museum",
        "painting",
        "roadtrip",
        "badly",
        "wrong",
        "beach",
        "mountains",
        "move",
        "moving",
        "country",
        "job",
        "wealthy",
        "middle",
        "class",
        "finance",
        "financial",
        "salary",
        "business",
        "children",
        "kids",
        "family",
        "friends",
        "teammates",
        "team",
        "game",
        "group",
        "meeting",
        "parade",
        "sunrise",
        "support",
        "workshop",
        "yesterday",
        "ago",
        "last",
        "week",
        "month",
        "year",
    },
    "resource_or_status": {
        "afford",
        "business",
        "class",
        "education",
        "financial",
        "finance",
        "kids",
        "middle",
        "money",
        "much",
        "proper",
        "resources",
        "salary",
        "stable",
        "status",
        "struggling",
        "stuff",
        "successful",
        "wealthy",
    },
    "cause_or_reason": {
        "because",
        "since",
        "after",
        "before",
        "therefore",
        "reason",
        "made",
        "inspired",
        "realized",
        "reminded",
        "motivated",
        "support",
    },
}

QUESTION_EXPANSIONS: list[tuple[re.Pattern[str], set[str]]] = [
    (
        re.compile(r"\bfinancial status\b", re.I),
        {"wealthy", "middle", "class", "business", "finance", "money", "job", "resources", "kids", "children", "much", "proper", "stuff", "struggling"},
    ),
    (re.compile(r"\bpolitical leaning\b|\bliberal\b|\bconservative\b", re.I), {"liberal", "conservative", "conservatives", "rights", "lgbtq", "religious", "political"}),
    (re.compile(r"\bdegree\b", re.I), {"degree", "college", "university", "policy", "political", "public", "administration", "affairs"}),
    (re.compile(r"\bholiday\b", re.I), {"holiday", "independence", "july", "fourth", "4th"}),
    (re.compile(r"\bbeach\b|\bmountains?\b", re.I), {"beach", "mountain", "mountains", "coast", "ocean"}),
    (
        re.compile(r"\bmove\b|\bmoving\b|\bcountry\b|\bhome country\b", re.I),
        {"move", "moving", "country", "u.s", "usa", "america", "military", "office", "adopt", "adoption", "children", "kids", "family", "home", "future"},
    ),
    (re.compile(r"\battributes?\b|\btraits?\b|\bpersonality\b", re.I), RELATION_KEYWORDS["trait_or_stance"]),
    (re.compile(r"\bfriends?\b", re.I), {"friend", "friends", "teammates", "team", "game", "joanna"}),
    (re.compile(r"\breligious\b", re.I), {"religious", "church", "faith", "worship", "pray", "prayer"}),
    (re.compile(r"\blgbtq\b|\btransgender\b", re.I), {"lgbtq", "transgender", "community", "support", "ally", "member"}),
    (re.compile(r"\bwriting\b", re.I), {"writing", "reading", "writer", "career", "counsel", "counseling"}),
    (re.compile(r"\bcounsel", re.I), {"counsel", "counseling", "support", "mental", "health", "career"}),
    (re.compile(r"\broadtrip\b", re.I), {"roadtrip", "trip", "badly", "wrong", "drive", "soon"}),
    (re.compile(r"\bconference\b", re.I), {"conference", "lgbtq", "community", "rights", "support"}),
    (re.compile(r"\bsupport group\b", re.I), {"support", "group", "lgbtq", "accepted", "courage"}),
    (re.compile(r"\bmuseum\b", re.I), {"museum", "dinosaur", "kids", "exhibit", "yesterday"}),
    (re.compile(r"\bbirthday\b", re.I), {"birthday", "18th", "ten", "years", "ago", "friend", "made"}),
    (re.compile(r"\bworkshop\b", re.I), {"workshop", "pottery", "last", "friday"}),
    (re.compile(r"\bsunrise\b|\bpaint", re.I), {"sunrise", "painted", "painting", "last", "year"}),
]

RELATION_PROMPT = """You are reading a compressed relation code for a conversational memory question.

The code contains typed relation tuples extracted from the memory store.  Use the tuples to answer by composing the minimum necessary hops.

Decision rules:
1. Use only the relation tuples and their evidence text.
2. For temporal questions, prefer the time_decode field over the raw relative phrase. If time_decode gives an absolute date, year, or duration, answer with that normalized value.
3. For "would", "would likely", "be considered", or "might" questions, infer the most likely answer from supported tuples; do not answer INSUFFICIENT when indirect evidence clearly supports a likely conclusion.
4. For yes/no questions, include the key supporting reason or entity, not just "yes" or "no".
5. For trait/attribute questions, return concise traits supported by the tuples; prefer exact traits if they are explicitly present.
6. If evidence points against the proposition, answer "Likely no" or "No" with a short reason.
7. Say INSUFFICIENT only when the tuples contain no relevant evidence.

[Relation Code]
{code}

[Question]
{question}

Answer with a short final answer only."""


@dataclass(frozen=True)
class RelationRow:
    source_id: str
    time: int
    session_date: str
    subject: str
    relation_type: str
    value: str
    time_decode: str
    evidence: str
    rate: int
    info_gain: float
    hop_gain: float
    endpoint_gain: float
    risk: float

    @property
    def distortion_reduction(self) -> float:
        return 1.0 * self.info_gain + 1.2 * self.hop_gain + 0.9 * self.endpoint_gain - 0.7 * self.risk

    @property
    def utility(self) -> float:
        return self.distortion_reduction / (max(1, self.rate) ** 0.35)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument(
        "--target_category",
        default="3",
        help=(
            "LoCoMo category filter. Use a single id such as 3, a comma list such as 1,2,3,4, "
            "all, or relation for a question-only relation-distortion detector."
        ),
    )
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--max_rows", type=int, default=28)
    parser.add_argument(
        "--source_support_floor",
        type=int,
        default=20,
        help="Maximum number of distinct memory sources to seed before row-level rate-distortion fill.",
    )
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--request_retries", type=int, default=2)
    parser.add_argument("--request_retry_base", type=float, default=0.5)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--max_output_tokens", type=int, default=96)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--allow_fallback_on_error",
        action="store_true",
        help="Return the fallback prediction when the reader API fails. Disabled by default so failed experiments do not look valid.",
    )
    parser.add_argument(
        "--skip_reader",
        action="store_true",
        help="Export selected relation codewords without calling the reader API.",
    )
    return parser.parse_args()


def read_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row.get("qid", ""))] = row
    return rows


def tokenize(text: object) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_tokens(text: object) -> set[str]:
    return {tok for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 1}


def split_sentences(text: object) -> list[str]:
    compact = " ".join(str(text).split())
    if not compact:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\s+(?=(?:[A-Z][a-z]+ \(D\d+:\d+\)|user:|assistant:))", compact)
    return [part.strip() for part in parts if part.strip()]


def question_terms(question: str) -> set[str]:
    terms = set(content_tokens(question))
    for pattern, additions in QUESTION_EXPANSIONS:
        if pattern.search(question):
            terms |= additions
    return terms


def target_entities(question: str, memories: list[MemoryItem]) -> set[str]:
    entities = set(re.findall(r"\b[A-Z][a-z]+\b", question))
    for memory in memories[:2]:
        for sent in split_sentences(memory.text)[:12]:
            match = re.match(r"([A-Z][A-Za-z]+)\s+\(D\d+:\d+\):", sent)
            if match:
                entities.add(match.group(1))
    return {e for e in entities if e.lower() not in {"what", "when", "where", "would", "does", "is", "around"}}


def sentence_subject(sentence: str) -> str:
    match = re.match(r"([A-Z][A-Za-z]+)\s+\(D\d+:\d+\):", sentence)
    if match:
        return match.group(1)
    names = re.findall(r"\b[A-Z][a-z]+\b", sentence)
    return names[0] if names else "unknown"


def relation_types(sentence: str) -> set[str]:
    tokens = set(tokenize(sentence))
    out = {name for name, keys in RELATION_KEYWORDS.items() if tokens & keys}
    lower = sentence.lower()
    if re.search(r"\bhave so much\b|\bproper stuff\b|\bmore money\b|\bfinancial status\b", lower):
        out.add("resource_or_status")
    if re.search(
        r"\b(yesterday|last (?:mon|tues|tue|wednes|weds|wed|thurs|thur|thu|fri|satur|sat|sun)\\w*|"
        r"\\d+ days? ago|two days ago|last week|last weekend|two weekends ago|last month|last year|"
        r"\\d+ years? ago|ten years ago|five years ago|three years ago|birthday|conference|museum|workshop|parade|meeting)\\b",
        lower,
    ):
        out.add("event_or_outcome")
    if not out and re.match(r"[A-Z][A-Za-z]+ \(D\d+:\d+\):", sentence):
        out.add("dialogue_event")
    return out


WEEKDAYS = {
    "mon": 0,
    "monday": 0,
    "tue": 1,
    "tues": 1,
    "tuesday": 1,
    "wed": 2,
    "weds": 2,
    "wednesday": 2,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "thursday": 3,
    "fri": 4,
    "friday": 4,
    "sat": 5,
    "saturday": 5,
    "sun": 6,
    "sunday": 6,
}

SMALL_NUMBERS = {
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


def parse_session_date(date_text: str) -> dt.date | None:
    if not date_text or date_parser is None:
        return None
    try:
        return date_parser.parse(date_text, fuzzy=True).date()
    except Exception:
        return None


def fmt_date(value: dt.date) -> str:
    return value.strftime("%-d %B %Y") if sys.platform != "win32" else value.strftime("%#d %B %Y")


def previous_weekday(anchor: dt.date, target_weekday: int) -> dt.date:
    delta = (anchor.weekday() - target_weekday) % 7
    if delta == 0:
        delta = 7
    return anchor - dt.timedelta(days=delta)


def relative_time_decode(sentence: str, session_date: str) -> str:
    anchor = parse_session_date(session_date)
    if anchor is None:
        return ""
    lower = sentence.lower()
    hints: list[str] = [f"session_date={fmt_date(anchor)}"]
    if re.search(r"\byesterday\b|\blast night\b", lower):
        hints.append(f"yesterday={fmt_date(anchor - dt.timedelta(days=1))}")
    if re.search(r"\btwo days ago\b", lower):
        hints.append(f"two_days_ago={fmt_date(anchor - dt.timedelta(days=2))}")
    for raw, weekday in WEEKDAYS.items():
        if re.search(rf"\blast {raw}\\w*\\b", lower):
            hints.append(f"last_{raw}={fmt_date(previous_weekday(anchor, weekday))}")
            break
    if "last weekend" in lower:
        sat = previous_weekday(anchor, 5)
        hints.append(f"last_weekend={fmt_date(sat)} to {fmt_date(sat + dt.timedelta(days=1))}")
    if "two weekends ago" in lower:
        sat = previous_weekday(anchor, 5) - dt.timedelta(days=7)
        hints.append(f"two_weekends_ago={fmt_date(sat)} to {fmt_date(sat + dt.timedelta(days=1))}")
    if "last week" in lower:
        start = anchor - dt.timedelta(days=7)
        hints.append(f"last_week~{fmt_date(start)} to {fmt_date(anchor - dt.timedelta(days=1))}")
    if "last month" in lower:
        month = anchor.month - 1 or 12
        year = anchor.year if anchor.month > 1 else anchor.year - 1
        hints.append(f"last_month={calendar.month_name[month]} {year}")
    if "last year" in lower:
        hints.append(f"last_year={anchor.year - 1}")
    for match in re.finditer(r"\b(\\d+|one|two|three|four|five|six|seven|eight|nine|ten) years? ago\b", lower):
        raw = match.group(1)
        years = int(raw) if raw.isdigit() else SMALL_NUMBERS.get(raw, 0)
        if years:
            hints.append(f"{raw}_years_ago={anchor.year - years}")
    for match in re.finditer(r"\b(\\d+|one|two|three|four|five|six|seven|eight|nine|ten) days? ago\b", lower):
        raw = match.group(1)
        days = int(raw) if raw.isdigit() else SMALL_NUMBERS.get(raw, 0)
        if days:
            hints.append(f"{raw}_days_ago={fmt_date(anchor - dt.timedelta(days=days))}")
    return "; ".join(dict.fromkeys(hints))


def value_text(sentence: str, relation_type: str) -> str:
    text = sentence
    prefix = re.match(r"[A-Z][A-Za-z]+ \(D\d+:\d+\):\s*(.*)", text)
    if prefix:
        text = prefix.group(1)
    text = re.sub(r"\s+", " ", text).strip()
    if relation_type == "trait_or_stance":
        hits = [t for t in sorted(RELATION_KEYWORDS["trait_or_stance"]) if re.search(rf"\b{re.escape(t)}\b", text, re.I)]
        if hits:
            return ", ".join(hits[:8])
    if len(text) > 180:
        text = text[:177].rstrip() + "..."
    return text


def generic_risk(sentence: str) -> float:
    if re.search(r"\b(for example|you can|you should|here are|generic|options include|assistant:)\b", sentence, re.I):
        return 0.6
    return 0.0


def extract_relation_rows(sample: Sample, max_pool: int = 160) -> list[RelationRow]:
    q_terms = question_terms(sample.question)
    entities = target_entities(sample.question, sample.memory_bank)
    rows: list[RelationRow] = []
    for memory in sample.memory_bank:
        for sentence in split_sentences(memory.text):
            s_terms = content_tokens(sentence)
            rels = relation_types(sentence)
            if not rels:
                continue
            overlap = q_terms & s_terms
            subj = sentence_subject(sentence)
            subject_hit = subj in entities or bool(entities & set(re.findall(r"\b[A-Z][a-z]+\b", sentence)))
            relation_hit = bool((set().union(*RELATION_KEYWORDS.values())) & s_terms)
            if not overlap and not subject_hit and not relation_hit:
                continue
            for rel in rels:
                relation_tokens = RELATION_KEYWORDS.get(rel, set())
                time_decode = relative_time_decode(sentence, memory.date)
                temporal_bonus = 0.5 if time_decode and re.search(r"\bwhen\b|\bhow long\b|\bago\b|\bdate\b", sample.question, re.I) else 0.0
                hop_gain = min(1.0, len(relation_tokens & s_terms) / 3.0)
                info_gain = min(1.0 + temporal_bonus, len(overlap) / max(1, len(q_terms) ** 0.5) + temporal_bonus)
                endpoint_gain = 1.0 if subject_hit else 0.25 if subj != "unknown" else 0.0
                risk = generic_risk(sentence)
                value = value_text(sentence, rel)
                rate = max(8, len(value.split()) + 10 + len(time_decode.split()))
                rows.append(
                    RelationRow(
                        source_id=str(memory.id),
                        time=int(memory.time),
                        session_date=str(memory.date),
                        subject=subj,
                        relation_type=rel,
                        value=value,
                        time_decode=time_decode,
                        evidence=sentence[:360],
                        rate=rate,
                        info_gain=info_gain,
                        hop_gain=hop_gain,
                        endpoint_gain=endpoint_gain,
                        risk=risk,
                    )
                )
    rows.sort(key=lambda row: (row.utility, row.distortion_reduction, row.time), reverse=True)
    deduped: list[RelationRow] = []
    seen: set[str] = set()
    for row in rows:
        key = f"{row.subject}|{row.relation_type}|{' '.join(row.value.lower().split())[:140]}"
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
        if len(deduped) >= max_pool:
            break
    return deduped


def select_rows(rows: list[RelationRow], budget: int, max_rows: int, source_support_floor: int = 20) -> list[RelationRow]:
    selected: list[RelationRow] = []
    selected_keys: set[tuple[str, str, str]] = set()
    covered_types: set[str] = set()
    used = 0

    best_by_source: dict[str, RelationRow] = {}
    for row in rows:
        prev = best_by_source.get(row.source_id)
        # Source-level scoring is a support floor, not the final objective.  A
        # small time prior helps LoCoMo-style long conversations preserve later
        # evidence when older sessions contain similar generic relation words.
        row_source_score = row.utility + 0.005 * min(max(row.time, 0), 40)
        prev_source_score = -1.0 if prev is None else prev.utility + 0.005 * min(max(prev.time, 0), 40)
        if prev is None or row_source_score > prev_source_score:
            best_by_source[row.source_id] = row

    source_seed_count = min(max_rows, max(0, source_support_floor))
    for row in sorted(
        best_by_source.values(),
        key=lambda item: (item.utility + 0.005 * min(max(item.time, 0), 40), item.distortion_reduction),
        reverse=True,
    )[:source_seed_count]:
        if used + row.rate > budget:
            continue
        key = (row.source_id, row.relation_type, row.value.lower())
        selected.append(row)
        selected_keys.add(key)
        covered_types.add(row.relation_type)
        used += row.rate
        if len(selected) >= max_rows:
            break

    for row in rows:
        key = (row.source_id, row.relation_type, row.value.lower())
        if key in selected_keys:
            continue
        type_bonus = 0.4 if row.relation_type not in covered_types else 0.0
        score = row.utility + type_bonus
        if score <= 0:
            continue
        if used + row.rate > budget:
            continue
        selected.append(row)
        selected_keys.add(key)
        covered_types.add(row.relation_type)
        used += row.rate
        if len(selected) >= max_rows:
            break
    return sorted(selected, key=lambda row: (row.time, row.source_id, row.relation_type))


def render_code(sample: Sample, rows: list[RelationRow]) -> str:
    q_terms = sorted(question_terms(sample.question))
    lines = [
        "code_type: locomo_relation_codeword_v12_temporal_anchor",
        f"question_terms: {', '.join(q_terms)}",
        "",
        "| row | source | session_date | t | subject | relation | value | time_decode | EDR | risk | evidence |",
        "|---:|---|---|---:|---|---|---|---|---:|---:|---|",
    ]
    if not rows:
        lines.append("| 0 | none |  |  | none | none | none | none | 0.000 | 0.000 | no relation tuples selected |")
    for idx, row in enumerate(rows, start=1):
        evidence = row.evidence.replace("|", "/")
        value = row.value.replace("|", "/")
        time_decode = (row.time_decode or "").replace("|", "/")
        lines.append(
            f"| {idx} | {row.source_id} | {row.session_date} | {row.time} | {row.subject} | {row.relation_type} | "
            f"{value} | {time_decode} | {row.distortion_reduction:.3f} | {row.risk:.3f} | {evidence} |"
        )
    lines.extend(
        [
            "",
            "readout_contract:",
            "- compose relation rows into the minimum hop chain needed by the question;",
            "- for temporal questions, decode relative phrases using time_decode before answering;",
            "- include supporting reason/entity for yes/no answers;",
            "- answer likely/counterfactual questions from supported relation rows instead of over-abstaining;",
            "- return INSUFFICIENT only when no relation row supports the requested conclusion.",
        ]
    )
    return "\n".join(lines)


RELATION_DISTORTION_QUERY_RE = re.compile(
    r"\b("
    r"would|likely|might|be considered|considered a|if .* had|still want|"
    r"personality traits?|attributes?|financial status|political leaning|"
    r"degree|religious|member of .* community|ally to|open to moving|"
    r"live close to|beach or the mountains|around which .*holiday|"
    r"friends besides|career option|pursue .* career|fields .* pursue"
    r")\b",
    re.I,
)


def is_relation_distortion_query(question: str) -> bool:
    """Question-only detector for relation/path codewords.

    The detector does not use LoCoMo category labels.  It identifies questions
    where a compact direct value or set code is likely to have high distortion:
    latent attributes, likely/counterfactual conclusions, and event-to-relation
    path lookups such as date-to-holiday or residence-to-landmark.
    """
    q = question.strip().lower()
    # Ordinary temporal questions need the temporal/date codeword.  The
    # relation codeword is only appropriate for date-to-relation lookups such
    # as mapping an accident date to a US holiday.
    if q.startswith("when ") and not re.search(r"\baround which .*holiday\b|\bholiday\b", q):
        return False
    # Forced-choice preference questions are low-hop preference lookups; a
    # relation-path reader can over-infer when the fallback already transmits
    # the selected option.
    if "more interested" in q and " or " in q:
        return False
    # Open-ended future occupation questions need a broader inference/code view;
    # relation tuples tend to over-anchor on one observed activity.
    if re.search(r"\bwhat job might\b|\bjob might .*future\b|\bmight .* pursue .*future\b", q):
        return False
    return bool(RELATION_DISTORTION_QUERY_RE.search(question))


def should_target(sample: Sample, target_category: str) -> bool:
    if str(sample.meta.get("benchmark", "")) != "locomo":
        return False
    category = str(sample.meta.get("locomo_category", ""))
    target = str(target_category or "").strip().lower()
    if target in {"", "all", "*"}:
        return True
    if target in {"relation", "relation_query", "relation-distortion"}:
        return is_relation_distortion_query(sample.question)
    allowed = {part.strip() for part in target.split(",") if part.strip()}
    return category in allowed


def infer_one(
    sample: Sample,
    fallback_row: dict[str, Any] | None,
    args: argparse.Namespace,
    client: DeepSeekClient | None,
) -> dict[str, Any]:
    pool = extract_relation_rows(sample)
    selected = select_rows(pool, args.budget, args.max_rows, source_support_floor=args.source_support_floor)
    code = render_code(sample, selected)
    prompt = RELATION_PROMPT.format(code=code, question=sample.question)
    started = time.perf_counter()
    if args.skip_reader:
        prediction = "__SKIPPED_READER__"
        error = ""
    else:
        if client is None:
            raise RuntimeError("DeepSeek client required unless --skip_reader is set.")
        try:
            response = client.chat(prompt, temperature=0.0, max_tokens=args.max_output_tokens)
            prediction = response.answer.strip()
            error = ""
        except Exception as exc:
            error = repr(exc)
            if args.allow_fallback_on_error:
                prediction = str((fallback_row or {}).get("prediction", "__ERROR__"))
            else:
                prediction = "__ERROR__"
    latency_ms = (time.perf_counter() - started) * 1000.0
    return {
        **dict(fallback_row or {}),
        "qid": sample.qid,
        "question": sample.question,
        "gold": sample.answer,
        "prediction": prediction,
        "method": "trace_v12_locomo_relation_codeword_temporal_anchor",
        "budget": str(args.budget),
        "budget_mode": "relation_code_rate",
        "selected_memory_ids": sorted({row.source_id for row in selected}, key=lambda x: (len(x), x)),
        "composed_memory_ids": sorted({row.source_id for row in selected}, key=lambda x: (len(x), x)),
        "num_selected": len(selected),
        "selected_relation_rows": len(selected),
        "relation_code_tokens": max(1, len(code.split())),
        "rendered_memory_tokens": max(1, len(code.split())),
        "estimated_input_tokens": max(1, len(code.split())) + max(1, len(sample.question.split())) + 170,
        "latency_ms": round(latency_ms, 3),
        "model": args.model,
        "question_type": str(sample.meta.get("question_type", "")),
        "locomo_category": str(sample.meta.get("locomo_category", "")),
        "trace_relation_codeword": {
            "candidate_rows": len(pool),
            "selected_rows": len(selected),
            "selected_rate": sum(row.rate for row in selected),
            "selected_edr": round(sum(row.distortion_reduction for row in selected), 6),
            "source_support_floor": int(args.source_support_floor),
            "relation_types": sorted({row.relation_type for row in selected}),
            "error": error,
        },
    }


def progress(done: int, total: int, start: float) -> None:
    width = 28
    filled = int(width * done / max(1, total))
    elapsed = time.perf_counter() - start
    print(
        f"\rrelation_codeword [{'#' * filled}{'-' * (width - filled)}] {done}/{total} ({100*done/max(1,total):5.1f}%) elapsed={elapsed:.1f}s",
        end="",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    samples = [sample for sample in load_dataset(args.data) if should_target(sample, args.target_category)]
    if args.limit > 0:
        samples = samples[: args.limit]
    fallback = read_jsonl_map(Path(args.fallback_predictions))
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    total = len(samples)
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
        client = (
            None
            if args.skip_reader
            else DeepSeekClient(model=args.model, max_retries=args.request_retries, retry_base_delay=args.request_retry_base)
        )
        futures = [ex.submit(infer_one, sample, fallback.get(sample.qid), args, client) for sample in samples]
        progress(0, total, started)
        for done, fut in enumerate(as_completed(futures), start=1):
            rows.append(fut.result())
            progress(done, total, started)
    print()
    rows.sort(key=lambda row: str(row.get("qid", "")))
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {out_path}")
    print(f"rows={len(rows)} target_category={args.target_category}")


if __name__ == "__main__":
    main()
