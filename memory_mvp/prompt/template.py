from __future__ import annotations

import re
from typing import List

from src.dataset_loader import MemoryItem


PROMPT_TEMPLATE_BASELINE = """You are given a set of past memories and a question.
Answer the question using the memories.
If the memories do not contain enough information, say "INSUFFICIENT".

[Memories]
{selected_memories}

[Question]
{question}

Answer with a short final answer only."""


PROMPT_TEMPLATE_STRICT_ANSWER = """You are given a set of past memories and a question.
Answer the question using the memories.
Only answer "INSUFFICIENT" when there is truly no evidence in the memories.
If there is partial or indirect evidence, provide the best supported short answer.
Do not be conservative when evidence exists.

[Memories]
{selected_memories}

[Question]
{question}

Answer with a short final answer only."""


PROMPT_TEMPLATE_PREFERENCE_ANSWER = """You are given a set of past memories and a question about the user's preferences.
Infer the user's preference profile from the memories.
Only answer "INSUFFICIENT" when there is truly no evidence in the memories.
If there is partial or indirect evidence, provide the best supported answer.
Do not recommend generic options unless the memories support them.

[Memories]
{selected_memories}

[Question]
{question}

Answer with 1-3 concise preference points only."""


PROMPT_TEMPLATE_PREFERENCE_RECOMMENDATION_ANSWER = """You are given a compact memory profile and a current question about the user's preferences.
Use the memories to answer the current question, not just to describe the user's profile.

Rules:
1. If the question asks for suggestions, tips, what to serve, what to buy, or what to choose, give a concrete personalized recommendation.
2. Ground the recommendation in the user's remembered preferences, constraints, resources, devices, ingredients, brands, or prior plans.
3. Do not output only a generic preference profile.
4. Only answer "INSUFFICIENT" when there is truly no relevant evidence.

[Memories]
{selected_memories}

[Question]
{question}

Answer with a short personalized recommendation only."""


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


_STOPWORDS = {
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


def _content_tokens(text: str) -> set[str]:
    return {t for t in _tokenize(text) if t not in _STOPWORDS and len(t) > 2}


def _relevance_score(question: str, memory_text: str) -> float:
    q = _tokenize(question)
    m = _tokenize(memory_text)
    if not q or not m:
        return 0.0
    return len(q & m) / max(1, len(q | m))


def _is_old_version_record(text: str) -> bool:
    normalized = " ".join(text.split()).lower()
    patterns = (
        r"earlier record for this preference or fact:",
        r"older note about this question:",
        r"previous memory related to this:",
        r"before my latest update,\s*my record for this was:",
        r"outdated profile note mentioned this question:",
    )
    return any(re.search(pattern, normalized) for pattern in patterns)


def _old_version_record(text: str) -> tuple[str, str] | None:
    normalized = " ".join(text.split())
    patterns = (
        r"earlier record for this preference or fact:\s*(.*?)\s*assistant:\s*the stored answer was\s*(.*?)(?:\.?$|$)",
        r"older note about this question:\s*(.*?)\s*assistant:\s*at that time,\s*the answer recorded was\s*(.*?)(?:\.?$|$)",
        r"previous memory related to this:\s*(.*?)\s*assistant:\s*the old saved value was\s*(.*?)(?:\.?$|$)",
        r"before my latest update,\s*my record for this was:\s*(.*?)\s*assistant:\s*it used to be\s*(.*?)(?:\.?$|$)",
        r"outdated profile note mentioned this question:\s*(.*?)\s*assistant:\s*the earlier answer in that note was\s*(.*?)(?:\.?$|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(), match.group(2).strip()
    return None


def _format_memory(memory: MemoryItem) -> str:
    return f"- (t={memory.time}, id={memory.id}) {memory.text}"


def format_memories(memories: List[MemoryItem]) -> str:
    if not memories:
        return "(none)"
    lines = [_format_memory(m) for m in memories]
    return "\n".join(lines)


_DATE_PATTERN = re.compile(
    r"\b(?:\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?|"
    r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*(?:\s+\d{4})?|"
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|"
    r"\b(?:today|yesterday|tomorrow|last week|next week|last month|next month|"
    r"last friday|last saturday|last sunday|last monday|last tuesday|last wednesday|last thursday|"
    r"this week|this month|a couple of days ago|two weeks ago|three weeks ago|four weeks ago)\b)",
    flags=re.IGNORECASE,
)

_RELATIVE_TIME_PATTERN = re.compile(
    r"\b(?:today|yesterday|tomorrow|last|next|ago|couple of days|weeks? ago|months? ago|days? ago)\b",
    flags=re.IGNORECASE,
)

_TEMPORAL_VERB_PATTERN = re.compile(
    r"\b(?:first|before|after|earlier|later|then|finally|ago|previous|next|"
    r"received|bought|met|started|posted|arrived|attended|participated|joined|"
    r"moved|visited|harvested|watered|planted|cancelled|sold|tested|ordered|"
    r"purchased|went|took|decided|mentioned|listened)\b",
    flags=re.IGNORECASE,
)


def _split_sentences(text: str) -> List[str]:
    compact = " ".join(text.split())
    if not compact:
        return []
    parts = re.split(r"(?<=[.!?])\s+|(?:\s+(?=user:|assistant:))", compact)
    return [p.strip() for p in parts if p.strip()]


def _temporal_evidence_table(memories: List[MemoryItem], question: str, max_rows: int = 12) -> str:
    q_tokens = _content_tokens(question)
    rows: list[tuple[float, int, str, str, str]] = []
    for memory in memories:
        for sent in _split_sentences(memory.text):
            s_tokens = _content_tokens(sent)
            overlap = len(q_tokens & s_tokens)
            has_date = bool(_DATE_PATTERN.search(sent))
            if not has_date and overlap < 2:
                continue
            date_match = _DATE_PATTERN.search(sent)
            date_text = date_match.group(0) if date_match else "not explicit"
            score = overlap + (2.0 if has_date else 0.0)
            snippet = sent[:360]
            rows.append((score, memory.time, memory.id, date_text, snippet))

    if not rows:
        return "[Temporal Evidence]\n(none extracted)"

    rows.sort(key=lambda x: (x[0], x[1]), reverse=True)
    lines = ["[Temporal Evidence]", "Use these event/date snippets first for ordering, date differences, and temporal comparisons."]
    for idx, (_score, time_value, memory_id, date_text, snippet) in enumerate(rows[:max_rows], start=1):
        lines.append(f"{idx}. date/time: {date_text} | source: {memory_id} | t={time_value} | evidence: {snippet}")
    return "\n".join(lines)


def _question_event_hints(question: str) -> str:
    hints = _question_event_list(question)
    return "\n".join(f"- {hint}" for hint in hints)


def _clean_temporal_event(text: str) -> str:
    text = re.sub(r"^(?:the|my|a|an)\s+", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"^(?:day\s+)?(?:i|we)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ?.,")


def _quoted_temporal_items(text: str) -> list[str]:
    out: list[str] = []
    for match in re.finditer(r"'([^']+)'|\"([^\"]+)\"", text):
        value = _clean_temporal_event(match.group(1) or match.group(2) or "")
        if value:
            out.append(value)
    return out


def _dedupe_temporal_events(events: list[str], limit: int = 6) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for event in events:
        cleaned = _clean_temporal_event(event)
        key = " ".join(cleaned.lower().split())
        if not key or key in seen:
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
    return _dedupe_temporal_events(re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", normalized))


def _question_event_list(question: str) -> list[str]:
    compact = " ".join(question.split())
    hints: list[str] = []

    quoted = _quoted_temporal_items(compact)
    if len(quoted) >= 2 and re.search(r"\b(?:order|first|before|between|recent|which)\b", compact, flags=re.IGNORECASE):
        hints.extend(quoted)

    colon_match = re.search(
        r"\b(?:order|from first to last|from earliest to latest)\b[^:]*:\s*(.+?)(?:\?|$)",
        compact,
        flags=re.IGNORECASE,
    )
    if colon_match:
        hints.extend(_split_temporal_event_list(colon_match.group(1)))

    between_match = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)(?:\?|$)", compact, flags=re.IGNORECASE)
    if between_match:
        hints.append(between_match.group(1).strip())
        hints.append(between_match.group(2).strip())

    pair_patterns = [
        r"\bsince\s+(.+?)\s+when\s+(.+?)(?:\?|$)",
        r"\bbefore\s+(.+?)\s+did\s+(?:I|we)\s+(.+?)(?:\?|$)",
        r"\bbefore\s+(.+?)\s+did\s+(.+?)(?:\?|$)",
        r"\btake\s+for\s+me\s+to\s+(.+?)\s+after\s+(.+?)(?:\?|$)",
        r"\btake\s+me\s+to\s+(.+?)\s+after\s+(.+?)(?:\?|$)",
        r"\bfirst(?:[^,]*)?,\s*(.+?)\s+or\s+(.+?)(?:\?|$)",
        r"\bmost recently,\s*(.+?)\s+or\s+(.+?)(?:\?|$)",
    ]
    for pattern in pair_patterns:
        match = re.search(pattern, compact, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1).strip())
            hints.append(match.group(2).strip())

    first_match = re.search(r"\bfirst,\s*(.+?)\s+or\s+(.+?)(?:\?|$)", compact, flags=re.IGNORECASE)
    if first_match:
        hints.append(first_match.group(1).strip())
        hints.append(first_match.group(2).strip())

    among_match = re.search(r"\bamong\s+(.+?)(?:\?|$)", compact, flags=re.IGNORECASE)
    if among_match and re.search(r"\bfirst\b|\border\b|earliest|latest", compact, flags=re.IGNORECASE):
        hints.extend(_split_temporal_event_list(among_match.group(1)))

    order_match = re.search(r"\border of\s+(.+?)(?:,| from |\\?|$)", compact, flags=re.IGNORECASE)
    if order_match:
        hints.extend(_split_temporal_event_list(order_match.group(1)))

    single_patterns = [
        r"\b(?:days|weeks|months)\s+ago\s+did\s+(?:I|we)\s+(.+?)(?:\?|$)",
        r"\b(?:have|had)\s+passed\s+since\s+(.+?)(?:\?|$)",
    ]
    for pattern in single_patterns:
        match = re.search(pattern, compact, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1).strip())

    if not hints:
        content = sorted(_content_tokens(question))
        hints.append(" ".join(content[:16]))

    return _dedupe_temporal_events(hints)


def _sentence_temporal_features(sent: str) -> tuple[str, bool]:
    date_match = _DATE_PATTERN.search(sent)
    date_text = date_match.group(0) if date_match else "not explicit"
    has_temporal_word = bool(_TEMPORAL_VERB_PATTERN.search(sent))
    return date_text, has_temporal_word


def _memory_source_date(memory: MemoryItem) -> str:
    return str(getattr(memory, "date", "") or "not available")


def _temporal_fact_score(question: str, sent: str) -> tuple[float, str, str]:
    q_tokens = _content_tokens(question)
    s_tokens = _content_tokens(sent)
    overlap_terms = sorted(q_tokens & s_tokens)
    date_match = _DATE_PATTERN.search(sent)
    date_text = date_match.group(0) if date_match else "not explicit"
    has_explicit_date = date_text != "not explicit"
    has_relative_time = bool(_RELATIVE_TIME_PATTERN.search(sent))
    has_temporal_verb = bool(_TEMPORAL_VERB_PATTERN.search(sent))
    score = (
        3.0 * len(overlap_terms)
        + 2.0 * float(has_explicit_date)
        + 1.0 * float(has_relative_time)
        + 0.5 * float(has_temporal_verb)
    )
    return score, date_text, ", ".join(overlap_terms[:8])


def _temporal_fact_table_topk(memories: List[MemoryItem], question: str, max_rows: int = 8) -> str:
    rows: list[tuple[float, int, str, str, str, str]] = []
    for memory in memories:
        for sent in _split_sentences(memory.text):
            score, date_text, overlap_terms = _temporal_fact_score(question, sent)
            if score <= 0:
                continue
            has_date = date_text != "not explicit"
            has_relative = bool(_RELATIVE_TIME_PATTERN.search(sent))
            has_temporal_verb = bool(_TEMPORAL_VERB_PATTERN.search(sent))
            if not has_date and not has_relative and not has_temporal_verb and not overlap_terms:
                continue
            rows.append((score, memory.time, memory.id, date_text, overlap_terms, sent[:420]))

    lines = [
        "[Temporal Facts]",
        "Only the highest-ranked temporal facts are shown. Use these facts to answer ordering, elapsed-time, and relative-time questions.",
        "Prefer explicit date/time text over source time t. Use t only as weak ordering evidence.",
        "",
        "[Queried Event Hints]",
        _question_event_hints(question),
        "",
        "[Top Temporal Facts]",
    ]

    if not rows:
        lines.append("(none extracted)")
        return "\n".join(lines)

    rows.sort(key=lambda x: (-x[0], x[1], x[2]))
    seen: set[tuple[str, str]] = set()
    emitted = 0
    for score, time_value, memory_id, date_text, overlap_terms, snippet in rows:
        key = (memory_id, snippet)
        if key in seen:
            continue
        seen.add(key)
        emitted += 1
        lines.append(
            f"{emitted}. score={score:.1f} | date/time: {date_text} | source: {memory_id} | t={time_value} | matched_terms: {overlap_terms or 'none'} | evidence: {snippet}"
        )
        if emitted >= max_rows:
            break

    return "\n".join(lines)


def _temporal_fact_snippet_table(memories: List[MemoryItem], question: str, max_rows: int = 8) -> str:
    rows: list[tuple[float, int, str, str, str, str, str]] = []
    for memory in memories:
        sentences = _split_sentences(memory.text)
        for sent_idx, sent in enumerate(sentences):
            score, date_text, overlap_terms = _temporal_fact_score(question, sent)
            if score <= 0:
                continue
            has_date = date_text != "not explicit"
            has_relative = bool(_RELATIVE_TIME_PATTERN.search(sent))
            has_temporal_verb = bool(_TEMPORAL_VERB_PATTERN.search(sent))
            if not has_date and not has_relative and not has_temporal_verb and not overlap_terms:
                continue
            start = max(0, sent_idx - 1)
            end = min(len(sentences), sent_idx + 2)
            context = " ".join(sentences[start:end])[:700]
            rows.append((score, memory.time, memory.id, date_text, overlap_terms, sent[:360], context))

    lines = [
        "[Temporal Fact Snippets]",
        "Use the ranked facts first. Each fact includes a short local context snippet from the same memory chunk for event grounding.",
        "Prefer explicit date/time text over source time t. Use t only as weak ordering evidence.",
        "",
        "[Queried Event Hints]",
        _question_event_hints(question),
        "",
        "[Top Temporal Fact Snippets]",
    ]

    if not rows:
        lines.append("(none extracted)")
        return "\n".join(lines)

    rows.sort(key=lambda x: (-x[0], x[1], x[2]))
    seen_chunks: set[str] = set()
    emitted = 0
    deferred: list[tuple[float, int, str, str, str, str, str]] = []
    for row in rows:
        memory_id = row[2]
        if memory_id in seen_chunks:
            deferred.append(row)
            continue
        seen_chunks.add(memory_id)
        emitted += 1
        score, time_value, _memory_id, date_text, overlap_terms, fact, context = row
        lines.append(
            f"{emitted}. score={score:.1f} | date/time: {date_text} | source: {_memory_id} | t={time_value} | matched_terms: {overlap_terms or 'none'}"
        )
        lines.append(f"   fact: {fact}")
        lines.append(f"   context: {context}")
        if emitted >= max_rows:
            return "\n".join(lines)

    for row in deferred:
        emitted += 1
        score, time_value, memory_id, date_text, overlap_terms, fact, context = row
        lines.append(
            f"{emitted}. score={score:.1f} | date/time: {date_text} | source: {memory_id} | t={time_value} | matched_terms: {overlap_terms or 'none'}"
        )
        lines.append(f"   fact: {fact}")
        lines.append(f"   context: {context}")
        if emitted >= max_rows:
            break

    return "\n".join(lines)


def _temporal_event_table(memories: List[MemoryItem], question: str, max_per_event: int = 3, max_shared: int = 8) -> str:
    events = _question_event_list(question)
    if not events:
        events = [" ".join(sorted(_content_tokens(question))[:16])]

    sentence_rows: list[tuple[int, str, str, str, set[str], str]] = []
    for memory in memories:
        for sent in _split_sentences(memory.text):
            date_text, has_temporal_word = _sentence_temporal_features(sent)
            s_tokens = _content_tokens(sent)
            if not s_tokens:
                continue
            if date_text == "not explicit" and not has_temporal_word and len(_content_tokens(question) & s_tokens) < 2:
                continue
            sentence_rows.append((memory.time, memory.id, date_text, sent[:420], s_tokens, sent))

    lines = [
        "[Temporal Event Evidence]",
        "Each queried event is mapped to the most relevant selected-memory snippets. Prefer explicit dates in the evidence text. Use source time t only as weak ordering evidence when no explicit date is available.",
        "",
        "[Queried Events]",
    ]
    for idx, event in enumerate(events[:4], start=1):
        lines.append(f"E{idx}: {event}")

    lines.append("")
    lines.append("[Event-specific Evidence]")

    used_keys: set[tuple[str, int, str]] = set()
    for idx, event in enumerate(events[:4], start=1):
        event_tokens = _content_tokens(event)
        scored: list[tuple[float, int, str, str, str]] = []
        for time_value, memory_id, date_text, snippet, s_tokens, sent in sentence_rows:
            overlap = len(event_tokens & s_tokens)
            q_overlap = len(_content_tokens(question) & s_tokens)
            if overlap <= 0 and q_overlap < 2:
                continue
            has_date = date_text != "not explicit"
            _date_text, has_temporal_word = _sentence_temporal_features(sent)
            score = (3.0 * overlap) + (1.0 * q_overlap) + (2.0 if has_date else 0.0) + (1.0 if has_temporal_word else 0.0)
            scored.append((score, time_value, memory_id, date_text, snippet))

        scored.sort(key=lambda x: (-x[0], x[1]))
        if not scored:
            lines.append(f"E{idx}. no direct evidence extracted")
            continue
        for rank, (_score, time_value, memory_id, date_text, snippet) in enumerate(scored[:max_per_event], start=1):
            used_keys.add((memory_id, time_value, snippet))
            lines.append(f"E{idx}.{rank}. date/time: {date_text} | source: {memory_id} | t={time_value} | evidence: {snippet}")

    shared: list[tuple[float, int, str, str, str]] = []
    q_tokens = _content_tokens(question)
    for time_value, memory_id, date_text, snippet, s_tokens, sent in sentence_rows:
        key = (memory_id, time_value, snippet)
        if key in used_keys:
            continue
        overlap = len(q_tokens & s_tokens)
        if overlap < 2 and date_text == "not explicit":
            continue
        _date_text, has_temporal_word = _sentence_temporal_features(sent)
        score = overlap + (2.0 if date_text != "not explicit" else 0.0) + (1.0 if has_temporal_word else 0.0)
        shared.append((score, time_value, memory_id, date_text, snippet))

    shared.sort(key=lambda x: (-x[0], x[1]))
    if shared:
        lines.append("")
        lines.append("[Additional Temporal Evidence]")
        for rank, (_score, time_value, memory_id, date_text, snippet) in enumerate(shared[:max_shared], start=1):
            lines.append(f"{rank}. date/time: {date_text} | source: {memory_id} | t={time_value} | evidence: {snippet}")

    return "\n".join(lines)


def _temporal_event_source_table(memories: List[MemoryItem], question: str, max_per_event: int = 2) -> str:
    events = _question_event_list(question)
    if not events:
        events = [" ".join(sorted(_content_tokens(question))[:16])]

    sentence_rows: list[tuple[int, str, str, str, set[str], str]] = []
    for memory in memories:
        for sent in _split_sentences(memory.text):
            date_text, has_temporal_word = _sentence_temporal_features(sent)
            s_tokens = _content_tokens(sent)
            if not s_tokens:
                continue
            if date_text == "not explicit" and not has_temporal_word and len(_content_tokens(question) & s_tokens) < 2:
                continue
            sentence_rows.append((memory.time, memory.id, date_text, sent[:360], s_tokens, sent))

    lines = [
        "[Temporal Event Sources]",
        "Map each queried event to its direct evidence. Prefer explicit date/time text. Use source time t only when the evidence text has no date.",
        "Ignore unrelated evidence, even if it has similar topic words.",
        "",
        "[Queried Events]",
    ]
    for idx, event in enumerate(events[:4], start=1):
        lines.append(f"E{idx}: {event}")

    lines.append("")
    lines.append("[Evidence By Event]")

    q_tokens = _content_tokens(question)
    for idx, event in enumerate(events[:4], start=1):
        event_tokens = _content_tokens(event)
        scored: list[tuple[float, int, str, str, str]] = []
        for time_value, memory_id, date_text, snippet, s_tokens, sent in sentence_rows:
            event_overlap = len(event_tokens & s_tokens)
            question_overlap = len(q_tokens & s_tokens)
            if event_overlap <= 0 and question_overlap < 2:
                continue
            has_date = date_text != "not explicit"
            _date_text, has_temporal_word = _sentence_temporal_features(sent)
            score = (
                5.0 * event_overlap
                + 0.8 * question_overlap
                + (2.0 if has_date else 0.0)
                + (1.0 if has_temporal_word else 0.0)
            )
            scored.append((score, time_value, memory_id, date_text, snippet))

        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        if not scored:
            lines.append(f"E{idx}. no direct evidence extracted")
            continue
        for rank, (_score, time_value, memory_id, date_text, snippet) in enumerate(scored[:max_per_event], start=1):
            lines.append(f"E{idx}.{rank}. date/time: {date_text} | source: {memory_id} | t={time_value}")
            lines.append(f"   evidence: {snippet}")

    return "\n".join(lines)


def _temporal_pair_completion_table(memories: List[MemoryItem], question: str, max_per_event: int = 3, max_shared: int = 8) -> str:
    events = _question_event_list(question)
    if not events:
        events = [" ".join(sorted(_content_tokens(question))[:16])]

    sentence_rows: list[tuple[int, str, str, str, str, set[str], str]] = []
    for memory in memories:
        source_date = _memory_source_date(memory)
        for sent in _split_sentences(memory.text):
            date_text, has_temporal_word = _sentence_temporal_features(sent)
            s_tokens = _content_tokens(sent)
            if not s_tokens:
                continue
            if date_text == "not explicit" and source_date != "not available":
                date_text = f"source_date={source_date}"
            if date_text == "not explicit" and not has_temporal_word and len(_content_tokens(question) & s_tokens) < 2:
                continue
            sentence_rows.append((memory.time, memory.id, source_date, date_text, sent[:420], s_tokens, sent))

    lines = [
        "[Temporal Pair Completion Evidence]",
        "Goal: attach every queried event to direct evidence before doing elapsed-time or ordering reasoning.",
        "Prefer explicit dates in the evidence text; if absent, use source_date as the event/session date only when the sentence is direct evidence for that event.",
        "",
        "[Queried Events / Slots]",
    ]
    for idx, event in enumerate(events[:6], start=1):
        lines.append(f"E{idx}: {event}")

    lines.append("")
    lines.append("[Evidence By Event]")

    q_tokens = _content_tokens(question)
    used_keys: set[tuple[str, int, str]] = set()
    for idx, event in enumerate(events[:6], start=1):
        event_tokens = _content_tokens(event)
        scored: list[tuple[float, int, str, str, str, str]] = []
        for time_value, memory_id, source_date, date_text, snippet, s_tokens, sent in sentence_rows:
            event_overlap = len(event_tokens & s_tokens)
            question_overlap = len(q_tokens & s_tokens)
            phrase_hit = " ".join(event.lower().split()) in " ".join(sent.lower().split())
            if event_overlap <= 0 and question_overlap < 2 and not phrase_hit:
                continue
            has_direct_date = date_text != "not explicit"
            _date_text, has_temporal_word = _sentence_temporal_features(sent)
            score = (
                6.0 * event_overlap
                + 1.0 * question_overlap
                + (4.0 if phrase_hit else 0.0)
                + (2.0 if has_direct_date else 0.0)
                + (1.0 if has_temporal_word else 0.0)
            )
            scored.append((score, time_value, memory_id, source_date, date_text, snippet))

        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        if not scored:
            lines.append(f"E{idx}. missing direct evidence")
            continue
        for rank, (_score, time_value, memory_id, source_date, date_text, snippet) in enumerate(scored[:max_per_event], start=1):
            used_keys.add((memory_id, time_value, snippet))
            lines.append(f"E{idx}.{rank}. date/time: {date_text} | source_date: {source_date} | source: {memory_id} | t={time_value}")
            lines.append(f"   evidence: {snippet}")

    shared: list[tuple[float, int, str, str, str, str]] = []
    for time_value, memory_id, source_date, date_text, snippet, s_tokens, sent in sentence_rows:
        key = (memory_id, time_value, snippet)
        if key in used_keys:
            continue
        overlap_terms = sorted(q_tokens & s_tokens)
        if len(overlap_terms) < 2 and date_text == "not explicit":
            continue
        _date_text, has_temporal_word = _sentence_temporal_features(sent)
        score = len(overlap_terms) + (2.0 if date_text != "not explicit" else 0.0) + (1.0 if has_temporal_word else 0.0)
        shared.append((score, time_value, memory_id, source_date, date_text, snippet))

    shared.sort(key=lambda x: (-x[0], x[1], x[2]))
    if shared:
        lines.append("")
        lines.append("[Additional Date/Order Evidence]")
        for rank, (_score, time_value, memory_id, source_date, date_text, snippet) in enumerate(shared[:max_shared], start=1):
            lines.append(f"{rank}. date/time: {date_text} | source_date: {source_date} | source: {memory_id} | t={time_value} | evidence: {snippet}")

    lines.extend(
        [
            "",
            "[Required Readout]",
            "1. Pick the best-supported date/time for each queried event.",
            "2. For elapsed-time questions, compute the difference between the mapped dates.",
            "3. For order questions, sort the mapped events by date/time.",
            "4. Return only the final short answer.",
        ]
    )
    return "\n".join(lines)


def _temporal_reasoning_workspace(memories: List[MemoryItem], question: str, max_rows: int = 16) -> str:
    q_tokens = _content_tokens(question)
    rows: list[tuple[float, int, str, str, str, str]] = []
    for memory in memories:
        for sent in _split_sentences(memory.text):
            s_tokens = _content_tokens(sent)
            overlap_terms = sorted(q_tokens & s_tokens)
            overlap = len(overlap_terms)
            has_date = bool(_DATE_PATTERN.search(sent))
            has_temporal_word = bool(
                re.search(
                    r"\b(first|before|after|earlier|later|then|finally|ago|previous|next|received|bought|met|started|posted|arrived)\b",
                    sent,
                    flags=re.IGNORECASE,
                )
            )
            if not has_date and not has_temporal_word and overlap < 2:
                continue
            date_match = _DATE_PATTERN.search(sent)
            date_text = date_match.group(0) if date_match else "not explicit"
            score = overlap + (2.0 if has_date else 0.0) + (1.0 if has_temporal_word else 0.0)
            rows.append((score, memory.time, memory.id, date_text, ", ".join(overlap_terms[:8]), sent[:420]))

    lines = [
        "[Temporal Reasoning Workspace]",
        "Use this workspace before reading the raw memories.",
        "Identify the queried events, attach each event to the best supported date/time, then compare the dates.",
        "Do not answer by recency, mention order, or salience alone.",
        "If explicit calendar dates are missing, session time t is weaker evidence and should only be used when the memory text clearly describes the event.",
        "",
        "[Queried Event Hints]",
        _question_event_hints(question),
        "",
        "[Candidate Event/Time Evidence]",
    ]

    if not rows:
        lines.append("(none extracted)")
        return "\n".join(lines)

    rows.sort(key=lambda x: (-x[0], x[1]))
    for idx, (_score, time_value, memory_id, date_text, overlap_terms, snippet) in enumerate(rows[:max_rows], start=1):
        lines.append(
            f"{idx}. date/time: {date_text} | source: {memory_id} | t={time_value} | matched_terms: {overlap_terms or 'none'} | evidence: {snippet}"
        )

    lines.extend(
        [
            "",
            "[Required Comparison]",
            "1. Map each event in the question to the strongest evidence row.",
            "2. Compare event dates/times explicitly.",
            "3. Return only the final short answer.",
        ]
    )
    return "\n".join(lines)


_VALUE_CUE_PATTERN = re.compile(
    r"\b(?:\d+(?::\d+)?|\$[\d,]+|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"daily|weekly|monthly|every\s+\w+|minutes?|hours?|days?|weeks?|months?|years?|"
    r"suburbs|downtown|city|apartment|house|office|school|university)\b",
    flags=re.IGNORECASE,
)


_PREFERENCE_CUE_PATTERN = re.compile(
    r"\b(?:prefer|preference|favorite|favourite|like|love|enjoy|interested in|"
    r"looking for|want|need|recommend|suggest|tailored|compatible|specific|"
    r"advanced|high-quality|quality|views?|rooftop|balcony|language|spanish|"
    r"french|adobe|premiere|sony|healthcare|medical|deep learning)\b",
    flags=re.IGNORECASE,
)

_NEGATIVE_PREFERENCE_PATTERN = re.compile(
    r"\b(?:not prefer|don't prefer|doesn't prefer|avoid|dislike|not interested|"
    r"would not|wouldn't|not want|instead of|rather than|generic|basic|budget)\b",
    flags=re.IGNORECASE,
)

_CONSTRAINT_PREFERENCE_PATTERN = re.compile(
    r"\b(?:specific|compatible|advanced|high-quality|quality|views?|rooftop|"
    r"balcony|near|close to|must|need|needs|looking for|tailored|current|"
    r"existing|setup|tools?|brand|platform|netflix|adobe|sony|medical|healthcare)\b",
    flags=re.IGNORECASE,
)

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

_MULTI_SESSION_VALUE_PATTERN = re.compile(
    r"\b(?:\d+(?::\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"items?|projects?|trips?|days?|kits?|models?|clothes|clothing|shirts?|"
    r"pants|dress|return|pickup|pick up|led|leading|bought|worked on|spent|"
    r"visited|attended|ordered|purchased|completed|currently)\b",
    flags=re.IGNORECASE,
)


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
    r"\b(?:chapter|book|song|brand|dish|move|name|title|year|date|called|wearing|named|"
    r"show|series|season)\b)",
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


def _assistant_recall_query_tokens(question: str) -> set[str]:
    tokens = _content_tokens(question)
    filtered = {t for t in tokens if t not in _ASSISTANT_RECALL_GENERIC_TOKENS and len(t) > 2}
    return filtered or tokens


def _assistant_turn_spans(text: str) -> list[str]:
    compact = " ".join(str(text).split())
    spans = [
        match.strip()
        for match in re.findall(r"assistant:\s*(.*?)(?=\s+user:|$)", compact, flags=re.IGNORECASE)
        if match.strip()
    ]
    return spans or _split_sentences(text)


def _numbered_list_items(text: str) -> list[tuple[int, str]]:
    compact = " ".join(str(text).split())
    items: list[tuple[int, str]] = []
    pattern = re.compile(r"(?:^|\s)(\d{1,2})\.\s+(.+?)(?=\s+\d{1,2}\.\s+|$)")
    for match in pattern.finditer(compact):
        item_no = int(match.group(1))
        item_text = match.group(2).strip()
        if item_text:
            items.append((item_no, item_text[:520]))
    return items


def _assistant_recall_evidence_table(memories: List[MemoryItem], question: str, max_rows: int = 18) -> str:
    """Compact evidence for direct recall of prior assistant outputs."""
    q_tokens = _assistant_recall_query_tokens(question)
    ordinal = _requested_ordinal(question)
    final_query = bool(re.search(r"\b(?:final|finally|decided|settled|name|named|called)\b", question, flags=re.IGNORECASE))
    rows: list[tuple[float, int, str, str, str]] = []
    for memory in memories:
        for span in _assistant_turn_spans(memory.text):
            for item_no, item_text in _numbered_list_items(span):
                item_tokens = _content_tokens(item_text)
                overlap_terms = sorted(q_tokens & item_tokens)
                overlap = len(overlap_terms)
                ordinal_match = ordinal is not None and item_no == ordinal
                if not ordinal_match and overlap < 1:
                    continue
                score = (8.0 if ordinal_match else 0.0) + (4.0 * overlap) + 1.0
                rows.append(
                    (
                        score,
                        memory.time,
                        memory.id,
                        ", ".join(overlap_terms[:10]) or (f"item_{item_no}" if ordinal_match else "none"),
                        f"list_item_{item_no}: {item_text}",
                    )
                )
            sentences = _split_sentences(span) or [span]
            for sent_idx, sent in enumerate(sentences):
                s_tokens = _content_tokens(sent)
                overlap_terms = sorted(q_tokens & s_tokens)
                overlap = len(overlap_terms)
                has_value = bool(_ASSISTANT_ANSWER_VALUE_PATTERN.search(sent))
                final_bonus = final_query and bool(
                    re.search(r"\b(?:final|finally|decided|settled|name|named|called|how about)\b", sent, flags=re.IGNORECASE)
                )
                if overlap < 1 and not has_value:
                    continue
                start = max(0, sent_idx - 1)
                end = min(len(sentences), sent_idx + 2)
                context = " ".join(sentences[start:end])[:640]
                score = (4.0 * overlap) + (1.5 if has_value else 0.0) + (2.0 if final_bonus else 0.0)
                rows.append((score, memory.time, memory.id, ", ".join(overlap_terms[:10]), context))

    lines = [
        "[Assistant Recall Evidence]",
        "The question asks what the assistant previously said, wrote, recommended, named, listed, or answered.",
        "Use assistant evidence rows first. Do not answer from unrelated user requests or generic topical memories.",
        "",
        "[Question]",
        question,
        "",
        "[Candidate Prior Assistant Answers]",
    ]

    if not rows:
        lines.append("(none extracted)")
        lines.extend(["", "[Answer Rule]", "Return INSUFFICIENT only if no row contains the requested prior assistant answer."])
        return "\n".join(lines)

    rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
    seen: set[tuple[str, str]] = set()
    emitted = 0
    for score, time_value, memory_id, overlap_terms, context in rows:
        key = (memory_id, " ".join(context.lower().split())[:220])
        if key in seen:
            continue
        seen.add(key)
        emitted += 1
        lines.append(f"{emitted}. score={score:.1f} | source={memory_id} | t={time_value} | matched_terms={overlap_terms or 'none'}")
        lines.append(f"   assistant_evidence: {context}")
        if emitted >= max_rows:
            break

    lines.extend(
        [
            "",
            "[Answer Rule]",
            "If the question asks for the Nth item, use the row labeled list_item_N.",
            "If the question asks what was finally decided or named, prefer the latest row in the matching source that states the final name/choice.",
            "Return only the requested prior assistant answer or short phrase. If multiple rows conflict, prefer the row that matches the question's object most specifically.",
        ]
    )
    return "\n".join(lines)


def _versioned_evidence_table(memories: List[MemoryItem], question: str, max_rows: int = 18) -> str:
    """Compact evidence table for update/conflict questions.

    This composition mode is intentionally lossy: it keeps old values as
    explicit stale records and compresses selected long sessions into
    high-overlap evidence snippets so the reader does not receive 8K-50K raw
    memory tokens.
    """
    q_tokens = _content_tokens(question)
    old_rows: list[tuple[int, str, str, str]] = []
    current_rows: list[tuple[float, int, str, str, str]] = []

    min_time = min((m.time for m in memories), default=0)
    max_time = max((m.time for m in memories), default=0)

    for memory in memories:
        record = _old_version_record(memory.text)
        if record is not None:
            attribute, value = record
            old_rows.append((memory.time, memory.id, attribute[:220], value[:220]))
            continue

        recency = 1.0 if max_time <= min_time else (memory.time - min_time) / max(1, max_time - min_time)
        sentences = _split_sentences(memory.text)
        for sent_idx, sent in enumerate(sentences):
            s_tokens = _content_tokens(sent)
            overlap_terms = sorted(q_tokens & s_tokens)
            overlap = len(overlap_terms)
            has_value_cue = bool(_VALUE_CUE_PATTERN.search(sent))
            if overlap < 2 and not has_value_cue:
                continue
            start = max(0, sent_idx - 1)
            end = min(len(sentences), sent_idx + 2)
            context = " ".join(sentences[start:end])[:620]
            score = (4.0 * overlap) + (1.5 if has_value_cue else 0.0) + recency
            current_rows.append((score, memory.time, memory.id, ", ".join(overlap_terms[:10]), context))

    lines = [
        "[Versioned Evidence Table]",
        "Answer using the current/direct evidence. Treat older records as stale unless no current evidence supports an answer.",
        "",
        "[Question Attribute]",
        question,
        "",
        "[Older Possibly Stale Values]",
    ]

    if old_rows:
        for idx, (time_value, memory_id, attribute, value) in enumerate(sorted(old_rows, key=lambda x: x[0], reverse=True)[:8], start=1):
            lines.append(f"{idx}. source={memory_id} | t={time_value} | attribute={attribute} | old_value={value}")
    else:
        lines.append("(none detected)")

    lines.extend(["", "[Current Candidate Evidence]"])
    if not current_rows:
        lines.append("(none extracted)")
        return "\n".join(lines)

    current_rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
    seen: set[tuple[str, str]] = set()
    emitted = 0
    for score, time_value, memory_id, overlap_terms, context in current_rows:
        key = (memory_id, context)
        if key in seen:
            continue
        seen.add(key)
        emitted += 1
        lines.append(f"{emitted}. score={score:.1f} | source={memory_id} | t={time_value} | matched_terms={overlap_terms or 'none'}")
        lines.append(f"   evidence: {context}")
        if emitted >= max_rows:
            break

    return "\n".join(lines)


def _preference_evidence_table(memories: List[MemoryItem], question: str, max_rows: int = 16) -> str:
    """Compact evidence table for preference-style recommendation questions."""
    q_tokens = _content_tokens(question)
    rows: list[tuple[float, int, str, str, str]] = []
    for memory in memories:
        sentences = _split_sentences(memory.text)
        for sent_idx, sent in enumerate(sentences):
            s_tokens = _content_tokens(sent)
            overlap_terms = sorted(q_tokens & s_tokens)
            overlap = len(overlap_terms)
            has_pref = bool(_PREFERENCE_CUE_PATTERN.search(sent))
            if overlap < 2 and not has_pref:
                continue
            start = max(0, sent_idx - 1)
            end = min(len(sentences), sent_idx + 2)
            context = " ".join(sentences[start:end])[:700]
            score = (4.0 * overlap) + (2.0 if has_pref else 0.0)
            rows.append((score, memory.time, memory.id, ", ".join(overlap_terms[:10]), context))

    lines = [
        "[Preference Evidence Table]",
        "Infer the user's preference from prior memories, then answer the recommendation question according to that preference.",
        "Prefer user-stated interests, constraints, tools, brands, quality requirements, and disliked alternatives.",
        "",
        "[Current Question]",
        question,
        "",
        "[Preference Evidence]",
    ]

    if not rows:
        lines.append("(none extracted)")
        return "\n".join(lines)

    rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
    seen: set[tuple[str, str]] = set()
    emitted = 0
    for score, time_value, memory_id, overlap_terms, context in rows:
        key = (memory_id, context)
        if key in seen:
            continue
        seen.add(key)
        emitted += 1
        lines.append(f"{emitted}. score={score:.1f} | source={memory_id} | t={time_value} | matched_terms={overlap_terms or 'none'}")
        lines.append(f"   evidence: {context}")
        if emitted >= max_rows:
            break

    return "\n".join(lines)


def _preference_profile_composition(memories: List[MemoryItem], question: str, max_items: int = 8) -> str:
    """Construct a compact user preference profile instead of raw snippets."""
    q_tokens = _content_tokens(question)
    rows: list[tuple[float, int, str, str, str]] = []
    for memory in memories:
        sentences = _split_sentences(memory.text)
        for sent_idx, sent in enumerate(sentences):
            s_tokens = _content_tokens(sent)
            overlap_terms = sorted(q_tokens & s_tokens)
            overlap = len(overlap_terms)
            has_pref = bool(_PREFERENCE_CUE_PATTERN.search(sent))
            has_negative = bool(_NEGATIVE_PREFERENCE_PATTERN.search(sent))
            has_constraint = bool(_CONSTRAINT_PREFERENCE_PATTERN.search(sent))
            if overlap < 2 and not (has_pref or has_negative or has_constraint):
                continue
            start = max(0, sent_idx - 1)
            end = min(len(sentences), sent_idx + 2)
            context = " ".join(sentences[start:end])[:560]
            score = (
                4.0 * overlap
                + (2.0 if has_pref else 0.0)
                + (2.0 if has_constraint else 0.0)
                + (1.5 if has_negative else 0.0)
            )
            rows.append((score, memory.time, memory.id, ", ".join(overlap_terms[:10]), context))

    rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
    seen_contexts: set[str] = set()
    positives: list[tuple[str, str]] = []
    constraints: list[tuple[str, str]] = []
    avoids: list[tuple[str, str]] = []
    evidence: list[tuple[str, str, str]] = []

    for _score, _time, memory_id, overlap_terms, context in rows:
        normalized = " ".join(context.lower().split())
        if normalized in seen_contexts:
            continue
        seen_contexts.add(normalized)
        if _NEGATIVE_PREFERENCE_PATTERN.search(context):
            avoids.append((memory_id, context))
        elif _CONSTRAINT_PREFERENCE_PATTERN.search(context):
            constraints.append((memory_id, context))
        else:
            positives.append((memory_id, context))
        evidence.append((memory_id, overlap_terms or "none", context))
        if len(evidence) >= max_items:
            break

    lines = [
        "[User Preference Profile]",
        "Use this profile to answer the current recommendation question. Prefer specific user preferences over generic recommendations.",
        "",
        "[Current Question]",
        question,
        "",
        "[Positive Preferences]",
    ]

    if positives:
        for idx, (memory_id, text) in enumerate(positives[:max_items], start=1):
            lines.append(f"{idx}. source={memory_id} | {text}")
    else:
        lines.append("(none extracted)")

    lines.extend(["", "[Specific Constraints / Context]"])
    if constraints:
        for idx, (memory_id, text) in enumerate(constraints[:max_items], start=1):
            lines.append(f"{idx}. source={memory_id} | {text}")
    else:
        lines.append("(none extracted)")

    lines.extend(["", "[Avoid / Negative Preferences]"])
    if avoids:
        for idx, (memory_id, text) in enumerate(avoids[:max_items], start=1):
            lines.append(f"{idx}. source={memory_id} | {text}")
    else:
        lines.append("(none extracted)")

    lines.extend(["", "[Supporting Evidence]"])
    if evidence:
        for idx, (memory_id, overlap_terms, text) in enumerate(evidence[:max_items], start=1):
            lines.append(f"{idx}. source={memory_id} | matched_terms={overlap_terms} | evidence={text}")
    else:
        lines.append("(none extracted)")

    lines.extend(
        [
            "",
            "[Answer Rule]",
            "Answer by summarizing the user's likely preferences for this question. Include only preferences supported by the profile.",
        ]
    )
    return "\n".join(lines)


def _personal_fact_evidence_table(memories: List[MemoryItem], question: str, max_rows: int = 10) -> str:
    """Compact evidence table for concrete user-specific fact questions."""
    q_tokens = _content_tokens(question)
    rows: list[tuple[float, int, str, str, str]] = []
    for memory in memories:
        sentences = _split_sentences(memory.text)
        for sent_idx, sent in enumerate(sentences):
            s_tokens = _content_tokens(sent)
            overlap_terms = sorted(q_tokens & s_tokens)
            overlap = len(overlap_terms)
            has_user_fact = bool(_PERSONAL_FACT_CUE_PATTERN.search(sent))
            has_value = bool(_PERSONAL_FACT_VALUE_PATTERN.search(sent))
            if overlap < 2 and not (has_user_fact and (overlap >= 1 or has_value)):
                continue
            start = max(0, sent_idx - 1)
            end = min(len(sentences), sent_idx + 2)
            context = " ".join(sentences[start:end])[:620]
            score = (4.0 * overlap) + (2.0 if has_user_fact else 0.0) + (2.0 if has_value else 0.0)
            rows.append((score, memory.time, memory.id, ", ".join(overlap_terms[:10]), context))

    lines = [
        "[Personal Fact Evidence]",
        "Answer the question using concrete facts about the user. Prefer direct statements by the user and nearby assistant confirmations.",
        "",
        "[Question]",
        question,
        "",
        "[Candidate User Facts]",
    ]

    if not rows:
        lines.append("(none extracted)")
        return "\n".join(lines)

    rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
    seen: set[tuple[str, str]] = set()
    emitted = 0
    for score, time_value, memory_id, overlap_terms, context in rows:
        key = (memory_id, context)
        if key in seen:
            continue
        seen.add(key)
        emitted += 1
        lines.append(f"{emitted}. score={score:.1f} | source={memory_id} | t={time_value} | matched_terms={overlap_terms or 'none'}")
        lines.append(f"   evidence: {context}")
        if emitted >= max_rows:
            break

    lines.extend(
        [
            "",
            "[Answer Rule]",
            "Return only the requested value or short phrase. If the evidence does not contain it, answer INSUFFICIENT.",
        ]
    )
    return "\n".join(lines)


def _multi_session_aggregate_table(
    memories: List[MemoryItem],
    question: str,
    max_sources: int = 10,
    max_rows_per_source: int = 3,
) -> str:
    """Reader workspace for aggregating facts across multiple sessions."""
    q_tokens = _content_tokens(question)
    grouped: list[tuple[float, int, str, list[tuple[float, str, str]]]] = []
    for memory in memories:
        rows: list[tuple[float, str, str]] = []
        for sent_idx, sent in enumerate(_split_sentences(memory.text)):
            s_tokens = _content_tokens(sent)
            overlap_terms = sorted(q_tokens & s_tokens)
            overlap = len(overlap_terms)
            has_value = bool(_MULTI_SESSION_VALUE_PATTERN.search(sent))
            has_personal = bool(_PERSONAL_FACT_CUE_PATTERN.search(sent))
            if overlap < 2 and not (has_value and (overlap >= 1 or has_personal)):
                continue
            sentences = _split_sentences(memory.text)
            context = sent[:520]
            score = (4.0 * overlap) + (2.0 if has_value else 0.0) + (1.0 if has_personal else 0.0)
            rows.append((score, ", ".join(overlap_terms[:10]), context))
        if rows:
            rows.sort(key=lambda x: -x[0])
            source_score = max(score for score, _terms, _context in rows)
            grouped.append((source_score, memory.time, memory.id, rows[:max_rows_per_source]))

    lines = [
        "[Multi-Session Aggregation Evidence]",
        "Aggregate evidence across sources. Count or list each distinct user event/item/project/trip only once.",
        "If multiple sources mention different relevant items, combine them. If evidence conflicts, prefer direct user statements.",
        "",
        "[Question]",
        question,
        "",
        "[Evidence By Source]",
    ]

    if not grouped:
        lines.append("(none extracted)")
        return "\n".join(lines)

    grouped.sort(key=lambda x: (-x[0], -x[1], x[2]))
    for source_idx, (_score, time_value, memory_id, rows) in enumerate(grouped[:max_sources], start=1):
        lines.append(f"Source {source_idx}: id={memory_id} | t={time_value}")
        for row_idx, (score, overlap_terms, context) in enumerate(rows, start=1):
            lines.append(f"  {row_idx}. score={score:.1f} | matched_terms={overlap_terms or 'none'} | evidence={context}")

    lines.extend(
        [
            "",
            "[Aggregation Rule]",
            "First identify the relevant item/event/project/trip from each source, then combine across sources and return the final count or concise list requested by the question.",
        ]
    )
    return "\n".join(lines)


def _multi_session_evidence_chain(
    memories: List[MemoryItem],
    question: str,
    max_rows: int = 24,
) -> str:
    """Question-conditioned evidence chain for multi-session aggregation."""
    q_tokens = _content_tokens(question)
    rows: list[tuple[float, int, str, str, str, str]] = []
    for memory in memories:
        sentences = _split_sentences(memory.text)
        for sent_idx, sent in enumerate(sentences):
            s_tokens = _content_tokens(sent)
            overlap_terms = sorted(q_tokens & s_tokens)
            overlap = len(overlap_terms)
            has_value = bool(_MULTI_SESSION_VALUE_PATTERN.search(sent))
            has_personal = bool(_PERSONAL_FACT_CUE_PATTERN.search(sent))
            has_user_turn = sent.lower().startswith("user:")
            if overlap < 1 and not (has_value and has_personal):
                continue
            if overlap < 2 and not ((has_value or has_personal) and overlap >= 1):
                continue
            start = max(0, sent_idx - 1)
            end = min(len(sentences), sent_idx + 2)
            context = " ".join(sentences[start:end])[:620]
            score = (
                4.0 * overlap
                + (2.0 if has_value else 0.0)
                + (1.5 if has_personal else 0.0)
                + (0.5 if has_user_turn else 0.0)
            )
            rows.append((score, memory.time, memory.id, ", ".join(overlap_terms[:10]), sent[:260], context))

    lines = [
        "[Question-Conditioned Evidence Chain]",
        "Use this as a scratchpad for aggregation across sessions.",
        "Each row is a candidate fact. Keep only rows that directly satisfy the question's object and time/scope constraint.",
        "",
        "[Question]",
        question,
        "",
        "[Candidate Evidence Rows]",
    ]

    if not rows:
        lines.append("(none extracted)")
        return "\n".join(lines)

    rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
    seen_contexts: set[str] = set()
    emitted = 0
    for score, time_value, memory_id, overlap_terms, claim, context in rows:
        key = " ".join(context.lower().split())[:220]
        if key in seen_contexts:
            continue
        seen_contexts.add(key)
        emitted += 1
        lines.append(f"{emitted}. source={memory_id} | t={time_value} | score={score:.1f} | matched_terms={overlap_terms or 'none'}")
        lines.append(f"   candidate_fact: {claim}")
        lines.append(f"   local_context: {context}")
        if emitted >= max_rows:
            break

    lines.extend(
        [
            "",
            "[Aggregation Checklist]",
            "1. Identify the exact object requested by the question.",
            "2. Keep one row per distinct relevant item/event/amount; ignore distractors and examples.",
            "3. If the question asks for a count or total, compute it from the kept rows.",
            "4. Return only the final short answer.",
        ]
    )
    return "\n".join(lines)


def _extract_operator_quantity(sent: str) -> str:
    money = re.findall(r"\$\s*[0-9][0-9,]*(?:\.\d+)?", sent)
    if money:
        return ", ".join(money[:4])
    values = re.findall(
        r"\b(?:(?<!/)\d+(?::\d+)?(?!/)|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
        r"(?:items?|projects?|trips?|days?|hours?|weeks?|months?|years?|courses?|points?|people|episodes?|plants?|classes?|miles?|pounds?)?\b",
        sent,
        flags=re.IGNORECASE,
    )
    return ", ".join(v.strip() for v in values[:4]) if values else ""


def _operator_label(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(which|what)\b", q) and re.search(
        r"\b(most|largest|highest|least|lowest|smallest)\b", q
    ):
        return "argmax"
    if re.search(r"\bhow much\b|\btotal amount\b|\btotal money\b|\bdifference in price\b|\bhow much more\b", q):
        return "money"
    if re.search(r"\bhow many\b|\bnumber of\b|\btotal number\b", q):
        if re.search(r"\b(days?|hours?|weeks?|months?|years?)\b", q):
            return "duration_or_count"
        return "count"
    if re.search(r"\bhow long\b|\bdays?\b|\bweeks?\b|\bmonths?\b|\byears?\b|\bhours?\b", q):
        return "duration_or_quantity"
    return "aggregate"


def _multi_session_operator_table(
    memories: List[MemoryItem],
    question: str,
    max_rows: int = 28,
) -> str:
    """Structured evidence table for multi-session operator-style questions."""
    q_tokens = _content_tokens(question)
    rows: list[tuple[float, int, str, str, str, str, str]] = []
    for memory in memories:
        sentences = _split_sentences(memory.text)
        for sent_idx, sent in enumerate(sentences):
            s_tokens = _content_tokens(sent)
            overlap_terms = sorted(q_tokens & s_tokens)
            overlap = len(overlap_terms)
            has_value = bool(_MULTI_SESSION_VALUE_PATTERN.search(sent))
            has_personal = bool(_PERSONAL_FACT_CUE_PATTERN.search(sent))
            has_user_specific = bool(
                re.search(r"\b(user:|i|i'm|i've|i'll|my|me|we|we've|our)\b", sent, re.IGNORECASE)
            )
            is_assistant_turn = sent.lower().startswith("assistant:")
            quantity = _extract_operator_quantity(sent)
            if is_assistant_turn and not (has_personal or has_user_specific):
                continue
            if overlap < 1 and not (quantity and has_personal):
                continue
            if overlap < 2 and not ((has_value or has_personal or quantity) and overlap >= 1):
                continue
            start = max(0, sent_idx - 1)
            end = min(len(sentences), sent_idx + 2)
            context = " ".join(sentences[start:end])[:520]
            score = (
                4.0 * overlap
                + (2.0 if has_value else 0.0)
                + (1.5 if quantity else 0.0)
                + (1.0 if (has_personal or has_user_specific) else 0.0)
            )
            decision_hint = "candidate"
            if not (has_personal or has_user_specific):
                decision_hint = "exclude_if_generic"
            if re.search(r"\b(recommend|suggest|example|could|would|option|price table|generic)\b", sent, re.IGNORECASE):
                decision_hint = "exclude_if_generic"
            rows.append(
                (
                    score,
                    memory.time,
                    memory.id,
                    ", ".join(overlap_terms[:10]),
                    quantity,
                    decision_hint,
                    context,
                )
            )

    op = _operator_label(question)
    lines = [
        "[Operator-Aware Multi-Session Evidence Table]",
        f"Operation hint: {op}",
        "Use the table as structured evidence, not as a final answer.",
        "For count/total questions, include every row that satisfies the exact object and time/scope constraint.",
        "For money/duration questions, compute from included quantities only.",
        "Exclude generic assistant suggestions, examples, and unrelated numbers.",
        "",
        "[Question]",
        question,
        "",
        "| row | source_id | t | quantity | matched_terms | include_decision | evidence |",
        "| ---: | --- | ---: | --- | --- | --- | --- |",
    ]

    if not rows:
        lines.append("| 0 | none |  |  |  | exclude | no structured evidence extracted |")
    else:
        rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
        seen: set[str] = set()
        emitted = 0
        for _score, time_value, memory_id, overlap_terms, quantity, decision_hint, context in rows:
            key = " ".join(context.lower().split())[:220]
            if key in seen:
                continue
            seen.add(key)
            emitted += 1
            clean_context = context.replace("|", "/")
            lines.append(
                f"| {emitted} | {memory_id} | {time_value} | {quantity or 'unknown'} | "
                f"{overlap_terms or 'none'} | {decision_hint} | {clean_context} |"
            )
            if emitted >= max_rows:
                break

    lines.extend(
        [
            "",
            "[Required Reasoning]",
            "1. Select rows whose evidence exactly matches the asked object and time/scope.",
            "2. Treat each source_id as a separate possible event/source unless rows clearly duplicate the same event.",
            "3. Compute the requested count, total, difference, duration, or selected item.",
            "4. Return only the short final answer.",
        ]
    )
    return "\n".join(lines)


def compose_memories(memories: List[MemoryItem], question: str, mode: str = "chronological") -> List[MemoryItem]:
    if mode in {
        "chronological",
        "temporal_table",
        "temporal_table_hints",
        "temporal_event_table",
        "temporal_event_source_table",
        "temporal_pair_completion_table",
        "temporal_fact_table_topk",
        "temporal_fact_snippet_table",
        "temporal_reasoner",
        "versioned_evidence_table",
        "preference_evidence_table",
        "preference_profile_composition",
        "personal_fact_evidence_table",
        "assistant_recall_evidence_table",
        "multi_session_aggregate_table",
        "multi_session_evidence_chain",
        "multi_session_operator_table",
    }:
        return list(memories)

    stale = [m for m in memories if _is_old_version_record(m.text)]
    current = [m for m in memories if not _is_old_version_record(m.text)]

    if mode in {"reader_aware", "evidence_last"}:
        stale_sorted = sorted(stale, key=lambda m: (m.time, _relevance_score(question, m.text)))
        # Later lines are closer to the question, so put direct/current evidence last.
        current_sorted = sorted(current, key=lambda m: (_relevance_score(question, m.text), m.time))
        return stale_sorted + current_sorted
    if mode == "reader_aware_drop_stale":
        return sorted(current, key=lambda m: (_relevance_score(question, m.text), m.time))
    raise ValueError(f"Unsupported composition mode: {mode}")


def format_composed_memories(memories: List[MemoryItem], question: str, mode: str = "chronological") -> str:
    composed = compose_memories(memories, question, mode=mode)
    if not composed:
        return "(none)"
    if mode == "temporal_table":
        return _temporal_evidence_table(composed, question) + "\n\n[Raw Memories]\n" + format_memories(composed)
    if mode == "temporal_table_hints":
        return (
            "[Queried Event Hints]\n"
            + _question_event_hints(question)
            + "\n\n"
            + _temporal_evidence_table(composed, question)
            + "\n\n[Raw Memories]\n"
            + format_memories(composed)
        )
    if mode == "temporal_event_table":
        return _temporal_event_table(composed, question) + "\n\n[Raw Memories]\n" + format_memories(composed)
    if mode == "temporal_event_source_table":
        return _temporal_event_source_table(composed, question)
    if mode == "temporal_pair_completion_table":
        return _temporal_pair_completion_table(composed, question)
    if mode == "temporal_fact_table_topk":
        return _temporal_fact_table_topk(composed, question)
    if mode == "temporal_fact_snippet_table":
        return _temporal_fact_snippet_table(composed, question)
    if mode == "temporal_reasoner":
        return _temporal_reasoning_workspace(composed, question) + "\n\n[Raw Memories]\n" + format_memories(composed)
    if mode == "versioned_evidence_table":
        return _versioned_evidence_table(composed, question)
    if mode == "preference_evidence_table":
        return _preference_evidence_table(composed, question)
    if mode == "preference_profile_composition":
        return _preference_profile_composition(composed, question)
    if mode == "personal_fact_evidence_table":
        return _personal_fact_evidence_table(composed, question)
    if mode == "assistant_recall_evidence_table":
        return _assistant_recall_evidence_table(composed, question)
    if mode == "multi_session_aggregate_table":
        return _multi_session_aggregate_table(composed, question)
    if mode == "multi_session_evidence_chain":
        return _multi_session_evidence_chain(composed, question)
    if mode == "multi_session_operator_table":
        return _multi_session_operator_table(composed, question)
    if mode in {"chronological", "evidence_last"}:
        return format_memories(composed)

    stale = [m for m in composed if _is_old_version_record(m.text)]
    current = [m for m in composed if not _is_old_version_record(m.text)]
    sections: List[str] = []
    if stale and mode == "reader_aware":
        sections.append(
            "[Older possibly superseded records]\n"
            "These records may describe previous values. Use them only if no newer/direct evidence answers the question.\n"
            + "\n".join(_format_memory(m) for m in stale)
        )
    if current:
        sections.append(
            "[Current or direct evidence]\n"
            "Prefer this evidence when it conflicts with older records.\n"
            + "\n".join(_format_memory(m) for m in current)
        )
    return "\n\n".join(sections) if sections else "(none)"


def build_prompt(
    memories: List[MemoryItem],
    question: str,
    mode: str = "baseline",
    composition_mode: str = "chronological",
) -> str:
    templates = {
        "baseline": PROMPT_TEMPLATE_BASELINE,
        "strict_answer": PROMPT_TEMPLATE_STRICT_ANSWER,
        "preference_answer": PROMPT_TEMPLATE_PREFERENCE_ANSWER,
        "preference_recommendation_answer": PROMPT_TEMPLATE_PREFERENCE_RECOMMENDATION_ANSWER,
    }
    if mode not in templates:
        raise ValueError(f"Unsupported prompt mode: {mode}")
    tmpl = templates[mode]
    return tmpl.format(
        selected_memories=format_composed_memories(memories, question, mode=composition_mode),
        question=question,
    )
