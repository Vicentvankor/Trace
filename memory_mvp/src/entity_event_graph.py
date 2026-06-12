from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from src.dataset_loader import MemoryItem, Sample


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "hers",
    "him",
    "his",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "she",
    "that",
    "the",
    "their",
    "them",
    "they",
    "this",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "would",
    "you",
    "your",
}


EVENT_KEYWORDS = {
    "activity": {
        "attended",
        "camping",
        "class",
        "conference",
        "event",
        "group",
        "joined",
        "painted",
        "parade",
        "race",
        "research",
        "researched",
        "signed",
        "visited",
        "volunteering",
        "went",
    },
    "preference": {
        "enjoy",
        "favorite",
        "favourite",
        "like",
        "love",
        "prefer",
        "want",
    },
    "relationship": {
        "breakup",
        "family",
        "friend",
        "friends",
        "husband",
        "married",
        "mentor",
        "relationship",
        "single",
        "support",
    },
    "identity_trait": {
        "accept",
        "brave",
        "career",
        "counseling",
        "creative",
        "goal",
        "identity",
        "mental",
        "motivated",
        "passionate",
        "transition",
        "transgender",
    },
    "temporal": {
        "ago",
        "already",
        "before",
        "currently",
        "last",
        "next",
        "now",
        "recently",
        "since",
        "week",
        "year",
        "yesterday",
    },
}


@dataclass(frozen=True)
class EventNode:
    node_id: str
    memory_id: str
    source_id: str
    time: int
    date: str
    speaker: str
    event_type: str
    text: str
    tokens: int
    score: float = 0.0


def source_id(memory_id: object) -> str:
    text = str(memory_id)
    if "__chunk_" in text:
        return text.split("__chunk_", 1)[0]
    return text


def tokenize(text: object) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_tokens(text: object) -> set[str]:
    return {tok for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 2}


def estimate_tokens(text: object) -> int:
    return max(1, len(str(text).split()))


def session_date(memory: MemoryItem) -> str:
    match = re.search(r"Session date:\s*([^\n]+)", memory.text)
    if match:
        return match.group(1).strip()
    return ""


def split_utterances(memory: MemoryItem) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    current_speaker = ""
    current_parts: list[str] = []

    def flush() -> None:
        nonlocal current_speaker, current_parts
        text = " ".join(part.strip() for part in current_parts if part.strip()).strip()
        if current_speaker and text:
            rows.append((current_speaker, text))
        current_speaker = ""
        current_parts = []

    for raw_line in memory.text.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("session date:"):
            continue
        match = re.match(r"([A-Z][A-Za-z]+)\s+\(D\d+:\d+\):\s*(.*)", line)
        if match:
            flush()
            current_speaker = match.group(1)
            current_parts = [match.group(2)]
            continue
        caption_match = re.match(r"([A-Z][A-Za-z]+)\s+image caption:\s*(.*)", line)
        if caption_match:
            flush()
            current_speaker = caption_match.group(1)
            current_parts = [f"image: {caption_match.group(2)}"]
            continue
        if current_speaker:
            current_parts.append(line)
    flush()
    return rows


def infer_event_type(text: str) -> str:
    text_tokens = set(tokenize(text))
    best_type = "general"
    best_hits = 0
    for event_type, keywords in EVENT_KEYWORDS.items():
        hits = len(text_tokens & keywords)
        if hits > best_hits:
            best_type = event_type
            best_hits = hits
    return best_type


def extract_event_graph(sample: Sample) -> list[EventNode]:
    nodes: list[EventNode] = []
    for memory in sorted(sample.memory_bank, key=lambda item: item.time):
        date = session_date(memory)
        for idx, (speaker, text) in enumerate(split_utterances(memory), start=1):
            if len(content_tokens(text)) < 2:
                continue
            nodes.append(
                EventNode(
                    node_id=f"{memory.id}::e{idx}",
                    memory_id=memory.id,
                    source_id=source_id(memory.id),
                    time=memory.time,
                    date=date,
                    speaker=speaker,
                    event_type=infer_event_type(text),
                    text=text,
                    tokens=estimate_tokens(text),
                )
            )
    return nodes


def focus_entities(question: str, nodes: Iterable[EventNode]) -> set[str]:
    question_lower = question.lower()
    speakers = {node.speaker for node in nodes}
    found = {speaker for speaker in speakers if speaker.lower() in question_lower}
    if found:
        return found
    # LoCoMo questions often omit the second participant; keep both primary speakers.
    return set(sorted(speakers)[:3])


def query_event_hints(question: str) -> set[str]:
    q = question.lower()
    hints: set[str] = set()
    if any(term in q for term in ("when", "how long", "ago", "before", "after")):
        hints.add("temporal")
    if any(term in q for term in ("relationship", "married", "single", "friend", "support")):
        hints.add("relationship")
    if any(term in q for term in ("like", "prefer", "favorite", "enjoy", "would")):
        hints.add("preference")
    if any(term in q for term in ("research", "career", "identity", "motivat", "personality", "trait")):
        hints.add("identity_trait")
    return hints


def score_event(question: str, node: EventNode, entities: set[str] | None = None) -> float:
    q_tokens = content_tokens(question)
    n_tokens = content_tokens(node.text)
    overlap = len(q_tokens & n_tokens)
    jaccard = overlap / max(1, len(q_tokens | n_tokens))
    score = 8.0 * jaccard + 1.5 * overlap
    if entities and node.speaker in entities:
        score += 2.0
    hints = query_event_hints(question)
    if node.event_type in hints:
        score += 2.0
    if any(tok in n_tokens for tok in ("yesterday", "last", "next", "since", "ago")) and "temporal" in hints:
        score += 1.5
    if "image:" in node.text.lower() and len(q_tokens & n_tokens) == 0:
        score -= 1.0
    return score


def rank_event_graph(sample: Sample) -> list[EventNode]:
    nodes = extract_event_graph(sample)
    entities = focus_entities(sample.question, nodes)
    scored: list[EventNode] = []
    for node in nodes:
        scored.append(
            EventNode(
                node_id=node.node_id,
                memory_id=node.memory_id,
                source_id=node.source_id,
                time=node.time,
                date=node.date,
                speaker=node.speaker,
                event_type=node.event_type,
                text=node.text,
                tokens=node.tokens,
                score=score_event(sample.question, node, entities),
            )
        )
    return sorted(scored, key=lambda node: (-node.score, node.time, node.node_id))


def select_event_graph_nodes(sample: Sample, budget: int, min_score: float = 1.0) -> list[EventNode]:
    selected: list[EventNode] = []
    used = 0
    seen_text: set[str] = set()
    for node in rank_event_graph(sample):
        if node.score < min_score and selected:
            break
        key = re.sub(r"\W+", " ", node.text.lower()).strip()
        if key in seen_text:
            continue
        cost = max(1, node.tokens)
        if used + cost > budget:
            continue
        selected.append(node)
        seen_text.add(key)
        used += cost
        if used >= budget:
            break
    return sorted(selected, key=lambda node: (node.time, node.node_id))


def compile_entity_event_chain(sample: Sample, budget: int = 1200, min_score: float = 1.0) -> str:
    nodes = select_event_graph_nodes(sample, budget=budget, min_score=min_score)
    lines = [
        "Entity-event evidence chain:",
        f"Question: {sample.question}",
    ]
    for node in nodes:
        lines.append(
            f"- [{node.source_id} | t={node.time} | {node.date} | {node.speaker} | "
            f"{node.event_type} | score={node.score:.2f}] {node.text}"
        )
    return "\n".join(lines)
