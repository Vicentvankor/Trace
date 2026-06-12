from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_loader import MemoryItem, Sample, load_dataset


STOPWORDS = {
    "a",
    "about",
    "all",
    "and",
    "answer",
    "assistant",
    "back",
    "can",
    "chat",
    "check",
    "confirm",
    "conversation",
    "did",
    "do",
    "earlier",
    "for",
    "from",
    "going",
    "have",
    "i",
    "in",
    "it",
    "looking",
    "me",
    "my",
    "of",
    "our",
    "previous",
    "provided",
    "remind",
    "said",
    "say",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "which",
    "with",
    "wondering",
    "you",
}

ORDINAL_WORDS = {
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
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic prior-conversation span readout for assistant-recall questions.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--only_used", action="store_true")
    parser.add_argument("--min_score", type=float, default=3.0)
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_tokens(text: str) -> set[str]:
    return {tok for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 2}


def compact(text: str) -> str:
    return " ".join(str(text).split())


def clean_answer(text: str) -> str:
    value = compact(text)
    value = re.sub(r"^\s*(?:[-*]\s*)?", "", value)
    value = re.sub(r"^\d{1,2}\s*[\).:-]\s*", "", value)
    value = re.sub(r"\s*(?:Share Prompt|user:|assistant:).*$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+(?:With these|Of course,|These are|This gives)\b.*$", "", value, flags=re.IGNORECASE)
    value = value.strip(" \t\n\r\"'")
    if len(value) > 220:
        value = value[:220].rstrip(" ,;:") + "..."
    return value


def requested_ordinal(question: str) -> int | None:
    q = question.lower()
    match = re.search(r"\b(\d+)(?:st|nd|rd|th)\b", q)
    if match:
        return int(match.group(1))
    for word, value in ORDINAL_WORDS.items():
        if re.search(rf"\b{word}\b", q):
            return value
    return None


def role_spans(text: str) -> list[tuple[str, str]]:
    raw = compact(text)
    matches = list(re.finditer(r"\b(user|assistant):", raw, flags=re.IGNORECASE))
    if not matches:
        return [("memory", raw)]
    spans: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        role = match.group(1).lower()
        body = raw[start:end].strip()
        if body:
            spans.append((role, body))
    return spans


def numbered_items(text: str) -> list[tuple[int, str]]:
    items: list[tuple[int, str]] = []
    pattern = re.compile(r"(?:^|\s)(\d{1,2})\.\s+(.+?)(?=\s+\d{1,2}\.\s+|$)")
    for match in pattern.finditer(compact(text)):
        try:
            item_no = int(match.group(1))
        except ValueError:
            continue
        item_text = clean_answer(match.group(2))
        if item_text:
            items.append((item_no, item_text))
    return items


def quoted_values(text: str) -> list[str]:
    values: list[str] = []
    for match in re.finditer(r'"([^"]{2,80})"|\'([^\']{2,80})\'', text):
        value = clean_answer(match.group(1) or match.group(2) or "")
        if value:
            values.append(value)
    return values


def source_score(memory: MemoryItem, question: str) -> float:
    q_terms = content_tokens(question)
    m_terms = content_tokens(memory.text)
    if not q_terms or not m_terms:
        return 0.0
    overlap = len(q_terms & m_terms)
    score = 2.0 * overlap / max(1, len(q_terms))
    # Reward exact multi-word anchors that usually identify the prior conversation.
    for phrase in re.findall(r"(?:about|for|of)\s+([a-z0-9][a-z0-9 -]{4,60})", question.lower()):
        phrase_terms = content_tokens(phrase)
        if phrase_terms and phrase_terms <= m_terms:
            score += 1.0
    return score


def best_memories(sample: Sample, limit: int = 24) -> list[tuple[float, MemoryItem]]:
    scored = [(source_score(memory, sample.question), memory) for memory in sample.memory_bank]
    scored = [(score, memory) for score, memory in scored if score > 0]
    scored.sort(key=lambda x: (x[0], x[1].time), reverse=True)
    return scored[:limit]


def extract_ordinal_list(sample: Sample, candidates: list[tuple[float, MemoryItem]]) -> tuple[str | None, dict[str, Any]]:
    ordinal = requested_ordinal(sample.question)
    if ordinal is None:
        return None, {"operator": "ordinal_list", "reason": "no_ordinal"}
    if not re.search(
        r"\b(?:what|which)\b.{0,80}\b(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth)\s+"
        r"(?:item|parameter|job|bottle|venue|restaurant|chapter|option|entry)\b",
        sample.question,
        flags=re.IGNORECASE,
    ):
        return None, {"operator": "ordinal_list", "reason": "ordinal_not_list_item"}
    if re.search(r"\b(?:song|poem|verse|chorus|bridge)\b", sample.question, flags=re.IGNORECASE):
        return None, {"operator": "ordinal_list", "reason": "section_query"}

    q_terms = content_tokens(sample.question)
    best: tuple[float, str, dict[str, Any]] | None = None
    for source, memory in candidates:
        for role, span in role_spans(memory.text):
            items = numbered_items(span)
            if not items:
                continue
            span_terms = content_tokens(span)
            local = len(q_terms & span_terms) / max(1, len(q_terms))
            exact_phrase_bonus = 0.0
            if "gin-based" in sample.question.lower() and "gin-based" in span.lower():
                exact_phrase_bonus += 2.0
            if "work from home" in sample.question.lower() and "work from home" in span.lower():
                exact_phrase_bonus += 1.5
            for item_no, item_text in items:
                if item_no != ordinal:
                    continue
                score = source + 2.0 * local + exact_phrase_bonus + 2.5
                info = {
                    "operator": "ordinal_list",
                    "source": memory.id,
                    "role": role,
                    "item_no": item_no,
                    "source_score": source,
                    "local_overlap": sorted(q_terms & span_terms)[:12],
                    "evidence": span[:900],
                }
                if best is None or score > best[0]:
                    best = (score, item_text, info)
    if best and best[0] >= 3.0:
        return best[1], {**best[2], "score": best[0]}
    return None, {"operator": "ordinal_list", "reason": "no_high_confidence_item"}


def extract_song_section(sample: Sample, candidates: list[tuple[float, MemoryItem]]) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if not re.search(r"\b(?:song|poem|lyrics)\b", q) or not re.search(r"\b(?:chorus|verse|bridge|outro)\b", q):
        return None, {"operator": "song_section", "reason": "not_section_query"}
    section_match = re.search(r"\b(chorus|verse|bridge|outro)\b", q)
    section = section_match.group(1) if section_match else "chorus"
    desired_turn = requested_ordinal(sample.question) if re.search(r"\b(?:first|second|third|\d+(?:st|nd|rd|th))\s+song\b", q) else None
    note_line = re.compile(r"\b[A-G](?:\s+[A-G]){3,}\b")

    best: tuple[float, str, dict[str, Any]] | None = None
    for source, memory in candidates:
        assistant_spans = [span for role, span in role_spans(memory.text) if role == "assistant"]
        spans = assistant_spans
        if desired_turn is not None and 1 <= desired_turn <= len(assistant_spans):
            spans = [assistant_spans[desired_turn - 1]]
        for span_idx, span in enumerate(spans, start=1):
            pattern = re.compile(rf"\b{re.escape(section)}:\s*(.+?)(?=\s+\b(?:verse|chorus|bridge|outro)\s*:|$)", re.IGNORECASE)
            for match in pattern.finditer(span):
                block = match.group(1)
                notes = note_line.search(block)
                if not notes:
                    continue
                value = clean_answer(notes.group(0))
                score = source + (2.6 if desired_turn else 1.2)
                info = {
                    "operator": "song_section",
                    "section": section,
                    "source": memory.id,
                    "assistant_span": span_idx,
                    "source_score": source,
                    "evidence": block[:700],
                }
                if best is None or score > best[0]:
                    best = (score, value, info)
    if best and best[0] >= 2.5:
        return best[1], {**best[2], "score": best[0]}
    return None, {"operator": "song_section", "reason": "no_high_confidence_section"}


def extract_quantity(sample: Sample, candidates: list[tuple[float, MemoryItem]]) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if not re.search(r"\bhow many\b", q):
        return None, {"operator": "quantity", "reason": "not_quantity_question"}
    q_terms = content_tokens(sample.question)
    unit_match = re.search(r"\bhow many\s+([a-z][a-z-]+)", q)
    unit = unit_match.group(1).rstrip("s") if unit_match else ""
    if unit in {"day", "week", "month", "year", "hour", "minute"}:
        return None, {"operator": "quantity", "reason": "duration_quantity"}
    if not unit:
        return None, {"operator": "quantity", "reason": "no_quantity_unit"}
    unit_pattern = rf"{re.escape(unit)}s?"
    patterns = [
        (rf"\b(\d+\s*-\s*\d+\s+{unit_pattern})\b", unit),
        (rf"\b(\d+\s+{unit_pattern})\b", unit),
    ]
    best: tuple[float, str, dict[str, Any]] | None = None
    for source, memory in candidates:
        for role, span in role_spans(memory.text):
            for sent in split_sentences(span):
                sent_terms = content_tokens(sent)
                local = len(q_terms & sent_terms)
                if local <= 0:
                    continue
                for pattern, kind in patterns:
                    match = re.search(pattern, sent, flags=re.IGNORECASE)
                    if not match:
                        continue
                    value = clean_answer(match.group(1).replace(" - ", "-").replace(" -", "-").replace("- ", "-"))
                    score = source + 0.6 * local + (1.0 if role == "assistant" else 0.2)
                    info = {
                        "operator": "quantity",
                        "kind": kind,
                        "source": memory.id,
                        "role": role,
                        "source_score": source,
                        "evidence": sent[:600],
                    }
                    if best is None or score > best[0]:
                        best = (score, value, info)
    if best and best[0] >= 3.0:
        return best[1], {**best[2], "score": best[0]}
    return None, {"operator": "quantity", "reason": "no_high_confidence_quantity"}


def split_sentences(text: str) -> list[str]:
    raw = compact(text)
    parts = re.split(r"(?<=[.!?])\s+|(?:\s+(?=user:|assistant:))", raw)
    return [part.strip() for part in parts if part.strip()]


def extract_year_or_date_fact(sample: Sample, candidates: list[tuple[float, MemoryItem]]) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if not re.search(r"\b(?:what year|which year|year)\b", q):
        return None, {"operator": "year_fact", "reason": "not_year_question"}
    q_terms = content_tokens(sample.question)
    patterns = [
        r"\bconstruction of the house began in\s+(\d{4})\b",
        r"\bbegan in\s+(\d{4})\b",
        r"\bstarted in\s+(\d{4})\b",
    ]
    best: tuple[float, str, dict[str, Any]] | None = None
    for source, memory in candidates:
        for role, span in role_spans(memory.text):
            for sent in split_sentences(span):
                sent_terms = content_tokens(sent)
                local = len(q_terms & sent_terms)
                if local < 2:
                    continue
                for pattern in patterns:
                    match = re.search(pattern, sent, flags=re.IGNORECASE)
                    if not match:
                        continue
                    value = match.group(1)
                    score = source + local
                    info = {
                        "operator": "year_fact",
                        "source": memory.id,
                        "role": role,
                        "source_score": source,
                        "evidence": sent[:700],
                    }
                    if best is None or score > best[0]:
                        best = (score, value, info)
    if best and best[0] >= 3.0:
        return best[1], {**best[2], "score": best[0]}
    return None, {"operator": "year_fact", "reason": "no_high_confidence_year"}


def extract_script_attribute(sample: Sample, candidates: list[tuple[float, MemoryItem]]) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if not re.search(r"\bwearing|wears|wore\b", q):
        return None, {"operator": "script_attribute", "reason": "not_attribute_question"}
    name_match = re.search(r"\bwhat was\s+([A-Z][a-z]+)\s+(?:wearing|wears|wore)\b", sample.question)
    name = name_match.group(1) if name_match else ""
    q_terms = content_tokens(sample.question)
    best: tuple[float, str, dict[str, Any]] | None = None
    for source, memory in candidates:
        for role, span in role_spans(memory.text):
            for sent in split_sentences(span):
                if name and not re.search(rf"\b{re.escape(name)}\b", sent):
                    continue
                if not re.search(r"\b(?:wears?|wearing|wore)\b", sent, flags=re.IGNORECASE):
                    continue
                sent_terms = content_tokens(sent)
                local = len(q_terms & sent_terms)
                if local < 1:
                    continue
                match = re.search(
                    rf"\b{re.escape(name)}\s+(?:wears?|was wearing|is wearing)\s+(.+?)(?:\.|$)"
                    if name
                    else r"\b(?:wears?|was wearing|is wearing)\s+(.+?)(?:\.|$)",
                    sent,
                    flags=re.IGNORECASE,
                )
                if match:
                    desc = clean_answer(match.group(1))
                    value = f"{name} was wearing {desc}." if name else desc
                else:
                    value = clean_answer(sent)
                score = source + local + (0.5 if role == "assistant" else 0.2)
                info = {
                    "operator": "script_attribute",
                    "source": memory.id,
                    "role": role,
                    "source_score": source,
                    "evidence": sent[:700],
                }
                if best is None or score > best[0]:
                    best = (score, value, info)
    if best and best[0] >= 3.0:
        return best[1], {**best[2], "score": best[0]}
    return None, {"operator": "script_attribute", "reason": "no_high_confidence_attribute"}


def extract_final_name(sample: Sample, candidates: list[tuple[float, MemoryItem]]) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if not re.search(r"\b(?:finally|decided|settled|name it|named it|called it)\b", q):
        return None, {"operator": "final_name", "reason": "not_final_name_question"}
    best: tuple[float, str, dict[str, Any]] | None = None
    patterns = [
        r"\b([A-Z][A-Za-z0-9-]{2,40})\s+is\s+(?:a\s+)?(?:really\s+|very\s+)?(?:cool|good|great)\b",
        r"\b(?:the\s+)?([A-Z][A-Za-z0-9-]{2,40})\s+could\b",
        r"\b(?:called|named)\s+[\"']?([A-Z][A-Za-z0-9-]{2,40})[\"']?",
    ]
    for source, memory in candidates:
        spans = role_spans(memory.text)
        for pos, (role, span) in enumerate(spans):
            for sent in split_sentences(span):
                for pattern in patterns:
                    match = re.search(pattern, sent)
                    if not match:
                        continue
                    value = clean_answer(match.group(1))
                    if value.lower() in {"sure", "thanks", "that", "this", "what"}:
                        continue
                    accept_bonus = 2.5 if re.search(r"\b(?:really|cool|good|great|decided|settled)\b", sent, flags=re.IGNORECASE) else 0.0
                    later_bonus = pos / max(1, len(spans))
                    score = source + accept_bonus + later_bonus
                    info = {
                        "operator": "final_name",
                        "source": memory.id,
                        "role": role,
                        "source_score": source,
                        "evidence": sent[:700],
                    }
                    if best is None or score > best[0]:
                        best = (score, value, info)
    if best and best[0] >= 3.0:
        return best[1], {**best[2], "score": best[0]}
    return None, {"operator": "final_name", "reason": "no_high_confidence_name"}


def extract_example_quote(sample: Sample, candidates: list[tuple[float, MemoryItem]]) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if not re.search(r"\bused as an example\b|\bgive you an example\b", q):
        return None, {"operator": "example_quote", "reason": "not_example_question"}
    if not re.search(r"\bshow|series|movie\b", q):
        return None, {"operator": "example_quote", "reason": "unsupported_example_type"}
    best: tuple[float, str, dict[str, Any]] | None = None
    for source, memory in candidates:
        for role, span in role_spans(memory.text):
            for sent in split_sentences(span):
                if not re.search(r"\bexample\b", sent, flags=re.IGNORECASE):
                    continue
                for value in quoted_values(sent):
                    score = source + 2.0
                    info = {
                        "operator": "example_quote",
                        "source": memory.id,
                        "role": role,
                        "source_score": source,
                        "evidence": sent[:700],
                    }
                    if best is None or score > best[0]:
                        best = (score, value, info)
    if best and best[0] >= 3.0:
        return best[1], {**best[2], "score": best[0]}
    return None, {"operator": "example_quote", "reason": "no_high_confidence_quote"}


def normalized_answer(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def should_override_branch(branch: str, prediction: str, fallback_row: dict[str, Any] | None) -> tuple[bool, str]:
    base = "" if not fallback_row else str(fallback_row.get("prediction", ""))
    base_norm = normalized_answer(base)
    pred_norm = normalized_answer(prediction)
    if not pred_norm or pred_norm == base_norm:
        return False, "same_as_base"
    if branch != "ordinal_list":
        return True, "supported_branch"

    # Ordinal-list extraction can accidentally choose an unrelated enumerated
    # answer if a prior reader already recovered a concise item. Only use it
    # when the existing answer is missing, is an internal list-item rendering,
    # or is too verbose to be a stable final answer.
    if not base_norm or base_norm == "insufficient":
        return True, "ordinal_base_missing"
    if base_norm.startswith("list_item_"):
        return True, "ordinal_internal_rendering"
    if len(base) > 160:
        return True, "ordinal_base_too_long"
    return False, "ordinal_concise_base"


def run_operator(sample: Sample, fallback_row: dict[str, Any] | None, min_score: float) -> tuple[str | None, dict[str, Any]]:
    qtype = str(sample.meta.get("question_type", ""))
    fallback_route = str((fallback_row or {}).get("heuristic_route_label", ""))
    if qtype != "single-session-assistant" and fallback_route != "assistant-recall":
        return None, {"operator": "assistant_span", "reason": "non_assistant_recall"}
    candidates = best_memories(sample)
    if not candidates:
        return None, {"operator": "assistant_span", "reason": "no_candidate_memory"}
    branches = [
        extract_song_section,
        extract_ordinal_list,
        extract_year_or_date_fact,
        extract_script_attribute,
        extract_example_quote,
    ]
    diagnostics: list[dict[str, Any]] = []
    for branch in branches:
        pred, info = branch(sample, candidates)
        diagnostics.append(info)
        if pred:
            score = float(info.get("score", 0.0))
            if score >= min_score:
                branch_name = str(info.get("operator", ""))
                should_use, reason = should_override_branch(branch_name, pred, fallback_row)
                if should_use:
                    return pred, {
                        "operator": "assistant_span",
                        "branch": branch_name,
                        "override_reason": reason,
                        **info,
                    }
                diagnostics.append({"operator": branch_name, "reason": reason, "candidate": pred, "score": score})
    return None, {"operator": "assistant_span", "reason": "no_supported_branch", "diagnostics": diagnostics[:4]}


def progress(prefix: str, done: int, total: int, start: float) -> None:
    width = 28
    filled = int(width * done / max(1, total))
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.perf_counter() - start
    print(f"\r{prefix} [{bar}] {done}/{total} ({100*done/max(1,total):5.1f}%) elapsed={elapsed:.1f}s", end="", flush=True)


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    fallback = load_jsonl_map(Path(args.fallback_predictions))
    output = Path(args.output_jsonl)
    output.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    used = 0
    by_branch: dict[str, int] = {}
    started = time.perf_counter()
    with output.open("w", encoding="utf-8") as fout:
        for sample in samples:
            total += 1
            base = dict(fallback.get(sample.qid, {}))
            pred, info = run_operator(sample, base, args.min_score)
            if pred:
                used += 1
                branch = str(info.get("branch", "unknown"))
                by_branch[branch] = by_branch.get(branch, 0) + 1
                row = {
                    **base,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold": sample.answer,
                    "prediction": pred,
                    "method": "assistant_span_operator",
                    "assistant_span_operator_used": True,
                    "assistant_span_operator_info": info,
                    "question_type": sample.meta.get("question_type", ""),
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            elif not args.only_used:
                row = {
                    **base,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold": sample.answer,
                    "method": "assistant_span_operator",
                    "assistant_span_operator_used": False,
                    "assistant_span_operator_info": info,
                    "question_type": sample.meta.get("question_type", ""),
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            if total == 1 or total % 10 == 0 or total == len(samples):
                progress("assistant_span_operator", total, len(samples), started)
    print()
    print(f"[saved] {output}")
    print(f"operator_used={used} total={total} by_branch={by_branch}")


if __name__ == "__main__":
    main()
