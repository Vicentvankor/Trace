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

from retrieval.selectors import select_multi_session_chain_evidence_token_budget
from src.dataset_loader import MemoryItem, Sample, load_dataset


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "did",
    "different",
    "do",
    "does",
    "for",
    "from",
    "have",
    "how",
    "i",
    "in",
    "including",
    "is",
    "many",
    "me",
    "my",
    "of",
    "on",
    "or",
    "past",
    "the",
    "this",
    "to",
    "total",
    "was",
    "were",
    "what",
    "which",
}

NUMBER_WORDS = {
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
    "eleven": 11,
    "twelve": 12,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic multi-session aggregation operator.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--max_sources", type=int, default=10)
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def memory_by_id(sample: Sample) -> dict[str, MemoryItem]:
    return {memory.id: memory for memory in sample.memory_bank}


def selected_memories_from_fallback(
    sample: Sample,
    fallback_row: dict[str, Any] | None,
    budget: int,
) -> list[MemoryItem]:
    by_id = memory_by_id(sample)
    ids: list[str] = []
    if fallback_row:
        raw_ids = fallback_row.get("composed_memory_ids") or fallback_row.get("selected_memory_ids") or []
        ids = [str(x) for x in raw_ids if str(x) in by_id]
    if ids:
        return [by_id[x] for x in ids]
    return select_multi_session_chain_evidence_token_budget(sample.memory_bank, sample.question, budget)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2}


def split_sentences(text: str) -> list[str]:
    compact = " ".join(str(text).split())
    if not compact:
        return []
    parts = re.split(r"(?<=[.!?])\s+|(?:\s+(?=user:|assistant:))", compact)
    return [p.strip() for p in parts if p.strip()]


def operation_type(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(which|what)\b.*\b(most|largest|highest|least|lowest|smallest)\b", q):
        return "unsupported_argmax"
    if re.search(r"\b(how many|total number)\b\s+(?:days?|hours?|weeks?|months?|years?)\b", q):
        return "unsupported_duration"
    if re.search(r"\b(how long|how many years older|how many years will)\b", q):
        return "unsupported_duration"
    if re.search(r"\b(how much|total amount|total money)\b", q) and re.search(
        r"\b(money|spen[dt]|paid|cost|raised|donated|dollars?|\$)\b", q
    ):
        return "money_sum"
    if "how many" in q or "total number" in q:
        return "count"
    return "unsupported"


def is_grounded_user_evidence(sentence: str) -> bool:
    s = sentence.lower()
    if re.search(
        r"\b(assistant:|i can provide|i can offer|i recommend|i would recommend|some notable|try searching|"
        r"you can try|you can check|here are|options?|cost:|website allows|for a beginner|guide to)\b",
        s,
    ):
        return False
    if re.search(
        r"\b(user:|i\b|i've|i have|i had|i used to|i recently|i just|i attended|i bought|i spent|"
        r"my\b|me\b|we\b|we've|our\b)\b",
        s,
    ):
        return True
    return False


def extract_numbers(text: str) -> list[int]:
    out: list[int] = []
    for raw in re.findall(r"\b\d+\b", text):
        value = int(raw)
        if 0 < value < 10000:
            out.append(value)
    for word, value in NUMBER_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE):
            out.append(value)
    return out


def extract_money(text: str) -> list[int]:
    values: list[int] = []
    for raw in re.findall(r"\$\s*([0-9][0-9,]*)", text):
        values.append(int(raw.replace(",", "")))
    return values


def question_object_terms(question: str) -> set[str]:
    q = question.lower()
    q = re.sub(r"\bhow many\b|\bhow much\b|\bwhat is\b|\bwhat was\b", " ", q)
    q = re.sub(r"\b(total amount|total number|in total|combined)\b", " ", q)
    return content_tokens(q)


def relevant_sentences(sample: Sample, memories: list[MemoryItem], max_sentences: int = 40) -> list[tuple[float, str, str]]:
    q_terms = question_object_terms(sample.question)
    rows: list[tuple[float, str, str]] = []
    for memory in memories:
        for sent in split_sentences(memory.text):
            s_terms = content_tokens(sent)
            overlap = len(q_terms & s_terms)
            has_number = bool(extract_numbers(sent) or extract_money(sent))
            has_user = sent.lower().startswith("user:")
            if overlap <= 0 and not has_number:
                continue
            score = 2.0 * overlap + (1.5 if has_number else 0.0) + (0.5 if has_user else 0.0)
            rows.append((score, memory.id, sent[:520]))
    rows.sort(key=lambda x: (-x[0], x[1]))
    return rows[:max_sentences]


def money_sum_operator(sample: Sample, memories: list[MemoryItem]) -> tuple[str | None, dict[str, Any]]:
    rows = relevant_sentences(sample, memories)
    q_terms = question_object_terms(sample.question)
    source_values: dict[str, list[int]] = {}
    evidence: list[str] = []
    for _score, mid, sent in rows:
        s_terms = content_tokens(sent)
        if len(q_terms & s_terms) == 0:
            continue
        values = extract_money(sent)
        if not values:
            continue
        # Keep only plausible expense/fundraising sentences, not numbered lists.
        if not re.search(r"\b(spent|paid|cost|bought|purchased|raised|donated|for \$|at \$)\b", sent, flags=re.IGNORECASE):
            continue
        source_values.setdefault(mid, []).extend(values[:2])
        evidence.append(f"{mid}: {sent}")

    flat = [v for values in source_values.values() for v in values]
    if len(flat) < 2:
        return None, {"operator": "money_sum", "reason": "not enough money values", "evidence": evidence[:6]}
    total = sum(flat)
    if total <= 0:
        return None, {"operator": "money_sum", "reason": "non-positive total", "evidence": evidence[:6]}
    return f"${total:,}", {"operator": "money_sum", "values": flat, "evidence": evidence[:8]}


def count_operator(sample: Sample, memories: list[MemoryItem]) -> tuple[str | None, dict[str, Any]]:
    rows = relevant_sentences(sample, memories)
    q_terms = question_object_terms(sample.question)
    evidence_rows: list[tuple[str, str]] = []
    explicit_counts: list[int] = []
    for _score, mid, sent in rows:
        s_terms = content_tokens(sent)
        overlap = len(q_terms & s_terms)
        if overlap <= 0:
            continue
        nums = extract_numbers(sent)
        if nums and re.search(r"\b(total|this is|so far|completed|got|made|visited|attended|bought|acquired|finished)\b", sent, flags=re.IGNORECASE):
            explicit_counts.extend(n for n in nums if 0 < n <= 50)
        if is_grounded_user_evidence(sent):
            evidence_rows.append((mid, sent))

    # High-confidence path: multiple distinct relevant evidence rows, count rows.
    source_ids = []
    seen_source: set[str] = set()
    for mid, _sent in evidence_rows:
        if mid not in seen_source:
            seen_source.add(mid)
            source_ids.append(mid)

    if explicit_counts:
        # Avoid dates and years by choosing small explicit counts closest to the
        # number of source rows when possible.
        candidates = [n for n in explicit_counts if n <= max(50, len(source_ids) + 10)]
        if candidates:
            value = max(candidates)
            return str(value), {
                "operator": "count",
                "mode": "explicit_count",
                "counts": candidates[:10],
                "evidence": [f"{mid}: {sent}" for mid, sent in evidence_rows[:8]],
            }

    if 2 <= len(source_ids) <= 12 and len(evidence_rows) <= 24:
        return str(len(source_ids)), {
            "operator": "count",
            "mode": "distinct_sources",
            "source_ids": source_ids,
            "evidence": [f"{mid}: {sent}" for mid, sent in evidence_rows[:8]],
        }
    return None, {
        "operator": "count",
        "reason": "low confidence",
        "source_count": len(source_ids),
        "evidence": [f"{mid}: {sent}" for mid, sent in evidence_rows[:8]],
    }


def run_operator(
    sample: Sample,
    fallback_row: dict[str, Any] | None,
    budget: int,
) -> tuple[str | None, dict[str, Any], list[MemoryItem]]:
    selected = selected_memories_from_fallback(sample, fallback_row, budget)
    op = operation_type(sample.question)
    if op == "money_sum":
        pred, info = money_sum_operator(sample, selected)
    elif op == "count":
        pred, info = count_operator(sample, selected)
    else:
        pred, info = None, {"operator": "unsupported"}
    return pred, info, selected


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
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    used = 0
    started = time.perf_counter()
    with output_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            total += 1
            base = dict(fallback.get(sample.qid, {}))
            if str(sample.meta.get("question_type", "")) != "multi-session":
                row = {
                    **base,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold": sample.answer,
                    "operator_used": False,
                    "operator_info": {"operator": "unsupported", "reason": "non_multi_session"},
                    "method": "multi_session_aggregation_operator",
                    "question_type": sample.meta.get("question_type", ""),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if total == 1 or total % 10 == 0 or total == len(samples):
                    progress("multi_session_operator", total, len(samples), started)
                continue

            pred, info, selected = run_operator(sample, base, args.budget)
            if pred is not None:
                used += 1
                row = {
                    **base,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold": sample.answer,
                    "prediction": pred,
                    "method": "multi_session_aggregation_operator",
                    "budget": str(args.budget),
                    "budget_mode": "token",
                    "selected_memory_ids": [m.id for m in selected],
                    "num_selected": len(selected),
                    "selected_memory_tokens": sum(m.tokens for m in selected),
                    "raw_selected_memory_tokens": sum(m.tokens for m in selected),
                    "operator_used": True,
                    "operator_info": info,
                    "question_type": sample.meta.get("question_type", "multi-session"),
                }
            else:
                row = {
                    **base,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold": sample.answer,
                    "operator_used": False,
                    "operator_info": info,
                    "method": "multi_session_aggregation_operator",
                    "question_type": sample.meta.get("question_type", "multi-session"),
                }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if total == 1 or total % 10 == 0 or total == len(samples):
                progress("multi_session_operator", total, len(samples), started)
    print()
    print(f"[saved] {output_path}")
    print(f"operator_used={used} total={total}")


if __name__ == "__main__":
    main()
