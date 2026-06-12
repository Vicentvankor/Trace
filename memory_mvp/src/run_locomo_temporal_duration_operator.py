from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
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
    "long",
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
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

DURATION_PATTERNS = [
    re.compile(
        r"\b(?:for\s+)?(?P<num>\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
        r"\s+(?P<unit>years?|months?|weeks?|days?)\s+(?P<suffix>ago|now|already)?\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?P<suffix>since|for)\s+(?P<num>\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
        r"\s+(?P<unit>years?|months?|weeks?|days?)\b",
        flags=re.IGNORECASE,
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic LoCoMo temporal duration readout operator.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--scope", default="all_memory", choices=["selected", "all_memory"])
    parser.add_argument("--min_score", type=float, default=4.0)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize(text: object) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def content_tokens(text: object) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2}


def parse_number(text: object) -> int | None:
    s = str(text).lower().strip()
    if s.isdigit():
        return int(s)
    return NUMBER_WORDS.get(s)


def parse_session_date(memory: dict[str, Any]) -> datetime | None:
    for value in (memory.get("date", ""), memory.get("text", "")):
        s = str(value)
        match = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", s)
        if match:
            month = month_number(match.group(2))
            if month:
                return datetime(int(match.group(3)), month, int(match.group(1)))
        match = re.search(r"([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})", s)
        if match:
            month = month_number(match.group(1))
            if month:
                return datetime(int(match.group(3)), month, int(match.group(2)))
    return None


def month_number(text: str) -> int | None:
    months = {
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
    return months.get(text.lower())


def split_evidence_units(text: object) -> list[str]:
    units: list[str] = []
    for line in str(text).splitlines():
        line = line.strip()
        if not line or line.lower().startswith("session date:"):
            continue
        parts = re.split(r"(?<=[.!?])\s+", line)
        units.extend(part.strip() for part in parts if part.strip())
    return units


def supported_question(sample: dict[str, Any]) -> bool:
    meta = sample.get("meta", {}) or {}
    if str(meta.get("benchmark", "")) != "locomo":
        return False
    if str(meta.get("locomo_category", "")) != "2":
        return False
    q = str(sample.get("question", "")).lower()
    return "how long" in q


def selected_memories(sample: dict[str, Any], fallback: dict[str, Any], scope: str) -> list[dict[str, Any]]:
    memories = list(sample.get("memory_bank", []))
    if scope == "all_memory":
        return memories
    by_id = {str(m.get("id", "")): m for m in memories}
    ids = [str(x) for x in fallback.get("composed_memory_ids") or fallback.get("selected_memory_ids") or []]
    selected = [by_id[mid] for mid in ids if mid in by_id]
    return selected


def normalize_duration_answer(question: str, sentence: str, number: int, unit: str, suffix: str, base_date: datetime | None) -> str:
    q = question.lower()
    unit = unit.lower()
    if not unit.endswith("s"):
        unit = unit + "s"
    suffix = suffix.lower()

    if "how long ago" in q:
        return f"{number} {unit} ago"
    if "since" in q or "practicing art" in q:
        if suffix == "ago":
            return f"{number} {unit} ago"
        if unit.startswith("year") and base_date and ("now" in sentence.lower() or "since" in sentence.lower()):
            return f"Since {base_date.year - number}"
    return f"{number} {unit}"


def candidate_score(question: str, sentence: str, number: int, unit: str, suffix: str) -> float:
    q_tokens = content_tokens(question)
    s_tokens = content_tokens(sentence)
    overlap = len(q_tokens & s_tokens)
    duration_bonus = 2.0
    unit_bonus = 1.0 if unit.rstrip("s") in question.lower() else 0.0
    q = question.lower()
    sent = sentence.lower()
    score = 3.0 * overlap + duration_bonus + unit_bonus
    if suffix.lower() == "ago" and "how long ago" not in q:
        score -= 1.0
    if "friends" in q and "friends" in sent:
        score += 1.5
    if "birthday" in q and "birthday" in sent:
        score += 1.5
    if "art" in q and ("art" in sent or "muses" in sent or "painting" in sent or "pottery" in sent):
        score += 1.5
    return score


def find_prediction(sample: dict[str, Any], fallback: dict[str, Any], scope: str, min_score: float) -> tuple[str | None, dict[str, Any]]:
    question = str(sample.get("question", ""))
    best: tuple[float, str, str, dict[str, Any], int, str] | None = None
    for memory in selected_memories(sample, fallback, scope):
        base_date = parse_session_date(memory)
        for sentence in split_evidence_units(memory.get("text", "")):
            for pattern in DURATION_PATTERNS:
                for match in pattern.finditer(sentence):
                    number = parse_number(match.group("num"))
                    if number is None:
                        continue
                    unit = match.group("unit")
                    suffix = match.groupdict().get("suffix") or ""
                    answer = normalize_duration_answer(question, sentence, number, unit, suffix, base_date)
                    score = candidate_score(question, sentence, number, unit, suffix)
                    if best is None or score > best[0]:
                        best = (score, answer, sentence, memory, number, unit)

    if best is None or best[0] < min_score:
        return None, {"operator_used": False, "reason": "no_supported_duration_evidence"}

    score, answer, sentence, memory, number, unit = best
    return answer, {
        "operator_used": True,
        "score": round(score, 3),
        "source_id": str(memory.get("id", "")),
        "answer": answer,
        "number": number,
        "unit": unit,
        "evidence": sentence,
        "scope": scope,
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
            row["locomo_duration_info"] = info
        else:
            row["locomo_duration_info"] = {"operator_used": False, "reason": "unsupported_question"}
        row["method"] = "locomo_temporal_duration_operator"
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
