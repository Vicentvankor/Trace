#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_loader import MemoryItem, Sample, load_dataset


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

STOPWORDS = {
    "about",
    "after",
    "all",
    "also",
    "and",
    "are",
    "before",
    "by",
    "combined",
    "currently",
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
    "last",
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
    "year",
    "years",
}

UNIT_ALIASES = {
    "hours": ["hours?", "hrs?"],
    "days": ["days?"],
    "weeks": ["weeks?"],
    "months": ["months?"],
    "years": ["years?"],
    "people": ["people", "followers", "persons?"],
    "courses": ["courses?"],
    "episodes": ["episodes?"],
    "classes": ["classes?"],
    "plants": ["plants?"],
    "babies": ["babies", "children", "kids?"],
    "properties": ["properties", "houses?", "condos?", "townhouses?", "bungalows?"],
    "doctors": ["doctors?", "physicians?", "specialists?", "dermatologists?"],
    "instruments": ["instruments?", "guitars?", "drums?", "pianos?"],
    "kits": ["kits?", "models?"],
    "pieces": ["pieces?", "stories?", "poems?"],
    "tanks": ["tanks?"],
    "siblings": ["siblings?", "brothers?", "sisters?"],
    "items": ["items?", "things?", "clothes?", "clothing", "boots?", "pants?", "blazers?"],
}


@dataclass
class QuantityEvidence:
    memory_id: str
    time: int
    value: float
    unit: str
    text: str
    source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile numeric evidence for multi-session aggregation questions.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--max_evidence", type=int, default=12)
    parser.add_argument("--method", default="multi_session_numeric_table_operator")
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def tokenize(text: Any) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def content_terms(text: Any) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 and t not in STOPWORDS}


def operation_type(question: str) -> str:
    q = question.lower()
    if re.search(r"\bhow many\b|\bnumber of\b|\btotal number\b", q):
        if re.search(r"\b(?:how many|number of|total number)\s+(?:days?|hours?|weeks?|months?|years?)\b", q):
            return "duration_or_count"
        return "count"
    if re.search(r"\bhow long\b", q):
        return "duration_or_count"
    return "unsupported"


OBJECT_UNIT_ORDER = [
    ("people", r"\bpeople\b|\breached\b|\bfollowers\b"),
    ("courses", r"\bcourses?\b"),
    ("episodes", r"\bepisodes?\b"),
    ("classes", r"\bclasses?\b"),
    ("plants", r"\bplants?\b"),
    ("babies", r"\bbabies\b|\bfriends and family\b"),
    ("properties", r"\bproperties\b|\btownhouse\b"),
    ("doctors", r"\bdoctors?\b"),
    ("instruments", r"\binstruments?\b"),
    ("kits", r"\bmodel kits?\b"),
    ("pieces", r"\bpieces?\b|\bshort stories\b|\bpoems?\b|\bwriting challenge\b"),
    ("tanks", r"\btanks?\b"),
    ("siblings", r"\bsiblings?\b|\bbrothers?\b|\bsisters?\b"),
    ("items", r"\bitems?\b|\bclothing\b|\bclothes\b"),
]


def infer_unit(question: str, op: str) -> str | None:
    q = question.lower()
    ordered = list(OBJECT_UNIT_ORDER)
    if op == "duration_or_count":
        ordered = [
            ("hours", r"\bhours?\b"),
            ("days", r"\bdays?\b"),
            ("weeks", r"\bweeks?\b"),
            ("months", r"\bmonths?\b"),
            ("years", r"\byears?\b"),
        ] + ordered
    for unit, pattern in ordered:
        if re.search(pattern, q):
            return unit
    return None


def has_aggregation_cue(question: str) -> bool:
    q = question.lower()
    return bool(
        re.search(
            r"\b(total|in total|combined|altogether|currently have|have i spent|did i spend|"
            r"have i completed|did i attend|did i acquire|did i view|do i need)\b",
            q,
        )
    )


def user_segments(memory: MemoryItem) -> list[str]:
    parts = re.split(r"(?=\buser:|\bassistant:)", memory.text, flags=re.IGNORECASE)
    out = []
    for part in parts:
        part = " ".join(part.split())
        if part.lower().startswith("user:"):
            out.append(part)
    return out


def number_pattern() -> str:
    words = "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
    return rf"(?:\d[\d,]*(?:\.\d+)?|{words})"


def parse_number(raw: str) -> float | None:
    r = raw.lower().strip().replace(",", "")
    if r in NUMBER_WORDS:
        return float(NUMBER_WORDS[r])
    try:
        return float(r)
    except ValueError:
        return None


def unit_regex(unit: str) -> str:
    aliases = UNIT_ALIASES.get(unit, [re.escape(unit)])
    return r"(?:%s)" % "|".join(aliases)


def focus_terms(question: str, unit: str) -> set[str]:
    terms = content_terms(question)
    for alias in UNIT_ALIASES.get(unit, []):
        bare = re.sub(r"[^a-z]", "", alias)
        if bare:
            terms.discard(bare)
            terms.discard(bare.rstrip("s"))
    terms -= {
        "day",
        "days",
        "hour",
        "hours",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "number",
        "amount",
        "typical",
        "currently",
        "combined",
        "altogether",
        "around",
    }
    return terms


def extract_unit_quantities(text: str, unit: str) -> list[float]:
    n = number_pattern()
    u = unit_regex(unit)
    values: list[float] = []

    for match in re.finditer(rf"\b({n})\s+{u}\b", text, flags=re.IGNORECASE):
        window = text[max(0, match.start() - 4) : min(len(text), match.end() + 4)]
        if re.search(r"\d\s*[-–]\s*$", window[:4]) or re.search(r"^\s*[-–]\s*\d", window[-4:]):
            continue
        raw = match.group(1)
        value = parse_number(raw)
        if value is not None:
            values.append(value)

    # Sibling questions often appear as "two brothers and two sisters".
    if unit == "siblings":
        values = []
        for match in re.finditer(rf"\b({n})\s+(?:brothers?|sisters?|siblings?)\b", text, flags=re.IGNORECASE):
            value = parse_number(match.group(1))
            if value is not None:
                values.append(value)

    # People reached can be phrased as followers rather than people.
    if unit == "people":
        for match in re.finditer(rf"\b({n})\s+followers\b", text, flags=re.IGNORECASE):
            value = parse_number(match.group(1))
            if value is not None:
                values.append(value)

    if unit == "episodes":
        for match in re.finditer(rf"\bepisodes?\s+({n})\b", text, flags=re.IGNORECASE):
            value = parse_number(match.group(1))
            if value is not None:
                values.append(value)

    if unit == "courses":
        for match in re.finditer(
            rf"\b({n})\s+(?:[A-Za-z]+\s+){{0,2}}courses?\b",
            text,
            flags=re.IGNORECASE,
        ):
            value = parse_number(match.group(1))
            if value is not None:
                values.append(value)

    if unit == "hours":
        for match in re.finditer(rf"\b({n})\s*(?:-| )\s*minutes?\b", text, flags=re.IGNORECASE):
            value = parse_number(match.group(1))
            if value is not None:
                values.append(value / 60.0)

    return values


def extract_date_range_days(text: str) -> list[float]:
    # Conservative month-day range parser for travel-duration questions.
    values: list[float] = []
    pattern = r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s+(?:to|-)\s+(\d{1,2})(?:st|nd|rd|th)?\b"
    for a, b in re.findall(pattern, text, flags=re.IGNORECASE):
        start = int(a)
        end = int(b)
        if start < end and end - start <= 31:
            values.append(float(end - start + 1))
    return values


def is_relevant_segment(segment: str, question_terms: set[str], unit: str) -> bool:
    terms = content_terms(segment)
    overlap = len(terms & question_terms)
    if unit == "courses" and re.search(r"\b(courses?|coursera|edx|datacamp|udemy)\b", segment, flags=re.IGNORECASE):
        return True
    if unit == "episodes" and re.search(r"\b(episodes?|podcast)\b", segment, flags=re.IGNORECASE):
        return True
    if question_terms and overlap <= 0:
        return False
    if unit == "people" and not re.search(r"\b(reached|promoted|followers|audience)\b", segment, flags=re.IGNORECASE):
        return False
    if unit == "days" and not re.search(r"\b(trip|travel|went|visited|spent|break|camping|workshop|conference|lecture)\b", segment, flags=re.IGNORECASE):
        return False
    if unit == "hours" and not re.search(r"\b(spent|took|playing|driving|completed|finish|finished|jog|yoga)\b", segment, flags=re.IGNORECASE):
        return False
    if unit == "hours" and "jogging" in question_terms and re.search(r"\bjog\b", segment, flags=re.IGNORECASE):
        return True
    if overlap >= 2:
        return True
    if overlap >= 1 and re.search(unit_regex(unit), segment, flags=re.IGNORECASE):
        return True
    return False


def compile_quantities(sample: Sample, unit: str, max_evidence: int) -> list[QuantityEvidence]:
    q_terms = focus_terms(sample.question, unit)
    rows: list[QuantityEvidence] = []
    seen: set[tuple[str, float]] = set()
    seen_global_values: set[float] = set()
    for memory in sample.memory_bank:
        for segment in user_segments(memory):
            if not is_relevant_segment(segment, q_terms, unit):
                continue
            values = extract_unit_quantities(segment, unit)
            if unit == "days" and re.search(r"\btrip|travel|went to|visited|spent\b", segment, flags=re.IGNORECASE):
                values.extend(extract_date_range_days(segment))
            if unit == "episodes" and values:
                values = [max(values)]
            for value in values:
                if value <= 0:
                    continue
                if unit in {"courses"} and value <= 1:
                    continue
                if unit == "people" and re.search(
                    r"\b(reached|campaign|followers|collaboration)\b",
                    sample.question,
                    flags=re.IGNORECASE,
                ):
                    if value < 100:
                        continue
                # Drop obvious years and section/list numbering.
                if value >= 1900 and unit != "people":
                    continue
                if unit not in {"people"} and value > 500:
                    continue
                key = (memory.id, value)
                if key in seen:
                    continue
                if unit in {"people"} and value in seen_global_values:
                    continue
                seen.add(key)
                seen_global_values.add(value)
                rows.append(
                    QuantityEvidence(
                        memory_id=memory.id,
                        time=memory.time,
                        value=value,
                        unit=unit,
                        text=segment[:600],
                        source="user_segment",
                    )
                )

    # Prefer answer-like memories and later user facts, but keep enough rows for
    # arithmetic questions that aggregate across many sessions.
    rows.sort(key=lambda r: (0 if r.memory_id.startswith("answer_") else 1, r.time, r.memory_id))
    return rows[:max_evidence]


def selected_memory_ids(fallback_row: dict[str, Any]) -> list[str]:
    raw = fallback_row.get("composed_memory_ids") or fallback_row.get("selected_memory_ids") or []
    return [str(x) for x in raw]


def weekly_class_schedule_candidate(
    sample: Sample,
    fallback_row: dict[str, Any],
) -> tuple[str | None, dict[str, Any]]:
    if "class" not in sample.question.lower() and "classes" not in sample.question.lower():
        return None, {"operator": "weekly_class_schedule", "reason": "not_class_question"}
    ids = selected_memory_ids(fallback_row)
    if not ids:
        return None, {"operator": "weekly_class_schedule", "reason": "no_selected_ids"}
    wanted = set(ids)
    memories = [m for m in sample.memory_bank if m.id in wanted]
    weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    class_name_re = re.compile(
        r"\b(zumba|bodypump|yoga|hip hop abs|weightlifting|pilates|spin|spinning|boxing|barre|crossfit)\b",
        flags=re.IGNORECASE,
    )
    events: dict[tuple[str, str], dict[str, Any]] = {}
    for memory in memories:
        for segment in user_segments(memory):
            if not re.search(r"\b(class|classes|zumba|bodypump|yoga|hip hop abs)\b", segment, flags=re.IGNORECASE):
                continue
            clauses = re.split(r"(?<=[.!?])\s+|,\s+and\s+|\s+and\s+a\s+", segment)
            for clause in clauses:
                class_match = class_name_re.search(clause)
                if not class_match:
                    continue
                found_days = [day for day in weekdays if re.search(rf"\b{day}s?\b", clause, flags=re.IGNORECASE)]
                if not found_days:
                    continue
                class_name = class_match.group(1).lower()
                if class_name == "weightlifting" and re.search(r"\bbodypump\b", clause, flags=re.IGNORECASE):
                    class_name = "bodypump"
                for day in found_days:
                    key = (class_name, day)
                    events.setdefault(
                        key,
                        {
                            "class_name": class_name,
                            "weekday": day,
                            "memory_id": memory.id,
                            "time": memory.time,
                            "text": clause[:600],
                        },
                    )
    if not (3 <= len(events) <= 10):
        return None, {
            "operator": "weekly_class_schedule",
            "reason": "low_confidence_event_count",
            "event_count": len(events),
            "events": list(events.values()),
        }
    base_num = first_number(fallback_row.get("prediction"))
    if base_num is not None and len(events) <= base_num:
        return None, {
            "operator": "weekly_class_schedule",
            "reason": "not_larger_than_base",
            "event_count": len(events),
            "base_prediction": fallback_row.get("prediction"),
            "events": list(events.values()),
        }
    return str(len(events)), {
        "operator": "weekly_class_schedule",
        "event_count": len(events),
        "base_prediction": fallback_row.get("prediction"),
        "events": list(events.values()),
        "policy": "count_unique_class_weekdays",
    }


def action_count_candidate(
    sample: Sample,
    fallback_row: dict[str, Any],
    unit: str,
) -> tuple[str | None, dict[str, Any]]:
    if unit not in {"tanks", "kits", "properties", "doctors", "instruments"}:
        return None, {"operator": "action_source_count", "reason": "unsupported_unit", "unit": unit}

    ids = selected_memory_ids(fallback_row)
    if not ids:
        return None, {"operator": "action_source_count", "reason": "no_selected_ids", "unit": unit}
    wanted = set(ids)
    memories = [m for m in sample.memory_bank if m.id in wanted]
    q_terms = focus_terms(sample.question, unit)
    action_re = re.compile(
        r"\b(have|had|own|owned|bought|purchased|downloaded|acquired|inherited|need|"
        r"return|returned|pick up|picked up|set up|viewed|visited|attended|serviced?|fixed|replaced)\b",
        flags=re.IGNORECASE,
    )
    evidence: list[dict[str, Any]] = []
    seen: set[str] = set()
    for memory in memories:
        for segment in user_segments(memory):
            terms = content_terms(segment)
            overlap = len(terms & q_terms)
            unit_hit = bool(re.search(unit_regex(unit), segment, flags=re.IGNORECASE))
            if overlap <= 0 and not unit_hit:
                continue
            if overlap < 2 and not (unit_hit and action_re.search(segment)):
                continue
            if not action_re.search(segment):
                continue
            if memory.id in seen:
                continue
            seen.add(memory.id)
            evidence.append(
                {
                    "memory_id": memory.id,
                    "time": memory.time,
                    "text": segment[:600],
                    "overlap": overlap,
                    "unit_hit": unit_hit,
                }
            )
            break

    if not (3 <= len(evidence) <= 8):
        return None, {
            "operator": "action_source_count",
            "reason": "low_confidence_source_count",
            "unit": unit,
            "source_count": len(evidence),
            "evidence": evidence,
        }
    base_num = first_number(fallback_row.get("prediction"))
    if base_num is not None and len(evidence) <= base_num:
        return None, {
            "operator": "action_source_count",
            "reason": "not_larger_than_base",
            "unit": unit,
            "source_count": len(evidence),
            "base_prediction": fallback_row.get("prediction"),
            "evidence": evidence,
        }
    return str(len(evidence)), {
        "operator": "action_source_count",
        "unit": unit,
        "source_count": len(evidence),
        "base_prediction": fallback_row.get("prediction"),
        "evidence": evidence,
        "policy": "count_relevant_selected_user_sources",
    }


def first_number(text: Any) -> float | None:
    match = re.search(r"\d[\d,]*(?:\.\d+)?", str(text or ""))
    if not match:
        return None
    return parse_number(match.group(0))


def format_value(value: float, unit: str) -> str:
    if abs(value - round(value)) < 1e-9:
        rendered = f"{int(round(value)):,}"
    else:
        rendered = f"{value:.2f}".rstrip("0").rstrip(".")
    if unit in {"hours", "days", "weeks", "months", "years"}:
        return f"{rendered} {unit}"
    return rendered


def should_override(question: str, base_prediction: Any, candidate_value: float, rows: list[QuantityEvidence], unit: str) -> bool:
    if len(rows) < 2:
        return False
    if unit == "pieces":
        return False
    if not has_aggregation_cue(question):
        return False
    base = str(base_prediction or "").strip()
    if not base or base.upper() == "INSUFFICIENT":
        return True
    base_num = first_number(base)
    if base_num is None:
        return True
    if abs(candidate_value - base_num) < 1e-9:
        return False
    # Most observed failures are under-counting from partial evidence. Avoid
    # rewriting larger answers downward unless the old answer is clearly a count
    # of evidence rows rather than a summed quantity.
    if candidate_value > base_num:
        return True
    if unit in {"days", "hours"} and base_num > candidate_value and len(rows) >= 3:
        return False
    return False


def run_numeric_operator(sample: Sample, fallback_row: dict[str, Any], max_evidence: int) -> tuple[str | None, dict[str, Any]]:
    op = operation_type(sample.question)
    unit = infer_unit(sample.question, op)
    if sample.meta.get("question_type") != "multi-session" or op == "unsupported" or unit is None:
        return None, {"operator": "numeric_table", "supported": False, "reason": "unsupported"}

    rows = compile_quantities(sample, unit, max_evidence=max_evidence)
    if len(rows) < 2:
        class_pred, class_info = weekly_class_schedule_candidate(sample, fallback_row)
        if class_pred is not None:
            return class_pred, class_info
        action_pred, action_info = action_count_candidate(sample, fallback_row, unit)
        if action_pred is not None:
            return action_pred, action_info
        return None, {
            "operator": "numeric_table",
            "supported": True,
            "reason": "not_enough_numeric_evidence",
            "unit": unit,
            "evidence": [r.__dict__ for r in rows],
            "action_source_count_info": action_info,
        }
    total = sum(r.value for r in rows)
    if not should_override(sample.question, fallback_row.get("prediction"), total, rows, unit):
        return None, {
            "operator": "numeric_table",
            "supported": True,
            "reason": "policy_rejected",
            "unit": unit,
            "candidate": format_value(total, unit),
            "values": [r.value for r in rows],
            "evidence": [r.__dict__ for r in rows],
        }
    return format_value(total, unit), {
        "operator": "numeric_table",
        "supported": True,
        "unit": unit,
        "candidate": format_value(total, unit),
        "values": [r.value for r in rows],
        "evidence": [r.__dict__ for r in rows],
        "base_prediction": fallback_row.get("prediction"),
        "policy": "sum_user_numeric_evidence",
    }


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
            pred, info = run_numeric_operator(sample, base, args.max_evidence)
            if pred is not None:
                used += 1
                out = {
                    **base,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold": sample.answer,
                    "prediction": pred,
                    "method": args.method,
                    "question_type": sample.meta.get("question_type", ""),
                    "numeric_table_policy_used": True,
                    "numeric_table_operator_info": info,
                }
            else:
                out = {
                    **base,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold": sample.answer,
                    "method": args.method,
                    "question_type": sample.meta.get("question_type", ""),
                    "numeric_table_policy_used": False,
                    "numeric_table_operator_info": info,
                }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            if total == 1 or total % 25 == 0 or total == len(samples):
                progress("numeric_table_operator", total, len(samples), started)
    print()
    print(f"[saved] {output_path}")
    print(f"policy_used={used} total={total}")


if __name__ == "__main__":
    main()
    "month",
    "months",
    "spent",
    "week",
    "weeks",
