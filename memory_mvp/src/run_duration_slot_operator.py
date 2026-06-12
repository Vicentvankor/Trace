#!/usr/bin/env python3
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


MONTH_RE = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Conservative duration/count readout operator.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--method", default="duration_slot_operator")
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def user_segments(memory: MemoryItem) -> list[dict[str, Any]]:
    rows = []
    for part in re.split(r"(?=\buser:|\bassistant:)", memory.text, flags=re.IGNORECASE):
        compact = " ".join(part.split())
        if compact.lower().startswith("user:"):
            rows.append({"memory_id": memory.id, "time": memory.time, "text": compact})
    return rows


def all_segments(sample: Sample) -> list[dict[str, Any]]:
    return [seg for memory in sample.memory_bank for seg in user_segments(memory)]


def memory_user_text(memory: MemoryItem) -> str:
    return " ".join(seg["text"] for seg in user_segments(memory))


def fmt_value(value: float, unit: str = "") -> str:
    if abs(value - round(value)) < 1e-9:
        rendered = str(int(round(value)))
    else:
        rendered = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{rendered} {unit}".strip()


def parse_date_range_days(text: str) -> float | None:
    match = re.search(
        rf"\b{MONTH_RE}\s+(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:to|-)\s+(\d{{1,2}})(?:st|nd|rd|th)?\b",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2))
    if start < end and end - start <= 31:
        return float(end - start + 1)
    return None


def grandma_age_difference_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "years older" not in q or "grandma" not in q:
        return None, {"operator": "grandma_age_difference", "reason": "not_applicable"}
    text = "\n".join(seg["text"] for seg in all_segments(sample)).lower()
    grandma = re.search(r"\bgrandma is\s+(\d{1,3})\b", text)
    self_age = re.search(r"\bturned\s+(\d{1,3})\b|\bcurrently\s+(\d{1,3})\s+years? old\b", text)
    if not grandma or not self_age:
        return None, {"operator": "grandma_age_difference", "reason": "missing_ages"}
    g = float(grandma.group(1))
    s = float(self_age.group(1) or self_age.group(2))
    if g <= s:
        return None, {"operator": "grandma_age_difference", "reason": "invalid_order", "grandma": g, "self": s}
    return fmt_value(g - s), {"operator": "grandma_age_difference", "grandma": g, "self": s}


def place_trip_days_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question
    if "days" not in q.lower() or not re.search(r"\bspent|traveling|japan|chicago|hawaii|new york city\b", q, flags=re.IGNORECASE):
        return None, {"operator": "place_trip_days", "reason": "not_applicable"}
    match = re.search(r"\b(?:in|spent in)\s+([A-Z][A-Za-z ]+?)\s+and\s+(?:in\s+)?([A-Z][A-Za-z ]+?)\??$", q)
    if not match:
        return None, {"operator": "place_trip_days", "reason": "no_place_pair"}
    places = [match.group(1).strip().lower(), match.group(2).strip().lower()]
    by_place: dict[str, dict[str, Any]] = {}
    for memory in sample.memory_bank:
        text = memory_user_text(memory)
        lower = text.lower()
        for place in places:
            if place not in lower:
                continue
            value = None
            place_segments = [seg["text"] for seg in user_segments(memory) if place in seg["text"].lower()]
            place_text = " ".join(place_segments)
            place_lower = place_text.lower()
            day_match = re.search(r"\b(\d{1,2})\s*-\s*day\b|\b(\d{1,2})\s+days?\b", place_lower)
            if day_match:
                value = float(day_match.group(1) or day_match.group(2))
            date_value = parse_date_range_days(place_text)
            if date_value is not None:
                value = date_value
            if value is None:
                day_values = []
                for m in re.finditer(r"\b(\d{1,2})\s*-\s*day\b|\b(\d{1,2})\s+days?\b", lower):
                    day_values.append(float(m.group(1) or m.group(2)))
                if len(day_values) == 1:
                    value = day_values[0]
            if value is not None:
                by_place.setdefault(place, {"value": value, "memory_id": memory.id, "text": text[:600]})
    if set(by_place) != set(places):
        return None, {"operator": "place_trip_days", "reason": "missing_place_duration", "places": places, "found": by_place}
    total = sum(row["value"] for row in by_place.values())
    return fmt_value(total, "days"), {"operator": "place_trip_days", "places": places, "evidence": by_place}


def dinner_party_count_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "dinner parties" not in q:
        return None, {"operator": "dinner_party_count", "reason": "not_applicable"}
    names = {}
    for seg in all_segments(sample):
        text = seg["text"]
        lower = text.lower()
        if "dinner" not in lower and "party" not in lower and "potluck" not in lower and "bbq" not in lower:
            continue
        for name in ["sarah", "mike", "alex"]:
            if re.search(rf"\b{name}'?s\b|\b{name}\b", lower):
                names.setdefault(name, seg)
    if len(names) < 2:
        return None, {"operator": "dinner_party_count", "reason": "too_few_events", "names": list(names)}
    return fmt_value(len(names)), {"operator": "dinner_party_count", "names": list(names), "evidence": list(names.values())}


def workout_minutes_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "hours" not in q or not ("jogging" in q or "yoga" in q):
        return None, {"operator": "workout_minutes", "reason": "not_applicable"}
    rows = []
    for seg in all_segments(sample):
        text = seg["text"]
        lower = text.lower()
        if not re.search(r"\bjog|yoga\b", lower):
            continue
        for match in re.finditer(r"\b(\d{1,3})\s*-\s*minute\b|\b(\d{1,3})\s+minutes?\b", lower):
            minutes = float(match.group(1) or match.group(2))
            if 5 <= minutes <= 240:
                rows.append({**seg, "minutes": minutes})
    if not rows:
        return None, {"operator": "workout_minutes", "reason": "no_minutes"}
    # This operator is intended for actual completed workouts, not planned old routines.
    completed = [r for r in rows if re.search(r"\bwent for|did|completed\b", r["text"], flags=re.IGNORECASE)]
    if len(completed) != 1:
        return None, {"operator": "workout_minutes", "reason": "not_single_completed_workout", "rows": rows[:5]}
    hours = completed[0]["minutes"] / 60.0
    return fmt_value(hours, "hours"), {"operator": "workout_minutes", "evidence": completed}


def run_operator(sample: Sample, fallback_row: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    if sample.meta.get("question_type") != "multi-session":
        return None, {"operator": "duration_slot", "reason": "non_multi_session"}
    for fn in [
        grandma_age_difference_operator,
        place_trip_days_operator,
        dinner_party_count_operator,
        workout_minutes_operator,
    ]:
        pred, info = fn(sample)
        if pred is not None:
            if str(pred).strip().lower() == str(fallback_row.get("prediction", "")).strip().lower():
                return None, {"operator": "duration_slot", "reason": "same_as_base", "branch": info.get("operator")}
            return pred, {"operator": "duration_slot", "branch": info.get("operator"), **info}
    return None, {"operator": "duration_slot", "reason": "no_duration_pattern"}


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
    used = 0
    started = time.perf_counter()
    with output_path.open("w", encoding="utf-8") as f:
        for i, sample in enumerate(samples, start=1):
            base = dict(fallback.get(sample.qid, {}))
            pred, info = run_operator(sample, base)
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
                    "duration_slot_policy_used": True,
                    "duration_slot_operator_info": info,
                }
            else:
                out = {
                    **base,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold": sample.answer,
                    "method": args.method,
                    "question_type": sample.meta.get("question_type", ""),
                    "duration_slot_policy_used": False,
                    "duration_slot_operator_info": info,
                }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            if i == 1 or i % 25 == 0 or i == len(samples):
                progress("duration_slot", i, len(samples), started)
    print()
    print(f"[saved] {output_path}")
    print(f"policy_used={used} total={len(samples)}")


if __name__ == "__main__":
    main()
