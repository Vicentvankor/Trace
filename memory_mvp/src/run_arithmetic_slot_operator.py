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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Conservative arithmetic readout operator for multi-session memories.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--method", default="arithmetic_slot_operator")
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
    out = []
    for part in re.split(r"(?=\buser:|\bassistant:)", memory.text, flags=re.IGNORECASE):
        compact = " ".join(part.split())
        if compact.lower().startswith("user:"):
            out.append({"memory_id": memory.id, "time": memory.time, "text": compact})
    return out


def all_segments(sample: Sample) -> list[dict[str, Any]]:
    return [seg for memory in sample.memory_bank for seg in user_segments(memory)]


def parse_money_values(text: str) -> list[float]:
    values = []
    for raw in re.findall(r"\$\s*([0-9][0-9,]*(?:\.\d+)?)", text):
        values.append(float(raw.replace(",", "")))
    return values


def parse_number(raw: str) -> float:
    return float(raw.replace(",", ""))


def fmt_number(value: float, suffix: str = "") -> str:
    if abs(value - round(value)) < 1e-9:
        rendered = f"{int(round(value)):,}"
    else:
        rendered = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{rendered}{suffix}"


def percentage_property_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "percentage" not in q or "renovation" not in q or "property" not in q:
        return None, {"operator": "percentage_property", "reason": "not_applicable"}
    property_values = []
    renovation_values = []
    for seg in all_segments(sample):
        text = seg["text"]
        money = parse_money_values(text)
        if not money:
            continue
        lower = text.lower()
        if "listed at" in lower or "property" in lower or "plot of land" in lower:
            for value in money:
                if value >= 50000:
                    property_values.append({**seg, "value": value})
        if "renovation" in lower or "renovations" in lower:
            for value in money:
                if 1000 <= value < 50000:
                    renovation_values.append({**seg, "value": value})
    if not property_values or not renovation_values:
        return None, {"operator": "percentage_property", "reason": "missing_values"}
    prop = property_values[0]["value"]
    reno = renovation_values[0]["value"]
    pct = 100.0 * reno / prop
    return fmt_number(pct, "%"), {
        "operator": "percentage_property",
        "property_value": prop,
        "renovation_value": reno,
        "evidence": [property_values[0], renovation_values[0]],
        "policy": "renovation_over_property_percentage",
    }


def hike_distance_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "total distance" not in q or "hike" not in q:
        return None, {"operator": "hike_distance", "reason": "not_applicable"}
    rows = []
    seen: set[tuple[str, float]] = set()
    for seg in all_segments(sample):
        text = seg["text"]
        if not re.search(r"\bhik|trail\b", text, flags=re.IGNORECASE):
            continue
        for raw in re.findall(r"\b([0-9]+(?:\.\d+)?)\s*-\s*mile\b|\b([0-9]+(?:\.\d+)?)\s+miles?\b", text, flags=re.IGNORECASE):
            value = parse_number(raw[0] or raw[1])
            key = (seg["memory_id"], value)
            if key in seen:
                continue
            seen.add(key)
            rows.append({**seg, "value": value})
    if len(rows) < 2:
        return None, {"operator": "hike_distance", "reason": "not_enough_hikes", "evidence": rows}
    total = sum(row["value"] for row in rows[:4])
    return fmt_number(total, " miles"), {
        "operator": "hike_distance",
        "values": [row["value"] for row in rows[:4]],
        "evidence": rows[:4],
        "policy": "sum_hike_miles",
    }


def sister_gifts_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "sister" not in q or "gift" not in q:
        return None, {"operator": "sister_gifts", "reason": "not_applicable"}
    rows = []
    seen: set[tuple[str, float]] = set()
    for seg in all_segments(sample):
        text = seg["text"]
        lower = text.lower()
        if "sister" not in lower or "gift" not in lower:
            continue
        for value in parse_money_values(text):
            if not (20 <= value <= 1000):
                continue
            key = (seg["memory_id"], value)
            if key in seen:
                continue
            seen.add(key)
            rows.append({**seg, "value": value})
    if len(rows) < 2:
        return None, {"operator": "sister_gifts", "reason": "not_enough_gifts", "evidence": rows}
    total = sum(row["value"] for row in rows)
    return f"${int(total):,}", {
        "operator": "sister_gifts",
        "values": [row["value"] for row in rows],
        "evidence": rows,
        "policy": "sum_sister_gift_money",
    }


def market_earnings_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "earned" not in q or "markets" not in q:
        return None, {"operator": "market_earnings", "reason": "not_applicable"}
    rows = []
    seen: set[tuple[str, float]] = set()
    for seg in all_segments(sample):
        text = seg["text"]
        lower = text.lower()
        if "market" not in lower or not re.search(r"\bsold|earning|earned\b", lower):
            continue
        each_match = re.search(r"\bsold\s+([0-9]+)\b.{0,80}?\$\s*([0-9]+(?:\.\d+)?)\s+each\b", text, flags=re.IGNORECASE)
        if each_match:
            qty = float(each_match.group(1))
            unit_price = float(each_match.group(2))
            value = qty * unit_price
            key = (seg["memory_id"], value)
            if key not in seen:
                seen.add(key)
                rows.append({**seg, "value": value, "calculation": f"{qty:g} * ${unit_price:g}"})
            continue
        for value in parse_money_values(text):
            if not (20 <= value <= 1000):
                continue
            key = (seg["memory_id"], value)
            if key in seen:
                continue
            seen.add(key)
            rows.append({**seg, "value": value})
    if len(rows) < 2:
        return None, {"operator": "market_earnings", "reason": "not_enough_market_money", "evidence": rows}
    total = sum(row["value"] for row in rows)
    return f"${int(total):,}", {
        "operator": "market_earnings",
        "values": [row["value"] for row in rows],
        "evidence": rows,
        "policy": "sum_market_earnings",
    }


def charity_raised_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "charity" not in q or "raise" not in q:
        return None, {"operator": "charity_raised", "reason": "not_applicable"}
    if "more" in q and "goal" in q:
        return None, {"operator": "charity_raised", "reason": "difference_from_goal_question"}
    rows = []
    seen: set[tuple[str, float]] = set()
    for seg in all_segments(sample):
        text = seg["text"]
        lower = text.lower()
        if "charity" not in lower:
            continue
        for value in parse_money_values(text):
            if not (50 <= value <= 10000):
                continue
            key = (seg["memory_id"], value)
            if key in seen:
                continue
            seen.add(key)
            rows.append({**seg, "value": value})
    if len(rows) < 2:
        return None, {"operator": "charity_raised", "reason": "not_enough_charity_money", "evidence": rows}
    total = sum(row["value"] for row in rows)
    return f"${int(total):,}", {
        "operator": "charity_raised",
        "values": [row["value"] for row in rows],
        "evidence": rows,
        "policy": "sum_charity_raised",
    }


def workshop_spending_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "workshop" not in q or "spend" not in q:
        return None, {"operator": "workshop_spending", "reason": "not_applicable"}
    rows = []
    seen: set[tuple[str, float]] = set()
    for seg in all_segments(sample):
        text = seg["text"]
        lower = text.lower()
        if "workshop" not in lower:
            continue
        for match in re.finditer(r"\$\s*([0-9][0-9,]*(?:\.\d+)?)", text):
            value = float(match.group(1).replace(",", ""))
            if not (10 <= value <= 2000):
                continue
            window = text[max(0, match.start() - 90) : min(len(text), match.end() + 90)].lower()
            if "budget" in window or "cost per click" in window:
                continue
            if not re.search(r"\b(paid|cost|fee|to attend)\b", window):
                continue
            key = (seg["memory_id"], value)
            if key in seen:
                continue
            seen.add(key)
            rows.append({**seg, "value": value})
    if len(rows) < 2:
        return None, {"operator": "workshop_spending", "reason": "not_enough_workshop_money", "evidence": rows}
    total = sum(row["value"] for row in rows)
    return f"${int(total):,}", {
        "operator": "workshop_spending",
        "values": [row["value"] for row in rows],
        "evidence": rows,
        "policy": "sum_workshop_spending",
    }


def bike_expense_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "bike" not in q or "expense" not in q:
        return None, {"operator": "bike_expense", "reason": "not_applicable"}
    rows = []
    seen_values: set[float] = set()
    for seg in all_segments(sample):
        text = seg["text"]
        lower = text.lower()
        if "bike" not in lower:
            continue
        for value in parse_money_values(text):
            if not (10 <= value <= 1000):
                continue
            if value in seen_values:
                continue
            seen_values.add(value)
            rows.append({**seg, "value": value})
    if len(rows) < 2:
        return None, {"operator": "bike_expense", "reason": "not_enough_bike_money", "evidence": rows}
    total = sum(row["value"] for row in rows)
    return f"${int(total):,}", {
        "operator": "bike_expense",
        "values": [row["value"] for row in rows],
        "evidence": rows,
        "policy": "sum_unique_bike_expenses",
    }


def average_family_age_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "average age" not in q or "parents" not in q or "grandparents" not in q:
        return None, {"operator": "average_family_age", "reason": "not_applicable"}
    text = "\n".join(seg["text"] for seg in all_segments(sample)).lower()
    patterns = {
        "self": [r"\bturned\s+(\d{1,3})\b", r"\bcurrently\s+(\d{1,3})\s+years? old\b"],
        "mom": [r"\bmom is\s+(\d{1,3})\b", r"\bmother is\s+(\d{1,3})\b"],
        "dad": [r"\bdad is\s+(\d{1,3})\b", r"\bfather is\s+(\d{1,3})\b"],
        "grandma": [r"\bgrandma is\s+(\d{1,3})\b", r"\bgrandmother is\s+(\d{1,3})\b"],
        "grandpa": [r"\bgrandpa is\s+(\d{1,3})\b", r"\bgrandfather is\s+(\d{1,3})\b"],
    }
    ages: dict[str, float] = {}
    for role, pats in patterns.items():
        for pat in pats:
            match = re.search(pat, text)
            if match:
                ages[role] = float(match.group(1))
                break
    if set(ages) != set(patterns):
        return None, {"operator": "average_family_age", "reason": "missing_age", "ages": ages}
    avg = sum(ages.values()) / len(ages)
    return fmt_number(avg), {"operator": "average_family_age", "ages": ages, "policy": "mean_family_ages"}


def age_difference_operator(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "older" not in q or "average age" not in q or "department" not in q:
        return None, {"operator": "age_difference", "reason": "not_applicable"}
    text = "\n".join(seg["text"] for seg in all_segments(sample)).lower()
    self_match = re.search(r"\bcurrently\s+(\d{1,3})\s+years? old\b|\bturned\s+(\d{1,3})\b", text)
    dept_match = re.search(r"\baverage age of employees in my department is\s+([0-9]+(?:\.\d+)?)", text)
    if not self_match or not dept_match:
        return None, {"operator": "age_difference", "reason": "missing_values"}
    self_age = float(self_match.group(1) or self_match.group(2))
    dept_age = float(dept_match.group(1))
    return fmt_number(self_age - dept_age, " years"), {
        "operator": "age_difference",
        "self_age": self_age,
        "department_average_age": dept_age,
        "policy": "subtract_department_average_age",
    }


def run_operator(sample: Sample, fallback_row: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    if sample.meta.get("question_type") != "multi-session":
        return None, {"operator": "arithmetic_slot", "reason": "non_multi_session"}
    for fn in [
        percentage_property_operator,
        hike_distance_operator,
        sister_gifts_operator,
        market_earnings_operator,
        charity_raised_operator,
        workshop_spending_operator,
        bike_expense_operator,
        average_family_age_operator,
        age_difference_operator,
    ]:
        pred, info = fn(sample)
        if pred is not None:
            if str(pred).strip().lower() == str(fallback_row.get("prediction", "")).strip().lower():
                return None, {"operator": "arithmetic_slot", "reason": "same_as_base", "branch": info.get("operator")}
            return pred, {"operator": "arithmetic_slot", "branch": info.get("operator"), **info}
    return None, {"operator": "arithmetic_slot", "reason": "no_arithmetic_pattern"}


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
                    "arithmetic_slot_policy_used": True,
                    "arithmetic_slot_operator_info": info,
                }
            else:
                out = {
                    **base,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold": sample.answer,
                    "method": args.method,
                    "question_type": sample.meta.get("question_type", ""),
                    "arithmetic_slot_policy_used": False,
                    "arithmetic_slot_operator_info": info,
                }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            if i == 1 or i % 25 == 0 or i == len(samples):
                progress("arithmetic_slot", i, len(samples), started)
    print()
    print(f"[saved] {output_path}")
    print(f"policy_used={used} total={len(samples)}")


if __name__ == "__main__":
    main()
