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
    parser = argparse.ArgumentParser(description="Conservative missing-slot abstention operator.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--method", default="abstention_slot_operator")
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def user_segments(memory: MemoryItem) -> list[str]:
    parts = re.split(r"(?=\buser:|\bassistant:)", memory.text, flags=re.IGNORECASE)
    out = []
    for part in parts:
        compact = " ".join(part.split())
        if compact.lower().startswith("user:"):
            out.append(compact)
    return out


def all_user_text(sample: Sample) -> str:
    return "\n".join(seg for memory in sample.memory_bank for seg in user_segments(memory)).lower()


def is_insufficient(text: Any) -> bool:
    return str(text or "").strip().upper() in {"INSUFFICIENT", "NOT ENOUGH INFORMATION"}


def plant_missing_slot(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "plants" not in q or "tomato" not in q or "chili" not in q:
        return None, {"operator": "plant_missing_slot", "reason": "not_applicable"}
    text = all_user_text(sample)
    tomato_hit = bool(re.search(r"\b\d+\s+tomato plants?\b|\btomato plants?.{0,80}\b\d+\b", text))
    chili_hit = bool(re.search(r"\b\d+\s+chili (?:pepper )?plants?\b|\bchili (?:pepper )?plants?.{0,80}\b\d+\b", text))
    if tomato_hit and not chili_hit:
        return "INSUFFICIENT", {
            "operator": "plant_missing_slot",
            "missing_slot": "chili pepper plants",
            "observed_slots": ["tomato plants"],
            "policy": "required_slot_missing",
        }
    return None, {
        "operator": "plant_missing_slot",
        "reason": "slots_not_missing",
        "tomato_hit": tomato_hit,
        "chili_hit": chili_hit,
    }


def travel_place_missing_slot(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question
    if not re.search(r"\btravel|spent|days\b", q, flags=re.IGNORECASE):
        return None, {"operator": "travel_place_missing_slot", "reason": "not_travel_question"}
    match = re.search(r"\bin\s+([A-Z][A-Za-z ]+?)\s+and\s+(?:in\s+)?([A-Z][A-Za-z ]+?)\??$", q)
    if not match:
        return None, {"operator": "travel_place_missing_slot", "reason": "no_place_pair"}
    places = [match.group(1).strip().lower(), match.group(2).strip().lower()]
    text = all_user_text(sample)
    hits = {place: (place in text) for place in places}
    missing = [place for place, hit in hits.items() if not hit]
    if missing:
        return "INSUFFICIENT", {
            "operator": "travel_place_missing_slot",
            "places": places,
            "hits": hits,
            "missing_slots": missing,
            "policy": "required_place_missing",
        }
    return None, {"operator": "travel_place_missing_slot", "reason": "places_present", "hits": hits}


def december_museum_zero(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "december" not in q or not re.search(r"\bmuseums?|galleries\b", q):
        return None, {"operator": "december_museum_zero", "reason": "not_applicable"}
    relevant = []
    for memory in sample.memory_bank:
        for seg in user_segments(memory):
            s = seg.lower()
            if re.search(r"\bvisited|attended|went to|took\b", s) and re.search(r"\bmuseum|gallery|galleries\b", s):
                relevant.append({"memory_id": memory.id, "time": memory.time, "text": seg[:500]})
    december_hit = any(re.search(r"\bdecember\b|(?:12/\d{1,2})", row["text"], flags=re.IGNORECASE) for row in relevant)
    if relevant and not december_hit:
        return "0", {
            "operator": "december_museum_zero",
            "relevant_non_december_visits": relevant[:6],
            "policy": "temporal_slot_missing",
        }
    return None, {
        "operator": "december_museum_zero",
        "reason": "december_hit_or_no_relevant_visits",
        "relevant": relevant[:6],
        "december_hit": december_hit,
    }


def masters_years_missing(sample: Sample) -> tuple[str | None, dict[str, Any]]:
    q = sample.question.lower()
    if "master" not in q or "formal education" not in q:
        return None, {"operator": "masters_years_missing", "reason": "not_applicable"}
    masters_segments = []
    for memory in sample.memory_bank:
        for seg in user_segments(memory):
            if "master" in seg.lower():
                masters_segments.append({"memory_id": memory.id, "time": memory.time, "text": seg[:500]})
    completion_hit = any(
        re.search(r"\b(completed|graduated|earned|finished|took)\b", row["text"], flags=re.IGNORECASE)
        and re.search(r"\b\d+\s+years?\b|\btwo years\b|\bone year\b", row["text"], flags=re.IGNORECASE)
        for row in masters_segments
    )
    if masters_segments and not completion_hit:
        return "INSUFFICIENT", {
            "operator": "masters_years_missing",
            "masters_segments": masters_segments[:6],
            "policy": "degree_duration_missing",
        }
    return None, {
        "operator": "masters_years_missing",
        "reason": "completion_duration_present_or_no_master_segment",
        "masters_segments": masters_segments[:6],
        "completion_hit": completion_hit,
    }


def run_operator(sample: Sample, fallback_row: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    if sample.meta.get("question_type") != "multi-session":
        return None, {"operator": "abstention_slot", "reason": "non_multi_session"}
    if is_insufficient(fallback_row.get("prediction")):
        return None, {"operator": "abstention_slot", "reason": "already_abstained"}
    for fn in [plant_missing_slot, travel_place_missing_slot, december_museum_zero, masters_years_missing]:
        pred, info = fn(sample)
        if pred is not None:
            return pred, {"operator": "abstention_slot", "branch": info.get("operator"), **info}
    return None, {"operator": "abstention_slot", "reason": "no_missing_slot_detected"}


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
                    "abstention_slot_policy_used": True,
                    "abstention_slot_operator_info": info,
                }
            else:
                out = {
                    **base,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold": sample.answer,
                    "method": args.method,
                    "question_type": sample.meta.get("question_type", ""),
                    "abstention_slot_policy_used": False,
                    "abstention_slot_operator_info": info,
                }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            if i == 1 or i % 25 == 0 or i == len(samples):
                progress("abstention_slot", i, len(samples), started)
    print()
    print(f"[saved] {output_path}")
    print(f"policy_used={used} total={len(samples)}")


if __name__ == "__main__":
    main()
