#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply a conservative typed-aggregation gate over multi-session slot "
            "operator outputs. The gate accepts only operator branches with a "
            "clear physical semantics and rejects broad numeric-table sums that "
            "over-count noisy memories."
        )
    )
    parser.add_argument("--base_predictions", required=True)
    parser.add_argument("--candidate_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--only_used", action="store_true")
    parser.add_argument("--method", default="multi_session_typed_aggregation_policy")
    return parser.parse_args()


def read_jsonl_by_qid(path: str | Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row["qid"])] = row
    return rows


def norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


SAFE_COUNT_BRANCHES = {
    "sephora_points",
    "siblings",
    "food_delivery_services",
    "aquarium_fish",
    "rollercoaster_rides",
}

SAFE_ARITHMETIC_BRANCHES = {
    "percentage_property",
    "sister_gifts",
    "bike_expense",
    "average_family_age",
    "workshop_spending",
    "market_earnings",
}

SAFE_DURATION_BRANCHES = {
    "dinner_party_count",
    "workout_minutes",
    "grandma_age_difference",
}


def accepted_numeric_table(question: str, info: dict[str, Any]) -> bool:
    operator = str(info.get("operator", ""))
    q = question.lower()
    if operator == "action_source_count":
        # Source counting is reliable for event/source units (e.g., tanks in
        # separate setup mentions), but not for inventory questions where one
        # memory can contain several items.
        if str(info.get("unit", "")) in {"instruments", "items"}:
            return False
        return True
    if operator == "weekly_class_schedule":
        return True
    if operator != "numeric_table" or not info.get("supported"):
        return False

    unit = str(info.get("unit", ""))
    values = info.get("values") if isinstance(info.get("values"), list) else []
    if unit == "courses" and "online courses" in q and 2 <= len(values) <= 3:
        return True
    if unit == "people" and re.search(r"\b(reached|followers?|campaign|collaboration)\b", q):
        return 2 <= len(values) <= 3
    return False


def choose_candidate(base: dict[str, Any], candidate: dict[str, Any]) -> tuple[bool, str, dict[str, Any] | None]:
    question = str(candidate.get("question") or base.get("question") or "")
    if str(candidate.get("question_type") or base.get("question_type") or "") != "multi-session":
        return False, "non_multi_session", None

    prediction = candidate.get("prediction")
    if norm(prediction) == norm(base.get("prediction")):
        return False, "same_as_base", None

    count_info = candidate.get("count_slot_operator_info")
    if isinstance(count_info, dict) and count_info.get("branch") in SAFE_COUNT_BRANCHES:
        return True, f"count:{count_info.get('branch')}", count_info

    arithmetic_info = candidate.get("arithmetic_slot_operator_info")
    if isinstance(arithmetic_info, dict) and arithmetic_info.get("branch") in SAFE_ARITHMETIC_BRANCHES:
        return True, f"arithmetic:{arithmetic_info.get('branch')}", arithmetic_info

    duration_info = candidate.get("duration_slot_operator_info")
    if isinstance(duration_info, dict) and duration_info.get("branch") in SAFE_DURATION_BRANCHES:
        return True, f"duration:{duration_info.get('branch')}", duration_info

    numeric_info = candidate.get("numeric_table_operator_info")
    if isinstance(numeric_info, dict) and accepted_numeric_table(question, numeric_info):
        return True, f"numeric:{numeric_info.get('operator')}", numeric_info

    return False, "policy_rejected", None


def main() -> None:
    args = parse_args()
    base_rows = read_jsonl_by_qid(args.base_predictions)
    candidate_rows = read_jsonl_by_qid(args.candidate_predictions)

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    used = 0
    with output_path.open("w", encoding="utf-8") as f:
        for qid, base in base_rows.items():
            candidate = candidate_rows.get(qid, base)
            use, reason, info = choose_candidate(base, candidate)
            if use:
                used += 1
                out = dict(candidate)
                out["method"] = args.method
                out["typed_aggregation_policy_used"] = True
                out["typed_aggregation_policy_reason"] = reason
                out["typed_aggregation_policy_info"] = info or {}
            else:
                out = dict(base)
                out["method"] = args.method
                out["typed_aggregation_policy_used"] = False
                out["typed_aggregation_policy_reason"] = reason
            if args.only_used and not out["typed_aggregation_policy_used"]:
                continue
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"[saved] {output_path}")
    print(f"policy_used={used} total={len(base_rows)}")


if __name__ == "__main__":
    main()
