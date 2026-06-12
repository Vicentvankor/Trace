from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate temporal physical readout by decoder-risk evidence.")
    parser.add_argument("--base_predictions", required=True)
    parser.add_argument("--candidate_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--method", default="trace_rd_physical_temporal_policy")
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[str(row["qid"])] = row
    return out


def numeric_values(text: str) -> list[float]:
    values: list[float] = []
    for raw in re.findall(r"(?<![a-z0-9])[-+]?\d+(?:\.\d+)?(?![a-z0-9])", str(text).lower()):
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def has_positive_temporal_value(text: str) -> bool:
    t = str(text).lower()
    if not re.search(r"\b(days?|weeks?|months?|years?|hours?|minutes?)\b", t):
        return False
    return any(value > 0 for value in numeric_values(t))


def high_risk_fallback(text: str) -> bool:
    t = " ".join(str(text).lower().split())
    if not t:
        return True
    if re.search(r"\b(insufficient|not enough|unknown|cannot determine|can't determine|no evidence)\b", t):
        return True
    if re.fullmatch(r"0(?:\.0)?(?:\s+(?:days?|weeks?|months?|years?|hours?|minutes?))?", t):
        return True
    if t in {"today", "yesterday", "tomorrow"}:
        return True
    # A duration/relative question with no numeric readout is usually a decoder
    # failure; allow the typed code to answer it.
    if not numeric_values(t):
        return True
    return False


def accept_candidate(base: dict[str, Any], candidate: dict[str, Any]) -> tuple[bool, str]:
    if not candidate.get("comparator_used"):
        return False, "candidate_not_used"
    relation = str(candidate.get("comparator_relation") or "")
    base_answer = str(base.get("prediction", ""))
    candidate_answer = str(candidate.get("prediction", ""))

    if relation == "ordering":
        return True, "ordering_executable"

    if relation.startswith("relative_") or relation.startswith("duration_"):
        if has_positive_temporal_value(base_answer) and not high_risk_fallback(base_answer):
            return False, "fallback_has_plausible_temporal_value"
        if not numeric_values(candidate_answer):
            return False, "candidate_has_no_numeric_value"
        return True, "fallback_high_risk_numeric_temporal"

    return False, "relation_not_enabled"


def main() -> None:
    args = parse_args()
    base_rows = load_jsonl_map(Path(args.base_predictions))
    candidate_rows = load_jsonl_map(Path(args.candidate_predictions))

    out_rows: list[dict[str, Any]] = []
    used = 0
    reasons: dict[str, int] = {}
    for qid, base in base_rows.items():
        candidate = candidate_rows.get(qid, {})
        accept, reason = accept_candidate(base, candidate)
        reasons[reason] = reasons.get(reason, 0) + 1
        if accept:
            row = dict(candidate)
            row["temporal_physical_policy_used"] = True
            row["temporal_physical_policy_reason"] = reason
            used += 1
        else:
            row = dict(base)
            row["temporal_physical_policy_used"] = False
            row["temporal_physical_policy_reason"] = reason
            for key in [
                "comparator_prediction",
                "comparator_used",
                "comparator_relation",
                "comparator_slots",
                "comparator_slot_a_date",
                "comparator_slot_b_date",
                "comparator_slot_a_fact",
                "comparator_slot_b_fact",
            ]:
                if key in candidate:
                    row[key] = candidate[key]
        row["method"] = args.method
        out_rows.append(row)

    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {out}")
    print(f"policy_used={used} total={len(out_rows)} reasons={reasons}")


if __name__ == "__main__":
    main()
