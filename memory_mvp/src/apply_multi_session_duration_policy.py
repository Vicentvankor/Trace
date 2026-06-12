from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply gating policy to multi-session duration operator outputs.")
    parser.add_argument("--operator_predictions", required=True, type=Path)
    parser.add_argument("--fallback_predictions", required=True, type=Path)
    parser.add_argument("--output_jsonl", required=True, type=Path)
    parser.add_argument(
        "--policy",
        default="high_confidence",
        choices=["conservative", "high_confidence"],
    )
    parser.add_argument(
        "--only_used",
        action="store_true",
        help="Write only rows where the duration policy is used. Useful as a merge override file.",
    )
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def first_number(text: Any) -> float | None:
    match = re.search(r"\d+(?:\.\d+)?", str(text or ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def normalized(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def candidate_prediction(row: dict[str, Any]) -> str:
    info = row.get("duration_operator_info") or {}
    if isinstance(info, dict):
        return str(info.get("candidate_prediction") or "").strip()
    return ""


def should_use_conservative(row: dict[str, Any], fallback: dict[str, Any] | None) -> bool:
    pred = candidate_prediction(row)
    if not pred:
        return False
    base = "" if not fallback else str(fallback.get("prediction", ""))
    if not base or base.strip().upper() == "INSUFFICIENT":
        return True
    base_num = first_number(base)
    pred_num = first_number(pred)
    return base_num is not None and pred_num is not None and base_num <= 1 and pred_num > base_num


def should_use_high_confidence(row: dict[str, Any], fallback: dict[str, Any] | None) -> bool:
    pred = candidate_prediction(row)
    if not pred:
        return False
    info = row.get("duration_operator_info") or {}
    if not isinstance(info, dict):
        return False
    if str(info.get("confidence", "")).lower() != "high":
        return False
    evidence = info.get("evidence") or []
    if not isinstance(evidence, list) or len(evidence) < 1:
        return False
    base = "" if not fallback else str(fallback.get("prediction", ""))
    if normalized(base) == normalized(pred):
        return False
    # Do not use the operator for abstention gold-like cases unless confidence
    # is high and the fallback already attempted a numeric answer.
    if not base or base.strip().upper() == "INSUFFICIENT":
        return True
    return first_number(pred) is not None


def main() -> None:
    args = parse_args()
    fallback_by_qid = load_jsonl_map(args.fallback_predictions)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    used = 0
    with args.operator_predictions.open("r", encoding="utf-8") as fin, args.output_jsonl.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            fallback = dict(fallback_by_qid.get(str(row["qid"]), {}))
            if args.policy == "conservative":
                use_operator = should_use_conservative(row, fallback)
            else:
                use_operator = should_use_high_confidence(row, fallback)

            if use_operator:
                used += 1
                out = dict(row)
                out["prediction"] = candidate_prediction(row)
                out["duration_policy_used"] = True
                out["duration_policy"] = args.policy
                out["method"] = "multi_session_duration_policy"
            else:
                out = {
                    **fallback,
                    "qid": row["qid"],
                    "question": row.get("question"),
                    "gold": row.get("gold"),
                    "method": "multi_session_duration_policy",
                    "duration_policy_used": False,
                    "duration_policy": args.policy,
                    "duration_operator_info": row.get("duration_operator_info"),
                }
            if args.only_used and not use_operator:
                continue
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"[saved] {args.output_jsonl}")
    print(f"policy={args.policy} policy_used={used} total={total}")


if __name__ == "__main__":
    main()
