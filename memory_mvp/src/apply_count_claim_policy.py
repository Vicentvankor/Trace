from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply conservative gating to count-claim operator outputs.")
    parser.add_argument("--operator_predictions", required=True, type=Path)
    parser.add_argument("--fallback_predictions", required=True, type=Path)
    parser.add_argument("--output_jsonl", required=True, type=Path)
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


def should_use_operator(row: dict[str, Any], fallback: dict[str, Any] | None) -> bool:
    info = row.get("count_claim_operator_info") or {}
    items = info.get("items") if isinstance(info, dict) else []
    item_count = len(items) if isinstance(items, list) else 0
    if not (1 <= item_count <= 20):
        return False

    fallback_prediction = "" if not fallback else str(fallback.get("prediction", ""))
    if not fallback_prediction or fallback_prediction.strip().upper() == "INSUFFICIENT":
        return True

    fallback_num = first_number(fallback_prediction)
    if fallback_num is None:
        return False
    return fallback_num <= 1 and item_count > fallback_num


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
            use_operator = bool(row.get("count_claim_operator_used")) and should_use_operator(row, fallback)
            if use_operator:
                used += 1
                out = dict(row)
                out["count_claim_policy_used"] = True
                out["method"] = "count_claim_operator_gated"
            else:
                out = {
                    **fallback,
                    "qid": row["qid"],
                    "question": row.get("question"),
                    "gold": row.get("gold"),
                    "method": "count_claim_operator_gated",
                    "count_claim_policy_used": False,
                    "count_claim_operator_info": row.get("count_claim_operator_info"),
                }
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"[saved] {args.output_jsonl}")
    print(f"policy_used={used} total={total}")


if __name__ == "__main__":
    main()
