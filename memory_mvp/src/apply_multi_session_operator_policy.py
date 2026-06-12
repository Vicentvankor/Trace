from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply conservative gating to multi-session operator outputs.")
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


def money_values(text: Any) -> list[float]:
    values: list[float] = []
    for raw in re.findall(r"\$\s*([0-9][0-9,]*(?:\.\d+)?)", str(text or "")):
        try:
            values.append(float(raw.replace(",", "")))
        except ValueError:
            pass
    return values


def operator_value(row: dict[str, Any]) -> str:
    return str(row.get("prediction") or "").strip()


def fallback_value(row: dict[str, Any] | None) -> str:
    if not row:
        return ""
    return str(row.get("prediction") or "").strip()


def question_operation(question: Any) -> str:
    q = str(question or "").lower()
    if re.search(r"\b(which|what)\b.*\b(most|largest|highest|least|lowest|smallest)\b", q):
        return "argmax"
    if re.search(r"\b(how many|total number)\b\s+(?:days?|hours?|weeks?|months?|years?)\b", q):
        return "duration"
    if re.search(r"\b(how long|how many years older|how many years will)\b", q):
        return "duration"
    if re.search(r"\b(how much|total amount|total money)\b", q) and re.search(
        r"\b(money|spen[dt]|paid|cost|raised|donated|dollars?|\$)\b", q
    ):
        return "money_sum"
    if "how many" in q or "total number" in q:
        return "count"
    return "unsupported"


def should_use_count(row: dict[str, Any], fallback: dict[str, Any] | None) -> bool:
    if question_operation(row.get("question")) != "count":
        return False
    pred = operator_value(row)
    pred_num = first_number(pred)
    if pred_num is None or not (1 <= pred_num <= 20):
        return False

    info = row.get("operator_info") or {}
    mode = info.get("mode") if isinstance(info, dict) else ""
    if mode not in {"explicit_count", "distinct_sources"}:
        return False

    base = fallback_value(fallback)
    if not base or base.upper() == "INSUFFICIENT":
        return True

    base_num = first_number(base)
    if base_num is None:
        return False

    # Conservative: only recover likely under-counting. Do not rewrite already
    # plausible larger numeric answers, which may be duration or arithmetic.
    return base_num <= 1 and pred_num > base_num


def should_use_money_sum(row: dict[str, Any], fallback: dict[str, Any] | None) -> bool:
    if question_operation(row.get("question")) != "money_sum":
        return False
    pred = operator_value(row)
    pred_money = money_values(pred)
    if len(pred_money) != 1 or pred_money[0] <= 0:
        return False

    info = row.get("operator_info") or {}
    values = info.get("values") if isinstance(info, dict) else []
    if not isinstance(values, list) or len(values) < 2:
        return False

    base = fallback_value(fallback)
    if not base or base.upper() == "INSUFFICIENT":
        return True

    # Only use the money operator when the base answer failed to produce a
    # dollar answer. This avoids overwriting correct concise money answers.
    return not money_values(base)


def should_use_operator(row: dict[str, Any], fallback: dict[str, Any] | None) -> bool:
    if not row.get("operator_used"):
        return False
    question_type = str(row.get("question_type") or (fallback or {}).get("question_type") or "")
    if question_type != "multi-session":
        return False
    info = row.get("operator_info") or {}
    operator = info.get("operator") if isinstance(info, dict) else ""
    if operator == "count":
        return should_use_count(row, fallback)
    if operator == "money_sum":
        return should_use_money_sum(row, fallback)
    return False


def main() -> None:
    args = parse_args()
    fallback_by_qid = load_jsonl_map(args.fallback_predictions)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    used = 0
    by_operator: dict[str, int] = {}
    with args.operator_predictions.open("r", encoding="utf-8") as fin, args.output_jsonl.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            fallback = dict(fallback_by_qid.get(str(row["qid"]), {}))
            use_operator = should_use_operator(row, fallback)
            info = row.get("operator_info") or {}
            operator = str(info.get("operator", "unknown")) if isinstance(info, dict) else "unknown"
            if use_operator:
                used += 1
                by_operator[operator] = by_operator.get(operator, 0) + 1
                out = dict(row)
                out["multi_session_operator_policy_used"] = True
                out["method"] = "multi_session_operator_gated"
            else:
                out = {
                    **fallback,
                    "qid": row["qid"],
                    "question": row.get("question"),
                    "gold": row.get("gold"),
                    "method": "multi_session_operator_gated",
                    "multi_session_operator_policy_used": False,
                    "multi_session_operator_info": row.get("operator_info"),
                }
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"[saved] {args.output_jsonl}")
    print(f"policy_used={used} total={total} by_operator={by_operator}")


if __name__ == "__main__":
    main()
