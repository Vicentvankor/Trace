#!/usr/bin/env python3
"""Compose guarded path-preserving aggregation codewords over a fallback view.

The selector is no-gold: it accepts only high-precision operator branches whose
physical semantics are stable across prior diagnostics.  The paired exact audit
in this script is evaluation-only and is not used to choose rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SAFE_ARITHMETIC_BRANCHES = {
    "bike_expense",
    "market_earnings",
    "workshop_spending",
    "sister_gifts",
    "percentage_property",
    "average_family_age",
}

SAFE_NUMERIC_UNITS = {
    "courses",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay guarded path aggregation codeword selection.")
    parser.add_argument("--fallback_predictions", required=True, type=Path)
    parser.add_argument("--arithmetic_predictions", required=True, type=Path)
    parser.add_argument("--numeric_predictions", required=True, type=Path)
    parser.add_argument("--output_jsonl", required=True, type=Path)
    parser.add_argument("--summary_csv", required=True, type=Path)
    parser.add_argument("--comparison_md", required=True, type=Path)
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row["qid"])] = row
    return rows


def norm(text: Any) -> str:
    value = str(text or "").lower().strip()
    value = value.replace("$", "").replace(",", "")
    value = re.sub(r"\b(days?|miles?|hours?|years?|minutes?|weeks?|months?|courses?)\b", "", value)
    value = re.sub(r"[^a-z0-9.]+", " ", value)
    return " ".join(value.split())


def normalized_exact(prediction: Any, gold: Any) -> bool:
    pred = norm(prediction)
    target = norm(gold)
    if not pred or not target:
        return False
    if pred == target:
        return True
    try:
        return abs(float(pred) - float(target)) < 1e-9
    except ValueError:
        return False


def semantic_correct(row: dict[str, Any]) -> bool:
    return bool(float(row.get("judge_correct", 0) or 0))


def row_type(row: dict[str, Any]) -> str:
    return str(row.get("question_type") or (row.get("meta") or {}).get("question_type") or "unknown")


def row_context_tokens(row: dict[str, Any]) -> float:
    for key in ("rendered_memory_tokens", "selected_tokens", "input_tokens_est", "estimated_input_tokens"):
        value = row.get(key)
        if value in (None, ""):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def arithmetic_guard(row: dict[str, Any]) -> tuple[bool, str]:
    if not row.get("arithmetic_slot_policy_used"):
        return False, "arith_not_used"
    info = row.get("arithmetic_slot_operator_info") if isinstance(row.get("arithmetic_slot_operator_info"), dict) else {}
    branch = str(info.get("branch") or info.get("operator") or "")
    if branch not in SAFE_ARITHMETIC_BRANCHES:
        return False, f"arith_rejected:{branch or 'unknown'}"
    return True, f"arithmetic:{branch}"


def numeric_guard(row: dict[str, Any]) -> tuple[bool, str]:
    if not row.get("numeric_table_policy_used"):
        return False, "numeric_not_used"
    info = row.get("numeric_table_operator_info") if isinstance(row.get("numeric_table_operator_info"), dict) else {}
    unit = str(info.get("unit") or "")
    if unit not in SAFE_NUMERIC_UNITS:
        return False, f"numeric_rejected:{unit or 'unknown'}"
    values = info.get("values") if isinstance(info.get("values"), list) else []
    if not (2 <= len(values) <= 3):
        return False, f"numeric_rejected:{unit}:value_count"
    return True, f"numeric:{unit}"


def choose_path_codeword(
    base: dict[str, Any],
    arithmetic: dict[str, Any] | None,
    numeric: dict[str, Any] | None,
) -> tuple[dict[str, Any], str]:
    if arithmetic is not None:
        use, reason = arithmetic_guard(arithmetic)
        if use and norm(arithmetic.get("prediction")) != norm(base.get("prediction")):
            return dict(arithmetic), reason
    if numeric is not None:
        use, reason = numeric_guard(numeric)
        if use and norm(numeric.get("prediction")) != norm(base.get("prediction")):
            return dict(numeric), reason
    return dict(base), "fallback"


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    groups = ["overall"] + sorted({row_type(row) for row in rows})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group", "n", "base_semantic_accuracy", "path_exact_accuracy", "avg_ctx", "path_codeword_used"],
        )
        writer.writeheader()
        for group in groups:
            items = rows if group == "overall" else [row for row in rows if row_type(row) == group]
            if not items:
                continue
            writer.writerow(
                {
                    "group": group,
                    "n": len(items),
                    "base_semantic_accuracy": round(sum(float(row.get("base_judge_correct", 0) or 0) for row in items) / len(items), 4),
                    "path_exact_accuracy": round(sum(float(row.get("path_exact_correct", 0) or 0) for row in items) / len(items), 4),
                    "avg_ctx": round(sum(row_context_tokens(row) for row in items) / len(items), 3),
                    "path_codeword_used": sum(1 for row in items if row.get("path_aggregation_used")),
                }
            )


def main() -> None:
    args = parse_args()
    fallback = load_jsonl_map(args.fallback_predictions)
    arithmetic = load_jsonl_map(args.arithmetic_predictions)
    numeric = load_jsonl_map(args.numeric_predictions)

    rows: list[dict[str, Any]] = []
    examples: list[tuple[str, str, str, str, str, str, str]] = []
    fix = loss = tie = both_wrong = used = 0
    for qid, base in fallback.items():
        chosen, reason = choose_path_codeword(base, arithmetic.get(qid), numeric.get(qid))
        base_ok = semantic_correct(base)
        path_exact = normalized_exact(chosen.get("prediction"), chosen.get("gold"))
        used_flag = reason != "fallback"
        used += int(used_flag)
        out = dict(chosen)
        out["base_judge_correct"] = float(base.get("judge_correct", 0) or 0)
        out["path_exact_correct"] = int(path_exact)
        out["path_aggregation_used"] = used_flag
        out["path_aggregation_reason"] = reason
        out["path_aggregation_fallback_prediction"] = base.get("prediction")
        # Avoid stale semantic-judge fields from fallback/candidate rows.
        out.pop("judge_label", None)
        out.pop("judge_correct", None)
        out.pop("judge_reason", None)
        rows.append(out)
        if path_exact and not base_ok:
            fix += 1
            examples.append(("fix", qid, reason, str(out.get("question")), str(base.get("prediction")), str(out.get("prediction")), str(out.get("gold"))))
        elif base_ok and used_flag and not path_exact:
            loss += 1
            examples.append(("loss", qid, reason, str(out.get("question")), str(base.get("prediction")), str(out.get("prediction")), str(out.get("gold"))))
        elif base_ok and (not used_flag or path_exact):
            tie += 1
        else:
            both_wrong += 1

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_summary(args.summary_csv, rows)

    args.comparison_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Guarded Path Aggregation Exact Diagnostic",
        "",
        f"Fallback: `{args.fallback_predictions}`",
        f"Arithmetic candidates: `{args.arithmetic_predictions}`",
        f"Numeric candidates: `{args.numeric_predictions}`",
        "",
        "This is an exact-match diagnostic for deterministic numeric/path codewords. It is not a semantic-judge replacement.",
        "",
        f"Pairwise exact diagnostic: fixes={fix}, losses={loss}, ties={tie}, both_wrong={both_wrong}, path_codeword_used={used}",
        "",
        "| outcome | qid | reason | question | fallback | selected | gold |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in examples:
        safe = [part.replace("|", "\\|").replace("\n", " ") for part in item]
        lines.append("| " + " | ".join(safe) + " |")
    args.comparison_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_jsonl}")
    print(f"[saved] {args.summary_csv}")
    print(f"pairwise_exact fix={fix} loss={loss} tie={tie} both_wrong={both_wrong} path_codeword_used={used}")


if __name__ == "__main__":
    main()
