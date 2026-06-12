#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def operation_type(question: str) -> str:
    q = str(question).lower()
    if re.search(r"\b(which|what)\b", q) and re.search(
        r"\b(most|largest|highest|least|lowest|smallest)\b", q
    ):
        return "argmax"
    if re.search(r"\bhow much\b|\btotal amount\b|\btotal money\b|\bdifference in price\b|\bhow much more\b", q) and re.search(
        r"\b(money|spent|paid|cost|price|earned|raised|donated|dollars?|\$|pay)\b", q
    ):
        return "money"
    if re.search(r"\bhow many\b|\bnumber of\b|\btotal number\b", q):
        if re.search(r"\b(days?|hours?|weeks?|months?|years?)\b", q):
            return "duration_or_count"
        return "count"
    if re.search(r"\bhow long\b|\bdays?\b|\bweeks?\b|\bmonths?\b|\byears?\b|\bhours?\b", q):
        return "duration_or_quantity"
    if re.search(r"\bwhen\b|\bwhat date\b|\bdate\b|\bwhat time\b", q):
        return "date_time"
    if re.search(r"\blist\b|\bwhat are\b|\bwhich\b", q):
        return "list_select"
    return "other"


def normalized(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def load_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output_jsonl", required=True, type=Path)
    parser.add_argument("--operations", nargs="+", required=True)
    parser.add_argument("--question_regex", default="")
    parser.add_argument("--base_predictions", type=Path, default=None)
    parser.add_argument("--drop_same_as_base", action="store_true")
    parser.add_argument("--method", default="")
    args = parser.parse_args()

    ops = set(args.operations)
    base = load_map(args.base_predictions) if args.base_predictions else {}
    kept = 0
    total = 0
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions.open("r", encoding="utf-8") as fin, args.output_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            if args.question_regex and not re.search(args.question_regex, str(row.get("question", "")), flags=re.IGNORECASE):
                continue
            op = operation_type(str(row.get("question", "")))
            if op not in ops:
                continue
            qid = str(row.get("qid"))
            if args.drop_same_as_base and qid in base:
                if normalized(row.get("prediction")) == normalized(base[qid].get("prediction")):
                    continue
            out = dict(row)
            out["operation_filter"] = op
            if args.method:
                out["method"] = args.method
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            kept += 1
    print(f"[saved] {args.output_jsonl} kept={kept} total={total} operations={','.join(sorted(ops))}")


if __name__ == "__main__":
    main()
