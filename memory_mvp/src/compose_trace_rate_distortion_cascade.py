from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compose_adaptive_task_router import classify_contract_policy_v9


JUDGE_FIELDS = {
    "judge_label",
    "judge_correct",
    "judge_reason",
    "judge_error",
    "question_type",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compose the TRACE rate-distortion cascade from two physical evidence "
            "views: a rate-distortion evidence code and an aggregation compiler."
        )
    )
    parser.add_argument("--data", required=True, help="JSONL benchmark split used for query order and routing.")
    parser.add_argument(
        "--rate_distortion_predictions",
        required=True,
        help="Prediction JSONL for the TRACE rate-distortion evidence code.",
    )
    parser.add_argument(
        "--aggregation_predictions",
        required=True,
        help="Prediction JSONL for the aggregation/multi-session evidence compiler.",
    )
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--summary_json", default="")
    parser.add_argument("--method", default="trace_rate_distortion_cascade")
    parser.add_argument(
        "--aggregation_routes",
        nargs="+",
        default=["multi-session"],
        help="Contract routes served by the aggregation compiler physical view.",
    )
    parser.add_argument(
        "--keep_judge_fields",
        action="store_true",
        help="Keep judge labels from input files. By default outputs clean predictions for re-judging.",
    )
    return parser.parse_args()


def row_key(row: dict) -> str:
    """Stable per-example key.

    LongMemEval-style processed splits can contain repeated qids across
    generated variants.  Using qid alone silently collapses those examples,
    which is unacceptable for a cascade optimizer.  The question and gold
    answer are already present in prediction rows, so the composite key is
    stable across prediction files without relying on row order.
    """

    return "\t".join(
        [
            str(row.get("qid", "")),
            str(row.get("question", "")),
            str(row.get("gold", row.get("answer", ""))),
        ]
    )


def read_jsonl_by_key(path: str | Path) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(
                    f"{path}:{line_no}: {exc.msg}",
                    exc.doc,
                    exc.pos,
                ) from exc
            qid = str(row.get("qid", ""))
            if not qid:
                raise ValueError(f"{path}:{line_no}: missing qid")
            rows[row_key(row)] = row
    return rows


def iter_data_rows(path: str | Path) -> Iterable[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(
                    f"{path}:{line_no}: {exc.msg}",
                    exc.doc,
                    exc.pos,
                ) from exc
            if not row.get("qid"):
                raise ValueError(f"{path}:{line_no}: missing qid")
            yield row


def route_for_row(row: dict) -> Tuple[str, str]:
    memory_bank = row.get("memory_bank") or row.get("memories") or []
    route_sample = {
        "question": row.get("question", ""),
        "memory_bank": [
            {"text": memory.get("text", "") if isinstance(memory, dict) else str(memory)}
            for memory in memory_bank
        ],
    }
    return classify_contract_policy_v9(route_sample)


def clean_prediction_row(row: dict, *, keep_judge_fields: bool) -> dict:
    out = dict(row)
    if not keep_judge_fields:
        for key in JUDGE_FIELDS:
            out.pop(key, None)
    return out


def main() -> None:
    args = parse_args()
    rd_rows = read_jsonl_by_key(args.rate_distortion_predictions)
    agg_rows = read_jsonl_by_key(args.aggregation_predictions)
    aggregation_routes = {str(route) for route in args.aggregation_routes}

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_json) if args.summary_json else None
    if summary_path:
        summary_path.parent.mkdir(parents=True, exist_ok=True)

    route_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    missing_counts: Counter[str] = Counter()
    n = 0

    with out_path.open("w", encoding="utf-8") as out_f:
        for data_row in iter_data_rows(args.data):
            qid = str(data_row["qid"])
            key = row_key(data_row)
            route, reason = route_for_row(data_row)
            route_counts[route] += 1
            use_aggregation = route in aggregation_routes
            source_name = "aggregation_compiler" if use_aggregation else "rate_distortion_code"
            source_rows = agg_rows if use_aggregation else rd_rows
            fallback_rows = rd_rows if use_aggregation else agg_rows

            selected = source_rows.get(key)
            if selected is None:
                missing_counts[source_name] += 1
                selected = fallback_rows.get(key)
                source_name = f"fallback_{'rate_distortion_code' if use_aggregation else 'aggregation_compiler'}"
            if selected is None:
                raise KeyError(f"qid {qid} missing from both cascade inputs")

            out = clean_prediction_row(selected, keep_judge_fields=args.keep_judge_fields)
            out["method"] = args.method
            out["trace_contract_route"] = route
            out["trace_contract_reason"] = reason
            out["trace_cascade_source"] = source_name
            out["trace_cascade_aggregation_routes"] = sorted(aggregation_routes)
            out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
            source_counts[source_name] += 1
            n += 1

    summary = {
        "n": n,
        "method": args.method,
        "data": str(args.data),
        "rate_distortion_predictions": str(args.rate_distortion_predictions),
        "aggregation_predictions": str(args.aggregation_predictions),
        "aggregation_routes": sorted(aggregation_routes),
        "route_counts": dict(sorted(route_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "missing_counts": dict(sorted(missing_counts.items())),
    }
    if summary_path:
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        "[cascade] wrote "
        f"{n} rows to {out_path}; sources={dict(source_counts)} routes={dict(route_counts)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
