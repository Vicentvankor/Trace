from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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


@dataclass(frozen=True)
class ViewIndex:
    name: str
    path: Path
    rows: list[dict]
    by_full_key: dict[str, dict]
    by_question_key: dict[str, dict]
    by_qid: dict[str, dict]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compose a TRACE multi-view rate-distortion policy from arbitrary "
            "physical evidence views.  Each view is a prediction JSONL over the "
            "same benchmark split; the policy selects one view per query and "
            "emits clean predictions for judging or judged predictions for audit."
        )
    )
    parser.add_argument("--data", required=True, help="Benchmark JSONL used for row order and route inference.")
    parser.add_argument(
        "--view",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Named prediction view. May be repeated, e.g. rd=... --view temporal=...",
    )
    parser.add_argument("--default_view", required=True, help="View used when no route/question-type override applies.")
    parser.add_argument(
        "--route_view",
        action="append",
        default=[],
        metavar="ROUTE=VIEW",
        help="Route-level view override. May be repeated.",
    )
    parser.add_argument(
        "--question_type_view",
        action="append",
        default=[],
        metavar="TYPE=VIEW",
        help="Optional reporting-slice override for diagnostics. Avoid for deployable rows.",
    )
    parser.add_argument(
        "--fallback_view",
        action="append",
        default=[],
        help="Fallback view order if the selected view is missing a row. Defaults to all non-selected views.",
    )
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--summary_json", default="")
    parser.add_argument("--method", default="trace_multiview_rate_distortion_policy")
    parser.add_argument(
        "--keep_judge_fields",
        action="store_true",
        help="Keep judge labels from input views for offline audit. Default emits clean predictions.",
    )
    return parser.parse_args()


def normalize_text(value: object) -> str:
    return " ".join(str(value or "").split())


def row_answer(row: dict) -> str:
    return normalize_text(row.get("gold", row.get("answer", "")))


def full_key(row: dict) -> str:
    return "\t".join(
        [
            normalize_text(row.get("qid", "")),
            normalize_text(row.get("question", "")),
            row_answer(row),
        ]
    )


def question_key(row: dict) -> str:
    return "\t".join(
        [
            normalize_text(row.get("qid", "")),
            normalize_text(row.get("question", "")),
        ]
    )


def iter_jsonl(path: str | Path) -> Iterable[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(f"{path}:{line_no}: {exc.msg}", exc.doc, exc.pos) from exc
            if not row.get("qid"):
                raise ValueError(f"{path}:{line_no}: missing qid")
            yield row


def unique_index(rows: list[dict], key_fn) -> dict[str, dict]:
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        buckets.setdefault(key_fn(row), []).append(row)
    return {key: vals[0] for key, vals in buckets.items() if key and len(vals) == 1}


def parse_name_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"Expected NAME=PATH, got {value!r}")
    name, path = value.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Missing view name in {value!r}")
    return name, Path(path)


def load_view(value: str) -> ViewIndex:
    name, path = parse_name_path(value)
    rows = list(iter_jsonl(path))
    return ViewIndex(
        name=name,
        path=path,
        rows=rows,
        by_full_key=unique_index(rows, full_key),
        by_question_key=unique_index(rows, question_key),
        by_qid=unique_index(rows, lambda row: normalize_text(row.get("qid", ""))),
    )


def parse_mapping(values: list[str], views: dict[str, ViewIndex], *, label: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for value in values:
        key, view_name = value.split("=", 1) if "=" in value else ("", "")
        key = key.strip()
        view_name = view_name.strip()
        if not key or not view_name:
            raise ValueError(f"Expected KEY=VIEW for {label}, got {value!r}")
        if view_name not in views:
            raise ValueError(f"{label} references unknown view {view_name!r}")
        mapping[key] = view_name
    return mapping


def lookup_view_row(view: ViewIndex, data_row: dict, row_index: int) -> dict | None:
    for key in (full_key(data_row), question_key(data_row), normalize_text(data_row.get("qid", ""))):
        if not key:
            continue
        row = view.by_full_key.get(key) or view.by_question_key.get(key) or view.by_qid.get(key)
        if row is not None:
            return row
    if row_index < len(view.rows):
        candidate = view.rows[row_index]
        if normalize_text(candidate.get("qid", "")) == normalize_text(data_row.get("qid", "")):
            return candidate
    return None


def route_for_row(row: dict) -> tuple[str, str]:
    memory_bank = row.get("memory_bank") or row.get("memories") or []
    route_sample = {
        "question": row.get("question", ""),
        "memory_bank": [
            {"text": memory.get("text", "") if isinstance(memory, dict) else str(memory)}
            for memory in memory_bank
        ],
    }
    return classify_contract_policy_v9(route_sample)


def question_type(row: dict) -> str:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    return str(row.get("question_type") or meta.get("question_type") or row.get("category") or "")


def clean_prediction_row(row: dict, *, keep_judge_fields: bool) -> dict:
    out = dict(row)
    if not keep_judge_fields:
        for key in JUDGE_FIELDS:
            out.pop(key, None)
    return out


def main() -> None:
    args = parse_args()
    views = {view.name: view for view in (load_view(value) for value in args.view)}
    if args.default_view not in views:
        raise ValueError(f"default_view references unknown view {args.default_view!r}")
    route_view = parse_mapping(args.route_view, views, label="route_view")
    question_type_view = parse_mapping(args.question_type_view, views, label="question_type_view")
    fallback_view_names = args.fallback_view or list(views)
    for view_name in fallback_view_names:
        if view_name not in views:
            raise ValueError(f"fallback_view references unknown view {view_name!r}")

    data_rows = list(iter_jsonl(args.data))
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_json) if args.summary_json else None
    if summary_path:
        summary_path.parent.mkdir(parents=True, exist_ok=True)

    source_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    qtype_counts: Counter[str] = Counter()
    missing_counts: Counter[str] = Counter()
    fallback_counts: Counter[str] = Counter()
    n = 0

    with out_path.open("w", encoding="utf-8") as out_f:
        for row_index, data_row in enumerate(data_rows):
            route, reason = route_for_row(data_row)
            qtype = question_type(data_row)
            route_counts[route] += 1
            if qtype:
                qtype_counts[qtype] += 1

            selected_view = question_type_view.get(qtype) or route_view.get(route) or args.default_view
            selected_row = lookup_view_row(views[selected_view], data_row, row_index)
            source_name = selected_view
            fallback_used = False

            if selected_row is None:
                missing_counts[selected_view] += 1
                for fallback_name in fallback_view_names:
                    if fallback_name == selected_view:
                        continue
                    selected_row = lookup_view_row(views[fallback_name], data_row, row_index)
                    if selected_row is not None:
                        fallback_counts[f"{selected_view}->{fallback_name}"] += 1
                        source_name = fallback_name
                        fallback_used = True
                        break
            if selected_row is None:
                raise KeyError(f"row {row_index} qid={data_row.get('qid')} missing from all views")

            out = clean_prediction_row(selected_row, keep_judge_fields=args.keep_judge_fields)
            out["method"] = args.method
            out["trace_multiview_contract_route"] = route
            out["trace_multiview_contract_reason"] = reason
            out["trace_multiview_question_type"] = qtype
            out["trace_multiview_selected_view"] = source_name
            out["trace_multiview_requested_view"] = selected_view
            out["trace_multiview_fallback_used"] = fallback_used
            out["trace_multiview_route_view"] = route_view
            out["trace_multiview_question_type_view"] = question_type_view
            out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
            source_counts[source_name] += 1
            n += 1

    summary = {
        "n": n,
        "method": args.method,
        "data": str(args.data),
        "views": {name: str(view.path) for name, view in sorted(views.items())},
        "default_view": args.default_view,
        "route_view": route_view,
        "question_type_view": question_type_view,
        "fallback_views": fallback_view_names,
        "source_counts": dict(sorted(source_counts.items())),
        "route_counts": dict(sorted(route_counts.items())),
        "question_type_counts": dict(sorted(qtype_counts.items())),
        "missing_counts": dict(sorted(missing_counts.items())),
        "fallback_counts": dict(sorted(fallback_counts.items())),
    }
    if summary_path:
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[multiview] wrote {n} rows to {out_path}; "
        f"sources={dict(source_counts)} routes={dict(route_counts)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
