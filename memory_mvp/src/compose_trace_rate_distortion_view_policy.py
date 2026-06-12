from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compose_adaptive_task_router import classify_contract_policy_v9


EVALUATION_FIELDS = {
    "judge_label",
    "judge_correct",
    "judge_reason",
    "judge_error",
    "exact_match",
    "f1",
    "error_type",
    "gold",
    "answer",
}


@dataclass(frozen=True)
class ViewIndex:
    name: str
    path: Path
    rows: list[dict[str, Any]]
    by_full_key: dict[str, dict[str, Any]]
    by_question_key: dict[str, dict[str, Any]]
    by_qid: dict[str, dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compose TRACE physical evidence views by a zero-label "
            "rate-distortion view policy.  The policy scores each view by "
            "contract compatibility, decoder risk, and rendered rate; it does "
            "not use benchmark labels, gold answers, judge outputs, or "
            "answer-source ids."
        )
    )
    parser.add_argument("--data", required=True, help="Benchmark JSONL for row order and contract inference.")
    parser.add_argument(
        "--view",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Named prediction view. May be repeated.",
    )
    parser.add_argument(
        "--view_profile",
        action="append",
        default=[],
        metavar="NAME=PROFILE",
        help=(
            "Optional view profile. Built-ins: trace_compiled, compact_path, raw_bundle, "
            "llm_rewrite. Defaults are inferred from the view name."
        ),
    )
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument("--summary_json", default="")
    parser.add_argument("--method", default="trace_rate_distortion_view_policy")
    parser.add_argument("--rate_weight", type=float, default=0.035)
    parser.add_argument("--risk_weight", type=float, default=0.9)
    parser.add_argument("--keep_judge_fields", action="store_true")
    return parser.parse_args()


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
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


def normalize_text(value: object) -> str:
    return " ".join(str(value or "").split())


def full_key(row: dict[str, Any]) -> str:
    # Deliberately excludes gold/answer text.  View alignment must be possible
    # from query identity and question text alone.
    return "\t".join(
        [
            normalize_text(row.get("qid", "")),
            normalize_text(row.get("question", "")),
        ]
    )


def question_key(row: dict[str, Any]) -> str:
    return "\t".join(
        [
            normalize_text(row.get("qid", "")),
            normalize_text(row.get("question", "")),
        ]
    )


def unique_index(rows: list[dict[str, Any]], key_fn) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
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


def parse_profile_map(values: list[str], views: dict[str, ViewIndex]) -> dict[str, str]:
    profiles: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=PROFILE, got {value!r}")
        name, profile = value.split("=", 1)
        name = name.strip()
        profile = profile.strip()
        if name not in views:
            raise ValueError(f"profile references unknown view {name!r}")
        if profile not in {"trace_compiled", "compact_path", "raw_bundle", "llm_rewrite"}:
            raise ValueError(f"unknown profile {profile!r}")
        profiles[name] = profile
    for name in views:
        if name in profiles:
            continue
        lower = name.lower()
        if any(token in lower for token in ("compact", "prism", "path")):
            profiles[name] = "compact_path"
        elif any(token in lower for token in ("raw", "mem0", "magma")):
            profiles[name] = "raw_bundle"
        elif any(token in lower for token in ("rewrite", "compiler", "llm")):
            profiles[name] = "llm_rewrite"
        else:
            profiles[name] = "trace_compiled"
    return profiles


def lookup_view_row(view: ViewIndex, data_row: dict[str, Any], row_index: int) -> dict[str, Any] | None:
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


def route_for_row(row: dict[str, Any]) -> tuple[str, str]:
    memory_bank = row.get("memory_bank") or row.get("memories") or []
    route_sample = {
        "question": row.get("question", ""),
        "memory_bank": [
            {"text": memory.get("text", "") if isinstance(memory, dict) else str(memory)}
            for memory in memory_bank
        ],
    }
    return classify_contract_policy_v9(route_sample)


def question_type(row: dict[str, Any]) -> str:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    if meta.get("locomo_category") not in (None, ""):
        return str(meta.get("locomo_category"))
    return str(row.get("question_type") or meta.get("question_type") or row.get("category") or "unknown")


COMPATIBILITY = {
    "trace_compiled": {
        "default": 1.10,
        "knowledge-update": 0.90,
        "single-session-preference": 1.35,
        "assistant-recall": 0.95,
        "multi-session": 0.82,
        "temporal-reasoning": 0.78,
    },
    "compact_path": {
        "default": 0.72,
        "knowledge-update": 1.22,
        "single-session-preference": 0.42,
        "assistant-recall": 1.18,
        "multi-session": 1.42,
        "temporal-reasoning": 1.34,
    },
    "raw_bundle": {
        "default": 0.88,
        "knowledge-update": 0.88,
        "single-session-preference": 0.62,
        "assistant-recall": 1.12,
        "multi-session": 0.98,
        "temporal-reasoning": 0.86,
    },
    "llm_rewrite": {
        "default": 0.72,
        "knowledge-update": 0.98,
        "single-session-preference": 0.68,
        "assistant-recall": 0.78,
        "multi-session": 0.72,
        "temporal-reasoning": 0.70,
    },
}


def rendered_rate(row: dict[str, Any]) -> float:
    for key in (
        "rendered_memory_tokens",
        "avg_context_tokens",
        "estimated_input_tokens",
        "input_tokens_est",
        "selected_memory_tokens",
        "selected_tokens",
    ):
        value = row.get(key)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if numeric > 0:
            return numeric
    return 4096.0


def is_insufficient_prediction(row: dict[str, Any]) -> bool:
    pred = normalize_text(row.get("prediction", "")).lower()
    return pred in {"insufficient", "not enough information", "unknown"} or pred.startswith("insufficient ")


def is_event_conditioned_lookup(question: object) -> bool:
    text = normalize_text(question).lower()
    if not text:
        return False
    event_connector = any(
        token in text
        for token in (
            " after ",
            " before ",
            " last weekend",
            " two weeks before",
            " the week before",
            " the day after",
            " the day before",
        )
    )
    if text.startswith(("what did ", "what plans ", "how did ", "what is the name ")):
        return event_connector
    if text.startswith("when did "):
        return True
    return False


def view_score(
    *,
    row: dict[str, Any],
    route: str,
    profile: str,
    rate_weight: float,
    risk_weight: float,
) -> dict[str, float]:
    rate = rendered_rate(row)
    compatibility = COMPATIBILITY.get(profile, {}).get(route, COMPATIBILITY.get(profile, {}).get("default", 0.75))
    rate_penalty = rate_weight * math.log1p(rate)
    abstention_risk = 1.0 if route not in {"default"} and is_insufficient_prediction(row) else 0.0
    decoder_risk = risk_weight * abstention_risk
    expected_distortion_reduction = compatibility - decoder_risk
    score = expected_distortion_reduction - rate_penalty
    return {
        "compatibility_gain": round(compatibility, 6),
        "rate": round(rate, 6),
        "rate_penalty": round(rate_penalty, 6),
        "decoder_risk": round(decoder_risk, 6),
        "expected_distortion_reduction": round(expected_distortion_reduction, 6),
        "utility": round(score, 6),
    }


def apply_cross_view_adjustments(
    *,
    candidates: list[tuple[float, str, dict[str, Any], dict[str, float]]],
    profiles: dict[str, str],
    question: object,
    route: str,
) -> list[tuple[float, str, dict[str, Any], dict[str, float]]]:
    """Apply representation-level guards that need to compare candidate views.

    Some temporal-looking questions ask for an attribute conditioned on an event
    rather than a symbolic elapsed-time or ordering computation.  A compact path
    can be cheap but lossy for this physical operator because the answer often
    depends on the local event neighborhood.  When the richer TRACE/graph view
    gives a non-abstaining readout, the view policy treats that as decoder
    support for event-conditioned lookup.
    """

    if route not in {"temporal-reasoning", "knowledge-update", "default"}:
        return candidates
    if not is_event_conditioned_lookup(question):
        return candidates
    has_supported_trace = any(
        profiles.get(name) == "trace_compiled" and not is_insufficient_prediction(row)
        for _utility, name, row, _components in candidates
    )
    if not has_supported_trace:
        return candidates

    adjusted: list[tuple[float, str, dict[str, Any], dict[str, float]]] = []
    for utility, name, row, components in candidates:
        profile = profiles.get(name)
        new_components = dict(components)
        new_utility = utility
        if profile == "trace_compiled" and not is_insufficient_prediction(row):
            boost = 0.75
            new_components["event_lookup_decoder_support"] = round(boost, 6)
            new_components["utility"] = round(float(new_components["utility"]) + boost, 6)
            new_utility += boost
        adjusted.append((new_utility, name, row, new_components))
    return adjusted


def clean_prediction_row(row: dict[str, Any], *, keep_judge_fields: bool) -> dict[str, Any]:
    out = dict(row)
    if not keep_judge_fields:
        for key in EVALUATION_FIELDS:
            out.pop(key, None)
    return out


def correct(row: dict[str, Any]) -> float:
    return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0


def write_summary(rows: list[dict[str, Any]], path: Path) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    groups["overall"] = rows
    for row in rows:
        groups[question_type(row)].append(row)
        groups[f"route:{row.get('trace_rd_view_route', 'unknown')}"].append(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group", "n", "judge_accuracy", "avg_rate", "selected_views"],
        )
        writer.writeheader()
        for group, subset in sorted(groups.items(), key=lambda item: (item[0] != "overall", item[0])):
            selected_views = Counter(str(row.get("trace_rd_selected_view", "")) for row in subset)
            has_judges = any("judge_correct" in row for row in subset)
            writer.writerow(
                {
                    "group": group,
                    "n": len(subset),
                    "judge_accuracy": (
                        f"{sum(correct(row) for row in subset) / len(subset):.4f}"
                        if subset and has_judges
                        else "NA"
                    ),
                    "avg_rate": f"{sum(float(row.get('trace_rd_selected_rate', 0.0)) for row in subset) / len(subset):.3f}" if subset else "0.000",
                    "selected_views": dict(sorted(selected_views.items())),
                }
            )


def main() -> None:
    args = parse_args()
    views = {view.name: view for view in (load_view(value) for value in args.view)}
    profiles = parse_profile_map(args.view_profile, views)
    data_rows = list(iter_jsonl(args.data))
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path = Path(args.summary_json) if args.summary_json else None
    if summary_json_path:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)

    out_rows: list[dict[str, Any]] = []
    selected_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    missing_counts: Counter[str] = Counter()

    with out_path.open("w", encoding="utf-8") as out_f:
        for row_index, data_row in enumerate(data_rows):
            route, reason = route_for_row(data_row)
            route_counts[route] += 1
            candidates: list[tuple[float, str, dict[str, Any], dict[str, float]]] = []
            for name, view in views.items():
                view_row = lookup_view_row(view, data_row, row_index)
                if view_row is None:
                    missing_counts[name] += 1
                    continue
                components = view_score(
                    row=view_row,
                    route=route,
                    profile=profiles[name],
                    rate_weight=args.rate_weight,
                    risk_weight=args.risk_weight,
                )
                candidates.append((float(components["utility"]), name, view_row, components))
            if not candidates:
                raise KeyError(f"row {row_index} qid={data_row.get('qid')} missing from all views")
            candidates = apply_cross_view_adjustments(
                candidates=candidates,
                profiles=profiles,
                question=data_row.get("question", ""),
                route=route,
            )
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            _score, selected_name, selected_row, selected_components = candidates[0]
            out = clean_prediction_row(selected_row, keep_judge_fields=args.keep_judge_fields)
            out["method"] = args.method
            out["trace_rd_view_route"] = route
            out["trace_rd_view_reason"] = reason
            out["trace_rd_view_question_type"] = question_type(data_row)
            out["trace_rd_selected_view"] = selected_name
            out["trace_rd_selected_profile"] = profiles[selected_name]
            out["trace_rd_selected_rate"] = selected_components["rate"]
            out["trace_rd_selected_expected_distortion_reduction"] = selected_components[
                "expected_distortion_reduction"
            ]
            out["trace_rd_selected_utility"] = selected_components["utility"]
            out["trace_rd_view_scores"] = {
                name: {
                    **components,
                    "profile": profiles[name],
                }
                for _utility, name, _row, components in candidates
            }
            out_rows.append(out)
            out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
            selected_counts[selected_name] += 1

    write_summary(out_rows, Path(args.summary_csv))
    if summary_json_path:
        summary_json_path.write_text(
            json.dumps(
                {
                    "method": args.method,
                    "n": len(out_rows),
                    "data": args.data,
                    "views": {name: str(view.path) for name, view in sorted(views.items())},
                    "profiles": profiles,
                    "rate_weight": args.rate_weight,
                    "risk_weight": args.risk_weight,
                    "selected_counts": dict(sorted(selected_counts.items())),
                    "route_counts": dict(sorted(route_counts.items())),
                    "missing_counts": dict(sorted(missing_counts.items())),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    print(
        f"[rd-view] wrote {len(out_rows)} rows to {out_path}; selected={dict(selected_counts)}",
        flush=True,
    )
    print(f"[saved] {args.summary_csv}", flush=True)


if __name__ == "__main__":
    main()
