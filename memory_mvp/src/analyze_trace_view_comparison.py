from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compose_adaptive_task_router import classify_contract_policy_v9


@dataclass(frozen=True)
class SystemIndex:
    name: str
    rows: list[dict]
    by_full_key: dict[str, dict]
    by_question_key: dict[str, dict]
    by_qid: dict[str, dict]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare judged TRACE physical evidence views with stable row keys."
    )
    parser.add_argument("--data", default="", help="Optional benchmark JSONL for route inference and row order.")
    parser.add_argument("--system", action="append", required=True, metavar="NAME=JUDGED_JSONL")
    parser.add_argument("--anchor", required=True, help="Anchor system for pairwise wins/losses.")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_md", default="")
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
    return "\t".join([normalize_text(row.get("qid", "")), normalize_text(row.get("question", ""))])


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
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[key_fn(row)].append(row)
    return {key: vals[0] for key, vals in buckets.items() if key and len(vals) == 1}


def load_system(value: str) -> tuple[str, SystemIndex]:
    if "=" not in value:
        raise ValueError(f"Expected NAME=PATH, got {value!r}")
    name, path = value.split("=", 1)
    rows = list(iter_jsonl(path))
    return (
        name.strip(),
        SystemIndex(
            name=name.strip(),
            rows=rows,
            by_full_key=unique_index(rows, full_key),
            by_question_key=unique_index(rows, question_key),
            by_qid=unique_index(rows, lambda row: normalize_text(row.get("qid", ""))),
        ),
    )


def key_candidates(row: dict) -> list[str]:
    return [full_key(row), question_key(row), normalize_text(row.get("qid", ""))]


def route_for_data_row(row: dict) -> tuple[str, str]:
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
    return str(row.get("question_type") or meta.get("question_type") or row.get("category") or "unknown")


def route_from_prediction(row: dict) -> str:
    for key in (
        "trace_multiview_contract_route",
        "trace_v9_contract_route",
        "heuristic_route_label",
        "route_label",
    ):
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return "unknown"


def lookup(indexed: SystemIndex, row: dict, row_index: int) -> dict | None:
    for key in key_candidates(row):
        if key in indexed.by_full_key:
            return indexed.by_full_key[key]
        if key in indexed.by_question_key:
            return indexed.by_question_key[key]
        if key in indexed.by_qid:
            return indexed.by_qid[key]
    if row_index < len(indexed.rows):
        candidate = indexed.rows[row_index]
        if normalize_text(candidate.get("qid", "")) == normalize_text(row.get("qid", "")):
            return candidate
    return None


def correct(row: dict) -> int:
    try:
        return int(float(row.get("judge_correct") or 0.0) >= 0.5)
    except (TypeError, ValueError):
        return int(str(row.get("judge_label", "")).strip().lower() == "correct")


def ctx(row: dict) -> int:
    for key in ("rendered_memory_tokens", "context_tokens", "estimated_input_tokens"):
        value = row.get(key)
        if value not in (None, ""):
            try:
                return int(float(value))
            except (TypeError, ValueError):
                pass
    return 0


def main() -> None:
    args = parse_args()
    systems = dict(load_system(value) for value in args.system)
    if args.anchor not in systems:
        raise ValueError(f"anchor {args.anchor!r} is not among systems: {sorted(systems)}")

    using_data = bool(args.data)
    if using_data:
        data_rows = list(iter_jsonl(args.data))
    else:
        first_system = next(iter(systems.values()))
        data_rows = list(first_system.rows)

    records: list[dict] = []
    pairwise: list[dict] = []
    groups: dict[tuple[str, str], list[dict[str, dict]]] = defaultdict(list)

    for row_index, data_row in enumerate(data_rows):
        matched = {name: lookup(indexed, data_row, row_index) for name, indexed in systems.items()}
        if any(row is None for row in matched.values()):
            continue
        assert all(row is not None for row in matched.values())
        first_matched = next(iter(matched.values()))
        qtype = question_type(data_row) if using_data else question_type(first_matched)
        if using_data:
            route, _reason = route_for_data_row(data_row)
        else:
            route = route_from_prediction(first_matched)
        for group_type, group in [("overall", "overall"), ("question_type", qtype), ("contract_route", route)]:
            groups[(group_type, group)].append(matched)  # type: ignore[arg-type]

    for (group_type, group), matched_rows in sorted(groups.items()):
        n = len(matched_rows)
        for system_name in sorted(systems):
            rows = [matched[system_name] for matched in matched_rows]
            records.append(
                {
                    "record_type": "accuracy",
                    "group_type": group_type,
                    "group": group,
                    "system": system_name,
                    "anchor": args.anchor,
                    "n": n,
                    "accuracy": round(mean(correct(row) for row in rows), 6),
                    "avg_ctx": round(mean(ctx(row) for row in rows), 3),
                    "wins": "",
                    "losses": "",
                    "ties": "",
                    "both_wrong": "",
                }
            )
        anchor_rows = [matched[args.anchor] for matched in matched_rows]
        for system_name in sorted(systems):
            if system_name == args.anchor:
                continue
            sys_rows = [matched[system_name] for matched in matched_rows]
            wins = sum(correct(s) and not correct(a) for s, a in zip(sys_rows, anchor_rows))
            losses = sum(correct(a) and not correct(s) for s, a in zip(sys_rows, anchor_rows))
            ties = sum(correct(a) and correct(s) for s, a in zip(sys_rows, anchor_rows))
            both_wrong = sum((not correct(a)) and (not correct(s)) for s, a in zip(sys_rows, anchor_rows))
            pairwise.append(
                {
                    "record_type": "pairwise",
                    "group_type": group_type,
                    "group": group,
                    "system": system_name,
                    "anchor": args.anchor,
                    "n": n,
                    "accuracy": "",
                    "avg_ctx": "",
                    "wins": wins,
                    "losses": losses,
                    "ties": ties,
                    "both_wrong": both_wrong,
                }
            )

    out_rows = records + pairwise
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "record_type",
            "group_type",
            "group",
            "system",
            "anchor",
            "n",
            "accuracy",
            "avg_ctx",
            "wins",
            "losses",
            "ties",
            "both_wrong",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    if args.output_md:
        lines = ["# TRACE View Comparison", ""]
        lines.append(f"Anchor: `{args.anchor}`")
        lines.append("")
        lines.append("| type | group | system | n | acc | avg ctx | wins | losses | ties | both wrong |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in out_rows:
            lines.append(
                "| {record_type} | {group_type}:{group} | {system} | {n} | {accuracy} | {avg_ctx} | {wins} | {losses} | {ties} | {both_wrong} |".format(
                    **row
                )
            )
        Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[view-compare] wrote {len(out_rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
