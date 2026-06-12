from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze deployable-vs-oracle gap for judged predictions.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--nonoracle", required=True)
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--nonoracle_name", default="TCMC_nonoracle")
    parser.add_argument("--oracle_name", default="current_best_oracle_like")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_md", required=True)
    parser.add_argument("--max_cases", type=int, default=12)
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[str(row["qid"])] = row
    return out


def correct(row: dict[str, Any]) -> bool:
    if "judge_correct" in row:
        return float(row.get("judge_correct") or 0.0) >= 0.5
    if "exact_match" in row:
        return float(row.get("exact_match") or 0.0) >= 0.5
    return str(row.get("judge_label", "")).lower() == "correct"


def qtype(sample: dict[str, Any], row: dict[str, Any]) -> str:
    meta = sample.get("meta", {}) if isinstance(sample.get("meta", {}), dict) else {}
    return str(row.get("question_type") or meta.get("question_type") or "unknown")


def route_source(row: dict[str, Any]) -> str:
    return str(
        row.get("adaptive_source")
        or row.get("cached_source")
        or row.get("base_method")
        or row.get("method")
        or "unknown"
    )


def route_label(row: dict[str, Any]) -> str:
    return str(row.get("adaptive_route_label") or row.get("adaptive_question_type") or row.get("question_type") or "unknown")


def short(text: object, width: int = 260) -> str:
    compact = " ".join(str(text).split())
    if len(compact) <= width:
        return compact
    return compact[: width - 3].rstrip() + "..."


def outcome(nonoracle_row: dict[str, Any], oracle_row: dict[str, Any]) -> str:
    n_ok = correct(nonoracle_row)
    o_ok = correct(oracle_row)
    if n_ok and o_ok:
        return "both_correct"
    if n_ok and not o_ok:
        return "nonoracle_win"
    if o_ok and not n_ok:
        return "oracle_win"
    return "both_wrong"


def build_rows(
    data: dict[str, dict[str, Any]],
    nonoracle: dict[str, dict[str, Any]],
    oracle: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for qid in sorted(set(data) & set(nonoracle) & set(oracle)):
        sample = data[qid]
        nrow = nonoracle[qid]
        orow = oracle[qid]
        rows.append(
            {
                "qid": qid,
                "outcome": outcome(nrow, orow),
                "question_type": qtype(sample, nrow),
                "nonoracle_source": route_source(nrow),
                "nonoracle_route_label": route_label(nrow),
                "nonoracle_route_reason": nrow.get("adaptive_route_reason", ""),
                "oracle_cached_replaced": orow.get("cached_policy_replaced", ""),
                "oracle_source": route_source(orow),
                "nonoracle_correct": int(correct(nrow)),
                "oracle_correct": int(correct(orow)),
                "question": sample.get("question", ""),
                "gold": sample.get("answer", ""),
                "nonoracle_prediction": nrow.get("prediction", ""),
                "oracle_prediction": orow.get("prediction", ""),
                "nonoracle_judge_reason": nrow.get("judge_reason", ""),
                "oracle_judge_reason": orow.get("judge_reason", ""),
            }
        )
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def render_counter(counter: Counter[str], total: int) -> list[str]:
    lines = ["| Label | Count | Rate |", "| --- | ---: | ---: |"]
    for label, count in counter.most_common():
        rate = count / total if total else 0.0
        lines.append(f"| `{label}` | {count} | {rate:.4f} |")
    return lines


def write_md(
    rows: list[dict[str, Any]],
    path: Path,
    nonoracle_name: str,
    oracle_name: str,
    max_cases: int,
) -> None:
    outcomes = Counter(str(row["outcome"]) for row in rows)
    oracle_wins = [row for row in rows if row["outcome"] == "oracle_win"]
    nonoracle_wins = [row for row in rows if row["outcome"] == "nonoracle_win"]

    lines = [
        "# Non-Oracle vs Oracle-Like Gap Analysis",
        "",
        f"- Non-oracle method: `{nonoracle_name}`",
        f"- Oracle-like method: `{oracle_name}`",
        f"- Compared samples: `{len(rows)}`",
        f"- Oracle-only correct samples: `{len(oracle_wins)}`",
        f"- Nonoracle-only correct samples: `{len(nonoracle_wins)}`",
        "",
        "## Outcomes",
        "",
        *render_counter(outcomes, len(rows)),
        "",
        "## Oracle-Only Correct by Question Type",
        "",
        *render_counter(Counter(str(row["question_type"]) for row in oracle_wins), len(oracle_wins)),
        "",
        "## Oracle-Only Correct by Non-Oracle Source",
        "",
        *render_counter(Counter(str(row["nonoracle_source"]) for row in oracle_wins), len(oracle_wins)),
        "",
        "## Oracle-Only Correct by Non-Oracle Route Label",
        "",
        *render_counter(Counter(str(row["nonoracle_route_label"]) for row in oracle_wins), len(oracle_wins)),
        "",
        "## Nonoracle-Only Correct by Question Type",
        "",
        *render_counter(Counter(str(row["question_type"]) for row in nonoracle_wins), len(nonoracle_wins)),
        "",
        "## Representative Oracle-Only Correct Cases",
        "",
    ]

    for idx, row in enumerate(oracle_wins[:max_cases], start=1):
        lines.extend(
            [
                f"### Case {idx}: `{row['qid']}`",
                "",
                f"- Question type: `{row['question_type']}`",
                f"- Non-oracle source: `{row['nonoracle_source']}`",
                f"- Non-oracle route: `{row['nonoracle_route_label']}`",
                f"- Route reason: {short(row['nonoracle_route_reason'], 220)}",
                f"- Oracle cached replaced: `{row['oracle_cached_replaced']}`",
                f"- Question: **{row['question']}**",
                f"- Gold: `{row['gold']}`",
                f"- Non-oracle prediction: `{short(row['nonoracle_prediction'])}`",
                f"- Oracle prediction: `{short(row['oracle_prediction'])}`",
                f"- Non-oracle judge: {short(row['nonoracle_judge_reason'], 320)}",
                f"- Oracle judge: {short(row['oracle_judge_reason'], 320)}",
                "",
            ]
        )

    lines.extend(["## Representative Nonoracle-Only Correct Cases", ""])
    for idx, row in enumerate(nonoracle_wins[:max_cases], start=1):
        lines.extend(
            [
                f"### Case {idx}: `{row['qid']}`",
                "",
                f"- Question type: `{row['question_type']}`",
                f"- Non-oracle source: `{row['nonoracle_source']}`",
                f"- Non-oracle route: `{row['nonoracle_route_label']}`",
                f"- Question: **{row['question']}**",
                f"- Gold: `{row['gold']}`",
                f"- Non-oracle prediction: `{short(row['nonoracle_prediction'])}`",
                f"- Oracle prediction: `{short(row['oracle_prediction'])}`",
                "",
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    data = load_jsonl_map(Path(args.data))
    nonoracle = load_jsonl_map(Path(args.nonoracle))
    oracle = load_jsonl_map(Path(args.oracle))
    rows = build_rows(data, nonoracle, oracle)
    write_csv(rows, Path(args.output_csv))
    write_md(rows, Path(args.output_md), args.nonoracle_name, args.oracle_name, args.max_cases)
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")
    print("outcomes:", dict(Counter(row["outcome"] for row in rows)))


if __name__ == "__main__":
    main()
