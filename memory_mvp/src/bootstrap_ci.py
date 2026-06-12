from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap CIs for judged accuracy and paired differences.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--a_name", default="a")
    parser.add_argument("--b_name", default="b")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--filter_group", default="", help="question_type or locomo category name/code")
    parser.add_argument("--n_boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


LOCOMO_NAMES = {
    "1": "single-hop",
    "2": "temporal",
    "3": "multi-hop",
    "4": "open-domain",
    "5": "adversarial-or-abstention",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in read_jsonl(path)}


def correct(row: dict[str, Any]) -> float:
    if "judge_correct" in row:
        return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0
    if "exact_match" in row:
        return 1.0 if float(row.get("exact_match") or 0.0) >= 0.5 else 0.0
    return 1.0 if str(row.get("judge_label", "")).lower() == "correct" else 0.0


def group(sample: dict[str, Any]) -> str:
    meta = sample.get("meta", {}) if isinstance(sample.get("meta", {}), dict) else {}
    if meta.get("locomo_category") is not None:
        code = str(meta.get("locomo_category"))
        return LOCOMO_NAMES.get(code, code)
    return str(sample.get("question_type") or meta.get("question_type") or "unknown")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    pos = (len(values) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1 - frac) + values[hi] * frac


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    data = load_map(Path(args.data))
    a = load_map(Path(args.a))
    b = load_map(Path(args.b))
    qids = sorted(set(data) & set(a) & set(b))
    if args.filter_group:
        qids = [qid for qid in qids if group(data[qid]) in {args.filter_group, args.filter_group.replace("_", "-")}]

    a_scores = [correct(a[qid]) for qid in qids]
    b_scores = [correct(b[qid]) for qid in qids]
    diffs = [x - y for x, y in zip(a_scores, b_scores)]

    boot_a: list[float] = []
    boot_b: list[float] = []
    boot_diff: list[float] = []
    n = len(qids)
    for _ in range(args.n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        boot_a.append(mean([a_scores[i] for i in idxs]))
        boot_b.append(mean([b_scores[i] for i in idxs]))
        boot_diff.append(mean([diffs[i] for i in idxs]))

    row = {
        "a_name": args.a_name,
        "b_name": args.b_name,
        "filter_group": args.filter_group or "all",
        "n": n,
        "a_acc": mean(a_scores),
        "a_ci_low": percentile(boot_a, 0.025),
        "a_ci_high": percentile(boot_a, 0.975),
        "b_acc": mean(b_scores),
        "b_ci_low": percentile(boot_b, 0.025),
        "b_ci_high": percentile(boot_b, 0.975),
        "diff_a_minus_b": mean(diffs),
        "diff_ci_low": percentile(boot_diff, 0.025),
        "diff_ci_high": percentile(boot_diff, 0.975),
        "a_wins": sum(1 for x, y in zip(a_scores, b_scores) if x > y),
        "b_wins": sum(1 for x, y in zip(a_scores, b_scores) if y > x),
        "both_correct": sum(1 for x, y in zip(a_scores, b_scores) if x == 1.0 and y == 1.0),
        "both_wrong": sum(1 for x, y in zip(a_scores, b_scores) if x == 0.0 and y == 0.0),
        "n_boot": args.n_boot,
        "seed": args.seed,
    }

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(row)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})
    print(f"[saved] {out}")
    print(row)


if __name__ == "__main__":
    main()
