#!/usr/bin/env python3
"""Create a model-assisted audit CSV from a validation sample and cross-judge outputs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


AUDIT_OVERRIDES: dict[str, tuple[int, int, str]] = {
    "031748ae_abs": (
        0,
        0,
        "Audit override: gold is insufficient for Software Engineer Manager; both predictions answer the different Senior Software Engineer case.",
    ),
    "0ddfec37_abs": (
        1,
        0,
        "Audit override: gold is insufficient for footballs; TCMC abstains, baseline answers the baseball count.",
    ),
    "15745da0_abs": (
        1,
        1,
        "Audit override: gold is insufficient for vintage films; both predictions correctly abstain.",
    ),
    "41275add": (
        1,
        1,
        "Audit override: both predictions identify the correct Mayo Clinic posture video title; URL text is truncated but the requested video is clear.",
    ),
    "bc8a6e93_abs": (
        1,
        1,
        "Audit override: gold is insufficient for uncle's birthday party; both predictions correctly abstain.",
    ),
    "ceb54acb": (
        0,
        1,
        "Audit override: TCMC truncates the fourth option and does not fully answer all four terms; baseline lists all four.",
    ),
    "e5ba910e_abs": (
        0,
        1,
        "Audit override: gold is insufficient because the iPad cost is missing; TCMC hallucinates a total, baseline abstains.",
    ),
    "gpt4_c27434e8_abs": (
        0,
        0,
        "Audit override: gold is insufficient because Porsche 991 Turbo S is not mentioned; both predictions infer Ferrari.",
    ),
    "1a1907b4": (
        1,
        0,
        "Audit override: TCMC gives a tailored cocktail direction grounded in the user's Pimm's Cup/mixology context; baseline abstains.",
    ),
    "caf03d32": (
        0,
        0,
        "Audit override: TCMC gives a narrow yogurt recipe suggestion rather than advice for improving slow cooker results; baseline abstains.",
    ),
    "2bf43736": (
        1,
        1,
        "Audit override: both predictions give Chapter 4 of Book 1, matching the gold answer.",
    ),
    "54026fce": (
        1,
        1,
        "Audit override: both predictions provide virtual/social colleague-connection suggestions consistent with the preference answer.",
    ),
}


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def correct(row: dict[str, Any]) -> int:
    return 1 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0


def write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    n = len(rows)
    t_agree = sum(int(float(r["tcmc_judge_correct"])) == int(r["human_tcmc_correct"]) for r in rows)
    b_agree = sum(int(float(r["baseline_judge_correct"])) == int(r["human_baseline_correct"]) for r in rows)
    t_acc = sum(int(r["human_tcmc_correct"]) for r in rows)
    b_acc = sum(int(r["human_baseline_correct"]) for r in rows)
    t_judge_acc = sum(int(float(r["tcmc_judge_correct"])) for r in rows)
    b_judge_acc = sum(int(float(r["baseline_judge_correct"])) for r in rows)
    by_group: dict[str, Counter[str]] = defaultdict(Counter)
    by_type: dict[str, Counter[str]] = defaultdict(Counter)
    disagreements: list[dict[str, str]] = []

    for row in rows:
        group = row["outcome_group"]
        qtype = row["question_type"]
        t = int(row["human_tcmc_correct"])
        b = int(row["human_baseline_correct"])
        tj = int(float(row["tcmc_judge_correct"]))
        bj = int(float(row["baseline_judge_correct"]))
        by_group[group]["n"] += 1
        by_group[group]["tcmc_audit_correct"] += t
        by_group[group]["baseline_audit_correct"] += b
        by_group[group]["tcmc_judge_agree"] += int(t == tj)
        by_group[group]["baseline_judge_agree"] += int(b == bj)
        by_type[qtype]["n"] += 1
        by_type[qtype]["tcmc_audit_correct"] += t
        by_type[qtype]["baseline_audit_correct"] += b
        if t != tj or b != bj:
            disagreements.append(row)

    lines = [
        "# Model-Assisted Judge Audit Summary",
        "",
        "Important: this is not true human validation. It is a model-assisted semantic audit for triage before human review.",
        "",
        f"n = {n}",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| TCMC judge-audit agreement | {t_agree}/{n} = {t_agree / n:.3f} |",
        f"| Baseline judge-audit agreement | {b_agree}/{n} = {b_agree / n:.3f} |",
        f"| TCMC audit accuracy on sample | {t_acc}/{n} = {t_acc / n:.3f} |",
        f"| Baseline audit accuracy on sample | {b_acc}/{n} = {b_acc / n:.3f} |",
        f"| TCMC judge accuracy on sample | {t_judge_acc}/{n} = {t_judge_acc / n:.3f} |",
        f"| Baseline judge accuracy on sample | {b_judge_acc}/{n} = {b_judge_acc / n:.3f} |",
        "",
        "## By Outcome Group",
        "",
        "| Group | n | TCMC audit correct | Baseline audit correct | TCMC judge-audit agree | Baseline judge-audit agree |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group in ["tcmc_only_correct", "baseline_only_correct", "both_wrong", "both_correct"]:
        c = by_group[group]
        lines.append(
            f"| {group} | {c['n']} | {c['tcmc_audit_correct']} | {c['baseline_audit_correct']} | "
            f"{c['tcmc_judge_agree']} | {c['baseline_judge_agree']} |"
        )

    lines.extend(
        [
            "",
            "## By Question Type",
            "",
            "| Question type | n | TCMC audit acc | Baseline audit acc |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for qtype in sorted(by_type):
        c = by_type[qtype]
        lines.append(
            f"| {qtype} | {c['n']} | {c['tcmc_audit_correct'] / c['n']:.3f} | "
            f"{c['baseline_audit_correct'] / c['n']:.3f} |"
        )

    lines.extend(["", "## Disagreements / Overrides", ""])
    for row in disagreements:
        lines.append(
            f"- qid={row['qid']}: TCMC judge/audit {int(float(row['tcmc_judge_correct']))}/{row['human_tcmc_correct']}, "
            f"baseline judge/audit {int(float(row['baseline_judge_correct']))}/{row['human_baseline_correct']}. "
            f"{row['human_notes']}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_csv", required=True, type=Path)
    parser.add_argument("--qwen_tcmc", required=True, type=Path)
    parser.add_argument("--qwen_baseline", required=True, type=Path)
    parser.add_argument("--output_csv", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    args = parser.parse_args()

    qwen_tcmc = read_jsonl(args.qwen_tcmc)
    qwen_baseline = read_jsonl(args.qwen_baseline)
    with args.sample_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        qid = row["qid"]
        deepseek_t = int(float(row["tcmc_judge_correct"]))
        deepseek_b = int(float(row["baseline_judge_correct"]))
        qwen_t = correct(qwen_tcmc[qid])
        qwen_b = correct(qwen_baseline[qid])
        if qid in AUDIT_OVERRIDES:
            t, b, note = AUDIT_OVERRIDES[qid]
            row["human_tcmc_correct"] = str(t)
            row["human_baseline_correct"] = str(b)
            row["human_notes"] = note
        elif deepseek_t == qwen_t and deepseek_b == qwen_b:
            row["human_tcmc_correct"] = str(deepseek_t)
            row["human_baseline_correct"] = str(deepseek_b)
            row["human_notes"] = "Model-assisted prelabel: DeepSeek and Qwen semantic judges agree."
        else:
            row["human_tcmc_correct"] = str(deepseek_t)
            row["human_baseline_correct"] = str(deepseek_b)
            row["human_notes"] = "Needs review: cross-judge disagreement not covered by audit override."

    unresolved = [r for r in rows if r["human_notes"].startswith("Needs review")]
    if unresolved:
        raise RuntimeError(f"Unresolved cross-judge disagreements: {[r['qid'] for r in unresolved]}")

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_summary(args.output_md, rows)
    print(f"[saved] {args.output_csv} rows={len(rows)}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
