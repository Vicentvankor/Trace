#!/usr/bin/env python3
"""Summarize two independent blinded A/B annotation files."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def normalize_label(value: str) -> str:
    v = str(value).strip().lower()
    if v in {"1", "true", "yes", "correct", "c"}:
        return "1"
    if v in {"0", "false", "no", "incorrect", "i"}:
        return "0"
    return ""


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    if len(labels_a) != len(labels_b) or not labels_a:
        return float("nan")
    n = len(labels_a)
    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    expected = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if expected == 1.0:
        return 1.0
    return (agree - expected) / (1.0 - expected)


def krippendorff_alpha_nominal(labels_a: list[str], labels_b: list[str]) -> float:
    if len(labels_a) != len(labels_b) or not labels_a:
        return float("nan")
    n = len(labels_a)
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a != b) / n
    pooled = Counter(labels_a + labels_b)
    total = 2 * n
    expected = 1.0 - sum((count / total) ** 2 for count in pooled.values())
    if expected == 0.0:
        return 1.0
    return 1.0 - observed / expected


def method_labels(row: dict[str, str], key: dict[str, str]) -> dict[str, str]:
    labels = {
        key["system_a"]: normalize_label(row.get("system_a_correct", "")),
        key["system_b"]: normalize_label(row.get("system_b_correct", "")),
    }
    return labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotator1", required=True)
    parser.add_argument("--annotator2", required=True)
    parser.add_argument("--key_csv", required=True)
    parser.add_argument("--output_md", required=True)
    parser.add_argument("--output_disagreements_csv", required=True)
    args = parser.parse_args()

    a1 = {row["audit_id"]: row for row in read_csv(Path(args.annotator1))}
    a2 = {row["audit_id"]: row for row in read_csv(Path(args.annotator2))}
    key = {row["audit_id"]: row for row in read_csv(Path(args.key_csv))}
    common = sorted(set(a1) & set(a2) & set(key))

    flat_a: list[str] = []
    flat_b: list[str] = []
    method_counts = {
        "annotator1_trace_correct": 0,
        "annotator1_baseline_correct": 0,
        "annotator2_trace_correct": 0,
        "annotator2_baseline_correct": 0,
    }
    completed = 0
    disagreements: list[dict[str, str]] = []

    for audit_id in common:
        row1 = a1[audit_id]
        row2 = a2[audit_id]
        labels1 = method_labels(row1, key[audit_id])
        labels2 = method_labels(row2, key[audit_id])
        pair_labels1 = [labels1.get("TRACE", ""), labels1.get("baseline", "")]
        pair_labels2 = [labels2.get("TRACE", ""), labels2.get("baseline", "")]
        if any(v == "" for v in pair_labels1 + pair_labels2):
            continue
        completed += 1
        flat_a.extend(pair_labels1)
        flat_b.extend(pair_labels2)
        method_counts["annotator1_trace_correct"] += int(pair_labels1[0] == "1")
        method_counts["annotator1_baseline_correct"] += int(pair_labels1[1] == "1")
        method_counts["annotator2_trace_correct"] += int(pair_labels2[0] == "1")
        method_counts["annotator2_baseline_correct"] += int(pair_labels2[1] == "1")
        if pair_labels1 != pair_labels2:
            disagreements.append(
                {
                    "audit_id": audit_id,
                    "qid": key[audit_id].get("qid", ""),
                    "outcome_group": key[audit_id].get("outcome_group", ""),
                    "ann1_trace": pair_labels1[0],
                    "ann2_trace": pair_labels2[0],
                    "ann1_baseline": pair_labels1[1],
                    "ann2_baseline": pair_labels2[1],
                    "ann1_notes": row1.get("notes", ""),
                    "ann2_notes": row2.get("notes", ""),
                }
            )

    kappa = cohen_kappa(flat_a, flat_b)
    alpha = krippendorff_alpha_nominal(flat_a, flat_b)
    agreement = (
        sum(1 for x, y in zip(flat_a, flat_b) if x == y) / len(flat_a)
        if flat_a
        else float("nan")
    )

    out_dis = Path(args.output_disagreements_csv)
    out_dis.parent.mkdir(parents=True, exist_ok=True)
    with out_dis.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "audit_id",
            "qid",
            "outcome_group",
            "ann1_trace",
            "ann2_trace",
            "ann1_baseline",
            "ann2_baseline",
            "ann1_notes",
            "ann2_notes",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(disagreements)

    lines = [
        "# Double-Blind Annotation Summary",
        "",
        f"Completed paired examples: {completed}",
        f"Completed binary judgments: {len(flat_a)}",
        f"Raw agreement: {agreement:.4f}" if flat_a else "Raw agreement: pending",
        f"Cohen's kappa: {kappa:.4f}" if flat_a else "Cohen's kappa: pending",
        f"Krippendorff's alpha: {alpha:.4f}" if flat_a else "Krippendorff's alpha: pending",
        f"Disagreement examples: {len(disagreements)}",
        "",
        "| Metric | Annotator 1 | Annotator 2 |",
        "| --- | ---: | ---: |",
        f"| TRACE correct | {method_counts['annotator1_trace_correct']} | {method_counts['annotator2_trace_correct']} |",
        f"| Baseline correct | {method_counts['annotator1_baseline_correct']} | {method_counts['annotator2_baseline_correct']} |",
        "",
        f"Disagreement file: `{args.output_disagreements_csv}`",
    ]
    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {out_md}")
    print(f"[saved] {out_dis}")


if __name__ == "__main__":
    main()
