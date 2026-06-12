#!/usr/bin/env python3
"""Summarize all TRACE double-blind A/B annotation comparisons.

The script is intentionally useful before and after human labels are filled:
before annotation it reports completion as pending; after annotation it computes
per-comparison and pooled raw agreement, Cohen's kappa, Krippendorff's alpha,
TRACE/baseline correctness counts, and disagreement files.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Comparison:
    key: str
    label: str
    annotator1: Path
    annotator2: Path
    key_csv: Path
    disagreement_csv: Path


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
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
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    expected = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def krippendorff_alpha_nominal(labels_a: list[str], labels_b: list[str]) -> float:
    if len(labels_a) != len(labels_b) or not labels_a:
        return float("nan")
    n = len(labels_a)
    observed_disagreement = sum(1 for a, b in zip(labels_a, labels_b) if a != b) / n
    pooled = Counter(labels_a + labels_b)
    total = 2 * n
    expected_disagreement = 1.0 - sum((count / total) ** 2 for count in pooled.values())
    if expected_disagreement == 0.0:
        return 1.0
    return 1.0 - observed_disagreement / expected_disagreement


def fmt_float(value: float) -> str:
    if math.isnan(value):
        return "pending"
    return f"{value:.4f}"


def discover(root: Path) -> list[Comparison]:
    def filled_or_blank(path: Path) -> Path:
        filled = path.with_name(path.stem + "_filled" + path.suffix)
        return filled if filled.exists() else path

    return [
        Comparison(
            key="trace_vs_magma",
            label="TRACE vs MAGMA",
            annotator1=filled_or_blank(root / "double_blind/trace_vs_magma_annotator_1.csv"),
            annotator2=filled_or_blank(root / "double_blind/trace_vs_magma_annotator_2.csv"),
            key_csv=root / "blind_trace_vs_magma_300_key.csv",
            disagreement_csv=root / "double_blind/trace_vs_magma_disagreements.csv",
        ),
        Comparison(
            key="trace_vs_raw8192",
            label="TRACE vs raw 8192",
            annotator1=filled_or_blank(root / "double_blind/trace_vs_raw8192_annotator_1.csv"),
            annotator2=filled_or_blank(root / "double_blind/trace_vs_raw8192_annotator_2.csv"),
            key_csv=root / "blind_trace_vs_raw8192_300_key.csv",
            disagreement_csv=root / "double_blind/trace_vs_raw8192_disagreements.csv",
        ),
        Comparison(
            key="trace_vs_operation_aware_llm",
            label="TRACE vs operation-aware LLM compiler",
            annotator1=filled_or_blank(root / "double_blind/trace_vs_operation_aware_llm_annotator_1.csv"),
            annotator2=filled_or_blank(root / "double_blind/trace_vs_operation_aware_llm_annotator_2.csv"),
            key_csv=root / "blind_trace_vs_operation_aware_llm_compiler_300_key.csv",
            disagreement_csv=root / "double_blind/trace_vs_operation_aware_llm_disagreements.csv",
        ),
    ]


def method_labels(row: dict[str, str], key: dict[str, str]) -> dict[str, str]:
    return {
        key.get("system_a", ""): normalize_label(row.get("system_a_correct", "")),
        key.get("system_b", ""): normalize_label(row.get("system_b_correct", "")),
    }


def summarize_comparison(comp: Comparison) -> tuple[dict[str, object], list[str], list[str]]:
    a1 = {row.get("audit_id", ""): row for row in read_csv(comp.annotator1)}
    a2 = {row.get("audit_id", ""): row for row in read_csv(comp.annotator2)}
    key = {row.get("audit_id", ""): row for row in read_csv(comp.key_csv)}
    common = sorted(set(a1) & set(a2) & set(key))

    flat_a: list[str] = []
    flat_b: list[str] = []
    disagreements: list[dict[str, str]] = []
    ann_counts = Counter()
    completed = 0

    for audit_id in common:
        labels1 = method_labels(a1[audit_id], key[audit_id])
        labels2 = method_labels(a2[audit_id], key[audit_id])
        pair1 = [labels1.get("TRACE", ""), labels1.get("baseline", "")]
        pair2 = [labels2.get("TRACE", ""), labels2.get("baseline", "")]
        if any(v == "" for v in pair1 + pair2):
            continue
        completed += 1
        flat_a.extend(pair1)
        flat_b.extend(pair2)
        ann_counts["ann1_trace_correct"] += int(pair1[0] == "1")
        ann_counts["ann2_trace_correct"] += int(pair2[0] == "1")
        ann_counts["ann1_baseline_correct"] += int(pair1[1] == "1")
        ann_counts["ann2_baseline_correct"] += int(pair2[1] == "1")
        if pair1 != pair2:
            disagreements.append(
                {
                    "comparison": comp.key,
                    "audit_id": audit_id,
                    "qid": key[audit_id].get("qid", ""),
                    "outcome_group": key[audit_id].get("outcome_group", ""),
                    "ann1_trace": pair1[0],
                    "ann2_trace": pair2[0],
                    "ann1_baseline": pair1[1],
                    "ann2_baseline": pair2[1],
                    "ann1_notes": a1[audit_id].get("notes", ""),
                    "ann2_notes": a2[audit_id].get("notes", ""),
                }
            )

    comp.disagreement_csv.parent.mkdir(parents=True, exist_ok=True)
    with comp.disagreement_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "comparison",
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

    agreement = (
        sum(1 for x, y in zip(flat_a, flat_b) if x == y) / len(flat_a)
        if flat_a
        else float("nan")
    )
    summary: dict[str, object] = {
        "comparison": comp.label,
        "paired_examples": completed,
        "binary_judgments": len(flat_a),
        "raw_agreement": agreement,
        "cohen_kappa": cohen_kappa(flat_a, flat_b),
        "krippendorff_alpha": krippendorff_alpha_nominal(flat_a, flat_b),
        "disagreements": len(disagreements),
        "ann1_trace_correct": ann_counts["ann1_trace_correct"],
        "ann2_trace_correct": ann_counts["ann2_trace_correct"],
        "ann1_baseline_correct": ann_counts["ann1_baseline_correct"],
        "ann2_baseline_correct": ann_counts["ann2_baseline_correct"],
        "disagreement_csv": str(comp.disagreement_csv),
    }
    return summary, flat_a, flat_b


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, object]], pooled: dict[str, object]) -> None:
    lines = [
        "# Double-Blind Annotation Aggregate Summary",
        "",
        f"Completed paired examples across comparisons: {pooled['paired_examples']}",
        f"Completed binary judgments across comparisons: {pooled['binary_judgments']}",
        f"Pooled raw agreement: {fmt_float(float(pooled['raw_agreement']))}",
        f"Pooled Cohen's kappa: {fmt_float(float(pooled['cohen_kappa']))}",
        f"Pooled Krippendorff's alpha: {fmt_float(float(pooled['krippendorff_alpha']))}",
        "",
        "| Comparison | Paired examples | Binary judgments | Agreement | Kappa | Alpha | Disagreements | Ann1 TRACE | Ann2 TRACE | Ann1 baseline | Ann2 baseline |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {comparison} | {paired_examples} | {binary_judgments} | {agreement} | {kappa} | {alpha} | "
            "{disagreements} | {ann1_trace_correct} | {ann2_trace_correct} | {ann1_baseline_correct} | {ann2_baseline_correct} |".format(
                comparison=row["comparison"],
                paired_examples=row["paired_examples"],
                binary_judgments=row["binary_judgments"],
                agreement=fmt_float(float(row["raw_agreement"])),
                kappa=fmt_float(float(row["cohen_kappa"])),
                alpha=fmt_float(float(row["krippendorff_alpha"])),
                disagreements=row["disagreements"],
                ann1_trace_correct=row["ann1_trace_correct"],
                ann2_trace_correct=row["ann2_trace_correct"],
                ann1_baseline_correct=row["ann1_baseline_correct"],
                ann2_baseline_correct=row["ann2_baseline_correct"],
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- If paired examples are zero, annotator CSVs are prepared but not filled.",
            "- Kappa/alpha are computed over binary correctness judgments after hidden A/B keys map systems back to TRACE/baseline.",
            "- Disagreement CSVs are regenerated for each comparison and should be adjudicated before reporting final human accuracy.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/evaluation_trust_20260526"))
    parser.add_argument("--output_md", type=Path, required=True)
    parser.add_argument("--output_csv", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    pooled_a: list[str] = []
    pooled_b: list[str] = []
    for comp in discover(args.root):
        summary, labels_a, labels_b = summarize_comparison(comp)
        rows.append(summary)
        pooled_a.extend(labels_a)
        pooled_b.extend(labels_b)

    pooled_agreement = (
        sum(1 for x, y in zip(pooled_a, pooled_b) if x == y) / len(pooled_a)
        if pooled_a
        else float("nan")
    )
    pooled = {
        "paired_examples": sum(int(row["paired_examples"]) for row in rows),
        "binary_judgments": len(pooled_a),
        "raw_agreement": pooled_agreement,
        "cohen_kappa": cohen_kappa(pooled_a, pooled_b),
        "krippendorff_alpha": krippendorff_alpha_nominal(pooled_a, pooled_b),
    }
    write_csv(args.output_csv, rows)
    write_markdown(args.output_md, rows, pooled)
    print(f"[saved] {args.output_csv}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
