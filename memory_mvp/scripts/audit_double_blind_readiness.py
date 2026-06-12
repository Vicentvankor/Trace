#!/usr/bin/env python3
"""Audit readiness and completion for double-blind A/B annotation packets."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


LEAK_TERMS = (
    "TRACE",
    "MAGMA",
    "raw8192",
    "raw 8192",
    "operation-aware",
    "LLM compiler",
    "judge",
    "DeepSeek",
    "Qwen",
)


@dataclass(frozen=True)
class Comparison:
    name: str
    packet_csv: Path
    key_csv: Path
    annotator_1_csv: Path
    annotator_2_csv: Path


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def is_filled(value: str) -> bool:
    return str(value).strip().lower() in {"0", "1", "yes", "no", "true", "false", "correct", "incorrect", "c", "i"}


def row_complete(row: dict[str, str]) -> bool:
    return is_filled(row.get("system_a_correct", "")) and is_filled(row.get("system_b_correct", ""))


def leak_examples(rows: list[dict[str, str]], limit: int = 3) -> list[str]:
    examples: list[str] = []
    for row in rows:
        text = " ".join(str(value) for value in row.values())
        if any(term.lower() in text.lower() for term in LEAK_TERMS):
            examples.append(row.get("audit_id", ""))
            if len(examples) >= limit:
                break
    return examples


def summarize_comparison(comp: Comparison) -> dict[str, str | int | bool]:
    packet = read_csv(comp.packet_csv)
    key = read_csv(comp.key_csv)
    ann1 = read_csv(comp.annotator_1_csv)
    ann2 = read_csv(comp.annotator_2_csv)

    ann1_complete = sum(1 for row in ann1 if row_complete(row))
    ann2_complete = sum(1 for row in ann2 if row_complete(row))
    ann1_partial = sum(
        1
        for row in ann1
        if is_filled(row.get("system_a_correct", "")) or is_filled(row.get("system_b_correct", ""))
    )
    ann2_partial = sum(
        1
        for row in ann2
        if is_filled(row.get("system_a_correct", "")) or is_filled(row.get("system_b_correct", ""))
    )

    common_ids = {row.get("audit_id", "") for row in ann1} & {row.get("audit_id", "") for row in ann2}
    ann1_by_id = {row.get("audit_id", ""): row for row in ann1}
    ann2_by_id = {row.get("audit_id", ""): row for row in ann2}
    paired_complete = sum(
        1 for audit_id in common_ids if row_complete(ann1_by_id[audit_id]) and row_complete(ann2_by_id[audit_id])
    )

    leaks = leak_examples(ann1) + leak_examples(ann2)
    return {
        "name": comp.name,
        "packet_rows": len(packet),
        "key_rows": len(key),
        "ann1_rows": len(ann1),
        "ann2_rows": len(ann2),
        "ann1_complete": ann1_complete,
        "ann2_complete": ann2_complete,
        "ann1_partial": ann1_partial,
        "ann2_partial": ann2_partial,
        "paired_complete": paired_complete,
        "ready": bool(packet and key and ann1 and ann2 and len(packet) == len(key) == len(ann1) == len(ann2)),
        "leak_examples": ", ".join(x for x in leaks if x) or "none",
    }


def discover(root: Path) -> list[Comparison]:
    def filled_or_blank(path: Path) -> Path:
        filled = path.with_name(path.stem + "_filled" + path.suffix)
        return filled if filled.exists() else path

    return [
        Comparison(
            name="TRACE vs MAGMA",
            packet_csv=root / "blind_trace_vs_magma_300.csv",
            key_csv=root / "blind_trace_vs_magma_300_key.csv",
            annotator_1_csv=filled_or_blank(root / "double_blind/trace_vs_magma_annotator_1.csv"),
            annotator_2_csv=filled_or_blank(root / "double_blind/trace_vs_magma_annotator_2.csv"),
        ),
        Comparison(
            name="TRACE vs raw 8192",
            packet_csv=root / "blind_trace_vs_raw8192_300.csv",
            key_csv=root / "blind_trace_vs_raw8192_300_key.csv",
            annotator_1_csv=filled_or_blank(root / "double_blind/trace_vs_raw8192_annotator_1.csv"),
            annotator_2_csv=filled_or_blank(root / "double_blind/trace_vs_raw8192_annotator_2.csv"),
        ),
        Comparison(
            name="TRACE vs operation-aware LLM compiler",
            packet_csv=root / "blind_trace_vs_operation_aware_llm_compiler_300.csv",
            key_csv=root / "blind_trace_vs_operation_aware_llm_compiler_300_key.csv",
            annotator_1_csv=filled_or_blank(root / "double_blind/trace_vs_operation_aware_llm_annotator_1.csv"),
            annotator_2_csv=filled_or_blank(root / "double_blind/trace_vs_operation_aware_llm_annotator_2.csv"),
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/evaluation_trust_20260526"))
    parser.add_argument("--output_md", type=Path, required=True)
    args = parser.parse_args()

    rows = [summarize_comparison(comp) for comp in discover(args.root)]
    total_paired = sum(int(row["paired_complete"]) for row in rows)
    all_ready = all(bool(row["ready"]) for row in rows)

    lines = [
        "# Double-Blind Annotation Readiness Audit",
        "",
        f"Packet set ready for independent annotation: {'yes' if all_ready else 'no'}",
        f"Completed paired examples across all comparisons: {total_paired}",
        "",
        "| Comparison | Packet rows | Key rows | Ann.1 rows | Ann.2 rows | Ann.1 complete | Ann.2 complete | Paired complete | Leak examples |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {name} | {packet_rows} | {key_rows} | {ann1_rows} | {ann2_rows} | "
            "{ann1_complete} | {ann2_complete} | {paired_complete} | {leak_examples} |".format(**row)
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- `Packet rows` and `Key rows` verify that blinded examples and hidden A/B mappings exist.",
            "- `Ann.* complete` counts rows where both System A and System B correctness labels are filled.",
            "- `Paired complete` counts rows completed by both annotators and is the only count eligible for Cohen's kappa / Krippendorff alpha.",
            "- Leak examples should remain `none`; annotators should not see method names, model names, judge labels, or judge reasons.",
        ]
    )

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
