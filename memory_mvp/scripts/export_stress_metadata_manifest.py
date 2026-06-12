#!/usr/bin/env python3
"""Export paper-facing metadata for the LongMemEval mixed stress suite."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


def iter_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def memory_stress_counts(memory_bank: list[dict[str, Any]]) -> Counter:
    counts = Counter()
    for mem in memory_bank:
        stress_type = mem.get("stress_type")
        if stress_type:
            counts[str(stress_type)] += 1
    return counts


def row_for_sample(sample: dict[str, Any]) -> dict[str, Any]:
    meta = sample.get("meta", {})
    bank = sample.get("memory_bank", [])
    mem_counts = memory_stress_counts(bank)
    answer_source_ids = meta.get("answer_session_ids", [])
    injected_ids = meta.get("injected_conflict_ids", [])
    stress_type = meta.get("stress_type") or ("mixed_unknown" if mem_counts else "none")
    return {
        "qid": sample.get("qid", ""),
        "original_qid": meta.get("original_qid", sample.get("qid", "")),
        "question_type": meta.get("question_type", ""),
        "stress_type": stress_type,
        "stress_subtype": meta.get("stress_subtype", ""),
        "memory_representation": meta.get("memory_representation", ""),
        "chunk_tokens": meta.get("chunk_tokens", ""),
        "overlap_tokens": meta.get("overlap_tokens", ""),
        "num_memories": len(bank),
        "num_answer_sources": len(answer_source_ids),
        "answer_source_ids": "|".join(map(str, answer_source_ids)),
        "num_injected_conflicts": meta.get("num_injected_conflicts", len(injected_ids)),
        "injected_conflict_ids": "|".join(map(str, injected_ids)),
        "memory_level_stress_counts": json.dumps(dict(mem_counts), sort_keys=True),
        "gold_source_hidden_from_method": "true",
        "uses_gold_source_for_construction": "true",
        "question": sample.get("question", ""),
        "answer": sample.get("answer", ""),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    qtype = Counter(r["question_type"] for r in rows)
    stype = Counter(r["stress_type"] for r in rows)
    injected = sum(int(r["num_injected_conflicts"] or 0) for r in rows)
    lines = ["# Mixed-Stress Metadata Manifest Summary", ""]
    lines.append(f"n = {len(rows)}")
    lines.append(f"total_injected_conflicts = {injected}")
    lines.append("")
    lines.append("## By Question Type")
    lines.append("")
    lines.append("| Question type | Count |")
    lines.append("| --- | ---: |")
    for key, value in sorted(qtype.items()):
        lines.append(f"| {key} | {value} |")
    lines.append("")
    lines.append("## By Stress Type")
    lines.append("")
    lines.append("| Stress type | Count |")
    lines.append("| --- | ---: |")
    for key, value in sorted(stype.items()):
        lines.append(f"| {key} | {value} |")
    lines.append("")
    lines.append("Notes:")
    lines.append("- Gold source ids are included only for diagnostics and are hidden from deployable methods.")
    lines.append("- Current metadata is a manifest over the frozen stress file, not a full reconstruction script.")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl",
    )
    parser.add_argument(
        "--output_csv",
        default="results/paper_validation/mixed_stress_metadata_manifest.csv",
    )
    parser.add_argument(
        "--output_md",
        default="results/paper_validation/mixed_stress_metadata_manifest_summary.md",
    )
    args = parser.parse_args()

    rows = [row_for_sample(s) for s in iter_jsonl(Path(args.input))]
    write_csv(Path(args.output_csv), rows)
    write_summary(Path(args.output_md), rows)
    print(f"[saved] {args.output_csv} rows={len(rows)}")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
