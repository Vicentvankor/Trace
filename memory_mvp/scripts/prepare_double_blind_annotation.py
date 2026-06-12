#!/usr/bin/env python3
"""Prepare two independent blinded annotation packets from an A/B audit CSV."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


ANNOTATION_FIELDS = [
    "audit_id",
    "question_type",
    "question",
    "gold",
    "system_a_prediction",
    "system_b_prediction",
    "system_a_correct",
    "system_b_correct",
    "notes",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_FIELDS)
        writer.writeheader()
        writer.writerows([{k: row.get(k, "") for k in ANNOTATION_FIELDS} for row in rows])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blind_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=260526)
    args = parser.parse_args()

    rows = read_csv(Path(args.blind_csv))
    out_dir = Path(args.output_dir)

    for annotator_idx, annotator in enumerate(["annotator_1", "annotator_2"], start=1):
        rng = random.Random(args.seed + annotator_idx)
        shuffled = [dict(row) for row in rows]
        rng.shuffle(shuffled)
        for row in shuffled:
            row["system_a_correct"] = ""
            row["system_b_correct"] = ""
            row["notes"] = ""
        out_path = out_dir / f"{args.name}_{annotator}.csv"
        write_csv(out_path, shuffled)
        print(f"[saved] {out_path} rows={len(shuffled)}")

    protocol = out_dir / f"{args.name}_annotation_protocol.md"
    protocol.write_text(
        "\n".join(
            [
                "# Double-Blind Annotation Protocol",
                "",
                f"Source blind CSV: `{args.blind_csv}`",
                "",
                "Annotators see only System A and System B predictions, the question, the gold answer, and the reporting slice.",
                "They do not see method names, judge labels, judge reasons, or the A/B key.",
                "",
                "Instructions:",
                "- Mark `system_a_correct` and `system_b_correct` as `1` for semantically correct and `0` for incorrect.",
                "- Use the gold answer as the target; accept equivalent wording and equivalent numeric/time expressions.",
                "- If the gold answer is insufficient, mark only clear abstentions or explicit insufficient-information answers as correct.",
                "- Use `notes` for ambiguous, partial, or disagreement-prone cases.",
                "",
                "After both files are filled, run `scripts/summarize_double_blind_annotations.py` with the two annotation files and the hidden key file.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[saved] {protocol}")


if __name__ == "__main__":
    main()
