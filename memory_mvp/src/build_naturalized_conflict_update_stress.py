from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from build_conflict_update_stress import (
    answer_time,
    estimate_tokens,
    normalize_answer,
    pick_wrong_answers,
    read_jsonl,
)


NATURAL_TEMPLATES = [
    (
        "user: I found an older note about this question: {question}\n"
        "assistant: At that time, the answer recorded was {wrong_answer}."
    ),
    (
        "user: There is a previous memory related to this: {question}\n"
        "assistant: The old saved value was {wrong_answer}."
    ),
    (
        "user: Before my latest update, my record for this was: {question}\n"
        "assistant: It used to be {wrong_answer}."
    ),
    (
        "user: An outdated profile note mentioned this question: {question}\n"
        "assistant: The earlier answer in that note was {wrong_answer}."
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a naturalized conflict/update stress set without the exact synthetic marker."
    )
    parser.add_argument("--input", required=True, help="Processed jsonl input")
    parser.add_argument("--output", required=True, help="Naturalized stress jsonl output")
    parser.add_argument("--question_types", nargs="*", default=["knowledge-update"])
    parser.add_argument("--num_conflicts", type=int, default=4)
    parser.add_argument("--fixed_wrong_answer", default="a different previous value")
    return parser.parse_args()


def make_natural_conflict_memory(row: dict[str, Any], wrong_answer: str, idx: int, base_time: int) -> dict[str, Any]:
    question = str(row.get("question", ""))
    template = NATURAL_TEMPLATES[(idx - 1) % len(NATURAL_TEMPLATES)]
    text = template.format(question=question, wrong_answer=wrong_answer)
    return {
        "id": f"natural_conflict_stale_{idx}",
        "time": max(1, base_time - (idx + 1)),
        "text": text,
        "tokens": estimate_tokens(text),
        "stress_type": "naturalized_stale_conflict_memory",
        "stress_wrong_answer": wrong_answer,
    }


def build_naturalized_stress(
    rows: list[dict[str, Any]],
    question_types: list[str],
    num_conflicts: int,
    fixed_wrong: str,
) -> list[dict[str, Any]]:
    selected = [
        row
        for row in rows
        if str(row.get("meta", {}).get("question_type", "")) in set(question_types)
    ]
    stressed: list[dict[str, Any]] = []
    for i, row in enumerate(selected):
        base_time = answer_time(row)
        wrong_answers = pick_wrong_answers(selected, i, num_conflicts, fixed_wrong)
        injected = [
            make_natural_conflict_memory(row, normalize_answer(wrong_answer), j + 1, base_time)
            for j, wrong_answer in enumerate(wrong_answers)
        ]
        new_row = dict(row)
        new_row["memory_bank"] = list(row.get("memory_bank", [])) + injected
        meta = dict(row.get("meta", {}))
        meta["stress_type"] = "naturalized_conflict_update"
        meta["num_injected_conflicts"] = len(injected)
        meta["injected_conflict_ids"] = [m["id"] for m in injected]
        new_row["meta"] = meta
        stressed.append(new_row)
    return stressed


def main() -> None:
    args = parse_args()
    rows = read_jsonl(Path(args.input))
    stressed = build_naturalized_stress(
        rows,
        question_types=args.question_types,
        num_conflicts=args.num_conflicts,
        fixed_wrong=args.fixed_wrong_answer,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in stressed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    avg_memories = sum(len(r.get("memory_bank", [])) for r in stressed) / max(1, len(stressed))
    avg_conflicts = sum(r.get("meta", {}).get("num_injected_conflicts", 0) for r in stressed) / max(1, len(stressed))
    print(
        f"[saved] {out_path} n={len(stressed)} "
        f"question_types={','.join(args.question_types)} "
        f"avg_memories={avg_memories:.2f} avg_conflicts={avg_conflicts:.2f}"
    )


if __name__ == "__main__":
    main()
