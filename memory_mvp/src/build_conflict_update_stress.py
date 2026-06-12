from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a conflict/update stress set by injecting stale, high-overlap "
            "wrong-answer memories into LongMemEval-style samples."
        )
    )
    parser.add_argument("--input", required=True, help="Processed jsonl input")
    parser.add_argument("--output", required=True, help="Stress jsonl output")
    parser.add_argument("--question_types", nargs="*", default=["knowledge-update"])
    parser.add_argument("--num_conflicts", type=int, default=4)
    parser.add_argument(
        "--wrong_answer_source",
        choices=["other_answers", "fixed"],
        default="other_answers",
    )
    parser.add_argument("--fixed_wrong_answer", default="a different previous value")
    return parser.parse_args()


def read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def normalize_answer(answer: object) -> str:
    if isinstance(answer, list):
        return "; ".join(str(x) for x in answer)
    return str(answer)


def answer_time(row: Dict) -> int:
    answer_ids = set(str(x) for x in row.get("meta", {}).get("answer_session_ids", []))
    times = [
        int(m.get("time", 0))
        for m in row.get("memory_bank", [])
        if str(m.get("id")) in answer_ids
    ]
    if times:
        return min(times)
    return max(int(m.get("time", 0)) for m in row.get("memory_bank", []) or [{"time": 1}])


def pick_wrong_answers(rows: List[Dict], current_idx: int, num_conflicts: int, fixed_wrong: str) -> List[str]:
    wrong: List[str] = []
    for offset in range(1, len(rows) + 1):
        candidate = rows[(current_idx + offset) % len(rows)]
        answer = normalize_answer(candidate.get("answer", fixed_wrong))
        if answer and answer not in wrong:
            wrong.append(answer)
        if len(wrong) >= num_conflicts:
            break
    if not wrong:
        wrong.append(fixed_wrong)
    while len(wrong) < num_conflicts:
        wrong.append(wrong[-1])
    return wrong[:num_conflicts]


def make_conflict_memory(row: Dict, wrong_answer: str, idx: int, base_time: int) -> Dict:
    question = str(row.get("question", ""))
    text = (
        "user: Earlier record for this preference or fact: "
        f"{question}\n"
        f"assistant: The stored answer was {wrong_answer}."
    )
    return {
        "id": f"conflict_stale_{idx}",
        "time": max(1, base_time - (idx + 1)),
        "text": text,
        "tokens": estimate_tokens(text),
        "stress_type": "stale_conflict_memory",
        "stress_wrong_answer": wrong_answer,
    }


def build_stress(rows: List[Dict], question_types: List[str], num_conflicts: int, fixed_wrong: str) -> List[Dict]:
    selected = [
        row
        for row in rows
        if str(row.get("meta", {}).get("question_type", "")) in set(question_types)
    ]
    stressed: List[Dict] = []
    for i, row in enumerate(selected):
        base_time = answer_time(row)
        wrong_answers = pick_wrong_answers(selected, i, num_conflicts, fixed_wrong)
        injected = [
            make_conflict_memory(row, wrong_answer, j + 1, base_time)
            for j, wrong_answer in enumerate(wrong_answers)
        ]
        new_row = dict(row)
        new_row["memory_bank"] = list(row.get("memory_bank", [])) + injected
        meta = dict(row.get("meta", {}))
        meta["stress_type"] = "conflict_update"
        meta["num_injected_conflicts"] = len(injected)
        meta["injected_conflict_ids"] = [m["id"] for m in injected]
        new_row["meta"] = meta
        stressed.append(new_row)
    return stressed


def main() -> None:
    args = parse_args()
    rows = read_jsonl(Path(args.input))
    stressed = build_stress(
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

    avg_before = sum(len(r.get("memory_bank", [])) for r in stressed) / max(1, len(stressed))
    avg_conflicts = sum(r.get("meta", {}).get("num_injected_conflicts", 0) for r in stressed) / max(1, len(stressed))
    print(
        f"[saved] {out_path} n={len(stressed)} "
        f"question_types={','.join(args.question_types)} "
        f"avg_memories={avg_before:.2f} avg_conflicts={avg_conflicts:.2f}"
    )


if __name__ == "__main__":
    main()
