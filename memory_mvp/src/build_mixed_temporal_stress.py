from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from build_naturalized_conflict_update_stress import build_naturalized_stress


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def relevance(question: str, memory_text: str) -> float:
    q = tokenize(question)
    m = tokenize(memory_text)
    if not q or not m:
        return 0.0
    return len(q & m) / max(1, len(q | m))


def non_answer_candidates(rows: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        answer_ids = set(str(x) for x in row.get("meta", {}).get("answer_session_ids", []))
        for memory in row.get("memory_bank", []):
            if str(memory.get("id")) in answer_ids:
                continue
            out.append((str(row.get("qid")), memory))
    return out


def add_recent_distractors(
    target_rows: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
    num_distractors: int,
    max_source_per_qid: int,
) -> list[dict[str, Any]]:
    candidates = non_answer_candidates(source_rows)
    stressed: list[dict[str, Any]] = []
    for row in target_rows:
        qid = str(row["qid"])
        max_time = max(int(m.get("time", 0)) for m in row.get("memory_bank", []) or [{"time": 0}])
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for source_qid, memory in candidates:
            if source_qid == qid:
                continue
            score = relevance(str(row.get("question", "")), str(memory.get("text", "")))
            scored.append((score, source_qid, memory))
        scored.sort(key=lambda x: (x[0], x[1], str(x[2].get("id", ""))), reverse=True)

        source_counts: dict[str, int] = {}
        injected: list[dict[str, Any]] = []
        for score, source_qid, memory in scored:
            if len(injected) >= num_distractors:
                break
            if source_counts.get(source_qid, 0) >= max_source_per_qid:
                continue
            source_counts[source_qid] = source_counts.get(source_qid, 0) + 1
            clone = dict(memory)
            clone["id"] = f"recent_distractor_{source_qid}_{clone.get('id')}"
            clone["time"] = max_time + len(injected) + 1
            clone["text"] = "Recent but non-answer related memory.\n" + str(clone.get("text", ""))
            clone["tokens"] = int(clone.get("tokens", 0)) + 6
            clone["stress_type"] = "recent_distractor"
            clone["stress_source_qid"] = source_qid
            clone["stress_relevance"] = round(score, 6)
            injected.append(clone)

        new_row = dict(row)
        new_row["memory_bank"] = list(row.get("memory_bank", [])) + injected
        meta = dict(row.get("meta", {}))
        meta["stress_type"] = "recent_distractor"
        meta["num_injected_distractors"] = len(injected)
        meta["distractor_source_qids"] = sorted(source_counts)
        new_row["meta"] = meta
        stressed.append(new_row)
    return stressed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--update_limit", type=int, default=78)
    parser.add_argument("--distractor_limit", type=int, default=78)
    parser.add_argument("--num_conflicts", type=int, default=4)
    parser.add_argument("--num_distractors", type=int, default=8)
    parser.add_argument("--max_source_per_qid", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(Path(args.input))

    update_rows = [
        row for row in rows if row.get("meta", {}).get("question_type") == "knowledge-update"
    ][: args.update_limit]
    update_stress = build_naturalized_stress(
        update_rows,
        question_types=["knowledge-update"],
        num_conflicts=args.num_conflicts,
        fixed_wrong="a different previous value",
    )

    distractor_targets = [
        row
        for row in rows
        if row.get("meta", {}).get("question_type") in {"temporal-reasoning", "multi-session"}
    ][: args.distractor_limit]
    distractor_stress = add_recent_distractors(
        distractor_targets,
        rows,
        num_distractors=args.num_distractors,
        max_source_per_qid=args.max_source_per_qid,
    )

    mixed = update_stress + distractor_stress
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in mixed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[saved] {out} n={len(mixed)} "
        f"update={len(update_stress)} recent_distractor={len(distractor_stress)}"
    )


if __name__ == "__main__":
    main()
