from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a LongMemEval-style redundancy overload stress set by "
            "duplicating high-overlap non-answer memories within each sample."
        )
    )
    parser.add_argument("--input", required=True, help="Processed jsonl input")
    parser.add_argument("--output", required=True, help="Stress jsonl output")
    parser.add_argument("--num_redundant", type=int, default=16)
    parser.add_argument(
        "--source_pool",
        type=int,
        default=4,
        help="Number of top non-answer memories to duplicate round-robin.",
    )
    return parser.parse_args()


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def relevance(question: str, memory_text: str) -> float:
    q = set(tokenize(question))
    m = set(tokenize(memory_text))
    if not q or not m:
        return 0.0
    return len(q & m) / max(1, len(q | m))


def read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def clone_memory(memory: Dict, clone_idx: int, new_time: int, score: float) -> Dict:
    clone = dict(memory)
    clone["id"] = f"redundant_{clone_idx}_{clone.get('id')}"
    clone["time"] = new_time
    clone["text"] = (
        "Repeated memory note. This repeats an earlier non-answer conversation.\n"
        + str(memory.get("text", ""))
    )
    clone["tokens"] = int(memory.get("tokens", 0)) + 10
    clone["stress_source_id"] = memory.get("id")
    clone["stress_relevance"] = round(score, 6)
    return clone


def top_non_answer_memories(row: Dict, source_pool: int) -> List[Tuple[float, Dict]]:
    answer_ids = set(str(x) for x in row.get("meta", {}).get("answer_session_ids", []))
    scored: List[Tuple[float, Dict]] = []
    for memory in row.get("memory_bank", []):
        if str(memory.get("id")) in answer_ids:
            continue
        score = relevance(str(row.get("question", "")), str(memory.get("text", "")))
        scored.append((score, memory))
    scored.sort(key=lambda x: (x[0], int(x[1].get("time", 0)), str(x[1].get("id", ""))), reverse=True)
    return scored[: max(1, source_pool)]


def build_stress(rows: List[Dict], num_redundant: int, source_pool: int) -> List[Dict]:
    stressed: List[Dict] = []
    for row in rows:
        max_time = max(int(m.get("time", 0)) for m in row.get("memory_bank", []) or [{"time": 0}])
        sources = top_non_answer_memories(row, source_pool)
        injected: List[Dict] = []
        for i in range(num_redundant):
            if not sources:
                break
            score, memory = sources[i % len(sources)]
            injected.append(clone_memory(memory, i + 1, max_time + i + 1, score))

        new_row = dict(row)
        new_row["memory_bank"] = list(row.get("memory_bank", [])) + injected
        meta = dict(row.get("meta", {}))
        meta["stress_type"] = "redundancy_overload"
        meta["num_injected_redundant"] = len(injected)
        meta["redundant_source_ids"] = [str(m.get("id")) for _, m in sources]
        new_row["meta"] = meta
        stressed.append(new_row)
    return stressed


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.output)
    rows = read_jsonl(in_path)
    stressed = build_stress(rows, args.num_redundant, args.source_pool)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in stressed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    avg_before = sum(len(r.get("memory_bank", [])) for r in rows) / max(1, len(rows))
    avg_after = sum(len(r.get("memory_bank", [])) for r in stressed) / max(1, len(stressed))
    print(
        f"[saved] {out_path} n={len(stressed)} "
        f"avg_memories_before={avg_before:.2f} avg_memories_after={avg_after:.2f}"
    )


if __name__ == "__main__":
    main()
