from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a LongMemEval-style distractor stress set by injecting "
            "lexically similar memories from other questions into each memory bank."
        )
    )
    parser.add_argument("--input", required=True, help="Processed jsonl input")
    parser.add_argument("--output", required=True, help="Stress jsonl output")
    parser.add_argument("--num_distractors", type=int, default=8)
    parser.add_argument(
        "--max_source_per_qid",
        type=int,
        default=3,
        help="Avoid taking all distractors from one source question.",
    )
    parser.add_argument(
        "--min_overlap",
        type=float,
        default=0.0,
        help="Minimum lexical relevance for injected distractors.",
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


def iter_candidate_memories(rows: Iterable[Dict]) -> Iterable[Tuple[str, Dict]]:
    for row in rows:
        qid = str(row["qid"])
        answer_sessions = set(str(x) for x in row.get("meta", {}).get("answer_session_ids", []))
        for memory in row.get("memory_bank", []):
            # Do not leak a source sample's gold answer session as another sample's distractor.
            if str(memory.get("id")) in answer_sessions:
                continue
            yield qid, memory


def build_stress(rows: List[Dict], num_distractors: int, max_source_per_qid: int, min_overlap: float) -> List[Dict]:
    candidates = list(iter_candidate_memories(rows))
    stressed: List[Dict] = []
    for row in rows:
        qid = str(row["qid"])
        max_time = max(int(m.get("time", 0)) for m in row.get("memory_bank", []) or [{"time": 0}])
        scored: List[Tuple[float, str, Dict]] = []
        for source_qid, memory in candidates:
            if source_qid == qid:
                continue
            score = relevance(str(row["question"]), str(memory.get("text", "")))
            if score >= min_overlap:
                scored.append((score, source_qid, memory))

        scored.sort(key=lambda x: (x[0], x[1], str(x[2].get("id", ""))), reverse=True)
        source_counts: Dict[str, int] = {}
        injected: List[Dict] = []
        for score, source_qid, memory in scored:
            if len(injected) >= num_distractors:
                break
            if source_counts.get(source_qid, 0) >= max_source_per_qid:
                continue
            source_counts[source_qid] = source_counts.get(source_qid, 0) + 1
            clone = dict(memory)
            clone["id"] = f"distractor_{source_qid}_{clone.get('id')}"
            clone["time"] = max_time + len(injected) + 1
            clone["stress_source_qid"] = source_qid
            clone["stress_relevance"] = round(score, 6)
            injected.append(clone)

        new_row = dict(row)
        new_row["memory_bank"] = list(row.get("memory_bank", [])) + injected
        meta = dict(row.get("meta", {}))
        meta["stress_type"] = "lexical_distractor_injection"
        meta["num_injected_distractors"] = len(injected)
        meta["distractor_source_qids"] = sorted(source_counts)
        new_row["meta"] = meta
        stressed.append(new_row)
    return stressed


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.output)
    rows = read_jsonl(in_path)
    stressed = build_stress(
        rows,
        num_distractors=args.num_distractors,
        max_source_per_qid=args.max_source_per_qid,
        min_overlap=args.min_overlap,
    )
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
