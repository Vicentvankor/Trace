from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_json",
        default="data/benchmarks/longmemeval/longmemeval_oracle.json",
        help="Path to raw LongMemEval json",
    )
    parser.add_argument(
        "--output_jsonl",
        default="data/processed/test.jsonl",
        help="Path to processed jsonl output",
    )
    parser.add_argument("--max_samples", type=int, default=20, help="Use <=0 for all samples")
    parser.add_argument("--offset", type=int, default=0, help="Start index in raw dataset")
    parser.add_argument("--sort_by_date", action="store_true", help="Sort memories by haystack_dates")
    return parser.parse_args()


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def safe_parse_datetime(x: str) -> datetime | None:
    if not x:
        return None
    x = x.strip()
    # Covers most ISO-like date strings.
    for candidate in (x, x.replace("Z", "+00:00")):
        try:
            return datetime.fromisoformat(candidate)
        except ValueError:
            continue
    return None


def session_to_text(session: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for turn in session:
        role = str(turn.get("role", "unknown")).strip().lower()
        content = str(turn.get("content", "")).strip()
        lines.append(f"{role}: {content}")
    return "\n".join(lines).strip()


def build_memories(example: Dict[str, Any], sort_by_date: bool) -> List[Dict[str, Any]]:
    sessions: List[List[Dict[str, Any]]] = example.get("haystack_sessions", [])
    session_ids: List[str] = example.get("haystack_session_ids", [])
    dates: List[str] = example.get("haystack_dates", [])

    indexed: List[Tuple[int, List[Dict[str, Any]], str, str, datetime | None]] = []
    for i, session in enumerate(sessions):
        sid = session_ids[i] if i < len(session_ids) else f"s_{i+1:04d}"
        date_str = dates[i] if i < len(dates) else ""
        indexed.append((i, session, sid, date_str, safe_parse_datetime(date_str)))

    if sort_by_date:
        indexed.sort(key=lambda x: (x[4] is None, x[4] or datetime.max, x[0]))

    memories: List[Dict[str, Any]] = []
    for t, (_, session, sid, date_str, _) in enumerate(indexed, start=1):
        text = session_to_text(session)
        memories.append(
            {
                "id": str(sid),
                "time": t,
                "text": text,
                "tokens": estimate_tokens(text),
                "date": date_str,
            }
        )
    return memories


def main() -> None:
    args = parse_args()
    in_path = Path(args.input_json)
    raw = json.loads(in_path.read_text(encoding="utf-8"))
    start = max(0, int(args.offset))
    if start >= len(raw):
        raise ValueError(f"offset={start} out of range for dataset size={len(raw)}")
    raw = raw[start:]
    if args.max_samples > 0:
        raw = raw[: args.max_samples]

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for ex in raw:
            row = {
                "qid": ex.get("question_id"),
                "question": ex.get("question", ""),
                "answer": ex.get("answer", ""),
                "memory_bank": build_memories(ex, sort_by_date=args.sort_by_date),
                "meta": {
                    "question_type": ex.get("question_type"),
                    "question_date": ex.get("question_date"),
                    "answer_session_ids": ex.get("answer_session_ids", []),
                    "haystack_session_ids": ex.get("haystack_session_ids", []),
                },
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[saved] {out_path} samples={len(raw)} offset={start} sort_by_date={args.sort_by_date}"
    )


if __name__ == "__main__":
    main()
