from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert LoCoMo QA to the unified memory_mvp jsonl format.")
    parser.add_argument("--input_json", default="data/benchmarks/locomo/data/locomo10.json")
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--max_questions", type=int, default=0, help="Use <=0 for all questions.")
    parser.add_argument("--max_conversations", type=int, default=0, help="Use <=0 for all conversations.")
    parser.add_argument("--category", nargs="*", type=int, default=None)
    return parser.parse_args()


def estimate_tokens(text: str) -> int:
    return max(1, len(str(text).split()))


def session_index(key: str) -> int:
    match = re.fullmatch(r"session_(\d+)", key)
    if not match:
        raise ValueError(f"Not a session key: {key}")
    return int(match.group(1))


def session_text(turns: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for turn in turns:
        speaker = str(turn.get("speaker", "speaker")).strip()
        dia_id = str(turn.get("dia_id", "")).strip()
        text = str(turn.get("text", "")).strip()
        prefix = f"{speaker}"
        if dia_id:
            prefix += f" ({dia_id})"
        lines.append(f"{prefix}: {text}")
        caption = str(turn.get("blip_caption", "")).strip()
        if caption:
            lines.append(f"{speaker} image caption: {caption}")
    return "\n".join(lines).strip()


def locomo_evidence_to_sessions(evidence: Any) -> list[str]:
    sessions: list[str] = []
    if not isinstance(evidence, list):
        return sessions
    for item in evidence:
        text = str(item)
        if not text.startswith("D"):
            continue
        day = text[1:].split(":", 1)[0]
        if day.isdigit():
            sid = f"session_{int(day)}"
            if sid not in sessions:
                sessions.append(sid)
    return sessions


def build_memories(conversation: dict[str, Any]) -> list[dict[str, Any]]:
    session_keys = sorted(
        [key for key, value in conversation.items() if re.fullmatch(r"session_\d+", key) and isinstance(value, list)],
        key=session_index,
    )
    memories: list[dict[str, Any]] = []
    for time_value, key in enumerate(session_keys, start=1):
        date = str(conversation.get(f"{key}_date_time", "")).strip()
        text = session_text(conversation[key])
        if date:
            text = f"Session date: {date}\n{text}"
        memories.append(
            {
                "id": key,
                "time": time_value,
                "text": text,
                "tokens": estimate_tokens(text),
                "date": date,
            }
        )
    return memories


def main() -> None:
    args = parse_args()
    rows = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    if args.max_conversations > 0:
        rows = rows[: args.max_conversations]

    categories = set(args.category) if args.category is not None else None
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with output_path.open("w", encoding="utf-8") as f:
        for conv_idx, row in enumerate(rows):
            sample_id = str(row.get("sample_id", f"conv_{conv_idx}"))
            memories = build_memories(row.get("conversation", {}))
            qa_rows = row.get("qa", []) or []
            for qa_idx, qa in enumerate(qa_rows):
                category = qa.get("category")
                if categories is not None and int(category) not in categories:
                    continue
                out = {
                    "qid": f"{sample_id}_qa_{qa_idx:04d}",
                    "question": qa.get("question", ""),
                    "answer": qa.get("answer", ""),
                    "memory_bank": memories,
                    "meta": {
                        "benchmark": "locomo",
                        "sample_id": sample_id,
                        "question_type": "locomo-qa",
                        "locomo_category": category,
                        "evidence": qa.get("evidence", []),
                        "answer_session_ids": locomo_evidence_to_sessions(qa.get("evidence", [])),
                    },
                }
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
                written += 1
                if args.max_questions > 0 and written >= args.max_questions:
                    print(f"[saved] {output_path} samples={written}")
                    return
    print(f"[saved] {output_path} samples={written}")


if __name__ == "__main__":
    main()
