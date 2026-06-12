from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert session-level memory banks into fixed-size chunk-level memory banks."
    )
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--chunk_tokens", type=int, default=256)
    parser.add_argument("--overlap_tokens", type=int, default=32)
    parser.add_argument(
        "--min_chunk_tokens",
        type=int,
        default=16,
        help="Drop trailing chunks shorter than this unless they are the only chunk.",
    )
    return parser.parse_args()


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def chunk_words(words: List[str], chunk_tokens: int, overlap_tokens: int) -> List[List[str]]:
    if not words:
        return []
    if len(words) <= chunk_tokens:
        return [words]

    chunks: List[List[str]] = []
    step = max(1, chunk_tokens - overlap_tokens)
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_tokens)
        chunks.append(words[start:end])
        if end >= len(words):
            break
        start += step
    return chunks


def chunk_memory(
    memory: Dict[str, Any],
    chunk_tokens: int,
    overlap_tokens: int,
    min_chunk_tokens: int,
) -> List[Dict[str, Any]]:
    text = str(memory.get("text", ""))
    words = text.split()
    chunks = chunk_words(words, chunk_tokens, overlap_tokens)
    if not chunks:
        return []

    source_id = str(memory.get("id", "memory"))
    source_time = int(memory.get("time", 0))
    source_tokens = int(memory.get("tokens", estimate_tokens(text)))
    out: List[Dict[str, Any]] = []

    for idx, chunk in enumerate(chunks):
        if len(chunk) < min_chunk_tokens and len(chunks) > 1:
            continue
        chunk_text = " ".join(chunk)
        row = dict(memory)
        row.update(
            {
                "id": f"{source_id}__chunk_{idx:04d}",
                # Preserve source chronology and chunk order with an integer time.
                "time": source_time * 10000 + idx,
                "text": chunk_text,
                "tokens": estimate_tokens(chunk_text),
                "source_memory_id": source_id,
                "source_time": source_time,
                "source_tokens": source_tokens,
                "chunk_index": idx,
                "num_source_chunks": len(chunks),
            }
        )
        out.append(row)
    return out


def main() -> None:
    args = parse_args()
    if args.chunk_tokens <= 0:
        raise ValueError("--chunk_tokens must be positive")
    if args.overlap_tokens < 0:
        raise ValueError("--overlap_tokens must be non-negative")
    if args.overlap_tokens >= args.chunk_tokens:
        raise ValueError("--overlap_tokens must be smaller than --chunk_tokens")

    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_samples = 0
    total_before = 0
    total_after = 0
    token_before = 0
    token_after = 0

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            old_bank = list(row.get("memory_bank", []))
            new_bank: List[Dict[str, Any]] = []
            for memory in old_bank:
                new_bank.extend(
                    chunk_memory(
                        memory,
                        chunk_tokens=args.chunk_tokens,
                        overlap_tokens=args.overlap_tokens,
                        min_chunk_tokens=args.min_chunk_tokens,
                    )
                )

            new_row = dict(row)
            new_row["memory_bank"] = new_bank
            meta = dict(new_row.get("meta", {}))
            meta["memory_representation"] = "fixed_word_chunks"
            meta["chunk_tokens"] = args.chunk_tokens
            meta["overlap_tokens"] = args.overlap_tokens
            meta["min_chunk_tokens"] = args.min_chunk_tokens
            new_row["meta"] = meta

            fout.write(json.dumps(new_row, ensure_ascii=False) + "\n")

            n_samples += 1
            total_before += len(old_bank)
            total_after += len(new_bank)
            token_before += sum(int(m.get("tokens", estimate_tokens(str(m.get("text", ""))))) for m in old_bank)
            token_after += sum(int(m.get("tokens", estimate_tokens(str(m.get("text", ""))))) for m in new_bank)

    print(
        "[saved] "
        f"{output_path} samples={n_samples} "
        f"avg_memories_before={total_before / max(1, n_samples):.2f} "
        f"avg_memories_after={total_after / max(1, n_samples):.2f} "
        f"avg_tokens_before={token_before / max(1, n_samples):.2f} "
        f"avg_tokens_after={token_after / max(1, n_samples):.2f}"
    )


if __name__ == "__main__":
    main()
