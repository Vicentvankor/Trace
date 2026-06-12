from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List


@dataclass
class MemoryItem:
    id: str
    time: int
    text: str
    tokens: int
    date: str = ""


@dataclass
class Sample:
    qid: str
    question: str
    answer: str
    memory_bank: List[MemoryItem]
    meta: dict[str, Any]


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def load_dataset(path: str) -> List[Sample]:
    samples: List[Sample] = []
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            memory_bank = [
                MemoryItem(
                    id=m["id"],
                    time=int(m["time"]),
                    text=m["text"],
                    tokens=int(m.get("tokens", estimate_tokens(m["text"]))),
                    date=str(m.get("date", "")),
                )
                for m in raw["memory_bank"]
            ]
            samples.append(
                Sample(
                    qid=str(raw["qid"]),
                    question=str(raw["question"]),
                    answer=str(raw["answer"]),
                    memory_bank=memory_bank,
                    meta=dict(raw.get("meta", {})),
                )
            )
    return samples
