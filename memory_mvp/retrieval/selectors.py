from __future__ import annotations

from typing import List

from src.dataset_loader import MemoryItem


def select_full_context(memory_bank: List[MemoryItem]) -> List[MemoryItem]:
    return sorted(memory_bank, key=lambda m: m.time)


def select_recency_topk(memory_bank: List[MemoryItem], k: int) -> List[MemoryItem]:
    if k <= 0:
        return []
    recent = sorted(memory_bank, key=lambda m: m.time, reverse=True)[:k]
    return sorted(recent, key=lambda m: m.time)
