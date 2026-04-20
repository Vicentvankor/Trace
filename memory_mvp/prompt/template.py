from __future__ import annotations

from typing import List

from src.dataset_loader import MemoryItem


PROMPT_TEMPLATE = """You are given a set of past memories and a question.
Answer the question using the memories.
If the memories do not contain enough information, say "INSUFFICIENT".

[Memories]
{selected_memories}

[Question]
{question}

Answer with a short final answer only."""


def format_memories(memories: List[MemoryItem]) -> str:
    if not memories:
        return "(none)"
    lines = [f"- (t={m.time}, id={m.id}) {m.text}" for m in memories]
    return "\n".join(lines)


def build_prompt(memories: List[MemoryItem], question: str) -> str:
    return PROMPT_TEMPLATE.format(selected_memories=format_memories(memories), question=question)
