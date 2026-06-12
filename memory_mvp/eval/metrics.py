from __future__ import annotations

import re
from typing import Dict, Iterable, List


def normalize_text(s: object) -> str:
    if s is None:
        s = ""
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalize_text(pred) == normalize_text(gold) else 0.0


def simple_f1(pred: str, gold: str) -> float:
    p_tokens = normalize_text(pred).split()
    g_tokens = normalize_text(gold).split()
    if not p_tokens and not g_tokens:
        return 1.0
    if not p_tokens or not g_tokens:
        return 0.0
    p_count: Dict[str, int] = {}
    g_count: Dict[str, int] = {}
    for t in p_tokens:
        p_count[t] = p_count.get(t, 0) + 1
    for t in g_tokens:
        g_count[t] = g_count.get(t, 0) + 1
    common = sum(min(p_count.get(t, 0), g_count.get(t, 0)) for t in p_count)
    if common == 0:
        return 0.0
    precision = common / len(p_tokens)
    recall = common / len(g_tokens)
    return (2 * precision * recall) / (precision + recall)


def mean(values: Iterable[float]) -> float:
    vals: List[float] = list(values)
    if not vals:
        return 0.0
    return sum(vals) / len(vals)


def classify_error(gold: str, pred: str) -> str:
    g = normalize_text(gold)
    p = normalize_text(pred)
    if g == p:
        return "correct"
    if g == "insufficient" and p != "insufficient":
        return "insufficient-but-wrong"
    return "other"
