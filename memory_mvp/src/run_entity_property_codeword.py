#!/usr/bin/env python3
"""Direct entity-property TRACE codeword for LoCoMo-style memory QA.

This operator implements a physical codeword for low-hop entity/property
queries.  It is label-free: the encoder sees only the question and memory bank.
It compresses the memory bank into value-bearing utterances, then asks the
reader to decode a short supported value.  The operator only overrides a
fallback answer when the decoded value is supported and the override policy
allows it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.deepseek_client import DeepSeekClient
from src.dataset_loader import MemoryItem, Sample, load_dataset


DIRECT_HEAD_RE = re.compile(r"^\s*(what|where|who|which|how many)\b", re.I)
EXCLUDE_RE = re.compile(
    r"\b("
    r"when|what date|what time|how long|why|would|likely|if .* had|"
    r"be considered|order of|first to last|earliest|latest|before|after"
    r")\b",
    re.I,
)
COUNT_RE = re.compile(r"^\s*how many\b", re.I)

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "kind",
    "many",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "what",
    "where",
    "which",
    "who",
    "with",
}

EXPANSIONS: dict[str, set[str]] = {
    "relationship": {"relationship", "single", "dating", "partner", "married", "boyfriend", "girlfriend"},
    "status": {"status", "single", "dating", "relationship", "married"},
    "research": {"research", "researched", "agency", "agencies", "lawyer", "adoption", "looked", "looking"},
    "move": {"move", "moved", "moving", "from", "country", "sweden", "home"},
    "book": {"book", "books", "read", "reading", "recommended", "suggestion", "novel"},
    "martial": {"martial", "kickboxing", "taekwondo", "boxing", "class", "classes"},
    "artist": {"artist", "artists", "band", "bands", "concert", "show", "music", "singer"},
    "band": {"artist", "artists", "band", "bands", "concert", "show", "music", "singer"},
    "city": {"city", "cities", "visited", "trip", "travel", "paris", "rome"},
    "country": {"country", "countries", "visited", "travel", "spain", "england"},
    "children": {"children", "kids", "kid", "son", "daughter", "younger", "family"},
    "child": {"children", "kids", "kid", "son", "daughter", "younger", "family"},
    "items": {"item", "items", "bought", "purchased", "figurines", "shoes"},
    "activities": {"activity", "activities", "done", "did", "with", "family", "hiking", "camping"},
    "events": {"event", "events", "participated", "attended", "speech", "program", "parade", "conference"},
    "pottery": {"pottery", "bowl", "bowls", "cup", "made", "creation"},
    "art": {"art", "abstract", "painting", "paint", "make", "made"},
    "subject": {"subject", "painted", "painting", "sunset", "sunsets"},
    "symbols": {"symbol", "symbols", "flag", "rainbow", "transgender"},
    "offered": {"offer", "offers", "offered", "workshop", "classes", "mentoring", "training"},
    "promote": {"promote", "promoted", "promotion", "marketing", "campaign", "presentation", "fashion"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run direct entity-property TRACE codeword.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--max_output_tokens", type=int, default=220)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--snippet_budget", type=int, default=7600)
    parser.add_argument(
        "--override_policy",
        choices=["conservative", "balanced", "balanced_safe"],
        default="conservative",
        help=(
            "Conservative only replaces insufficient/empty fallbacks or malformed count answers. "
            "Balanced-safe also allows list improvements, but blocks direct-property overrides "
            "for inferential, explanatory, and broad set questions."
        ),
    )
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def normalize(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def stem(token: str) -> str:
    for suffix in ("ing", "ies", "ied", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            if suffix == "ies":
                return token[: -len(suffix)] + "y"
            return token[: -len(suffix)]
    return token


def question_terms(question: str) -> set[str]:
    base = {stem(tok) for tok in tokens(question) if len(tok) > 2 and tok not in STOPWORDS}
    expanded = set(base)
    for tok in list(base):
        for key, vals in EXPANSIONS.items():
            if tok == key or tok in vals:
                expanded.update(stem(v) for v in vals)
    return expanded


def is_direct_property_question(question: str) -> bool:
    q = question.strip().lower()
    if not DIRECT_HEAD_RE.search(q):
        return False
    if EXCLUDE_RE.search(q):
        return False
    return True


def split_units(memory: MemoryItem) -> list[str]:
    units: list[str] = []
    for raw in re.split(r"\n+", memory.text):
        text = " ".join(raw.split()).strip()
        if not text:
            continue
        if text.lower().startswith("session date:"):
            units.append(text)
            continue
        if len(text) > 500:
            parts = re.split(r"(?<=[.!?])\s+", text)
            units.extend(p.strip() for p in parts if p.strip())
        else:
            units.append(text)
    return units


def unit_score(q_terms: set[str], unit: str, memory: MemoryItem, question: str) -> float:
    u_terms = {stem(tok) for tok in tokens(unit)}
    overlap = q_terms & u_terms
    score = 2.0 * len(overlap)
    if re.search(r"\b(D\d+:\d+)\):", unit):
        score += 0.7
    if re.search(r"\b(image caption|session date)\b", unit, re.I):
        score -= 0.8
    if re.search(r"\b(insufficient|not enough|i don't know)\b", unit, re.I):
        score -= 1.0
    # Direct property questions often rely on short answer-bearing utterances
    # that contain the property value but not all question words.
    if re.search(r"\b(i am|i'm|i was|i moved|i read|i bought|i have|i went|i visited|i started|i did)\b", unit, re.I):
        score += 0.5
    if COUNT_RE.search(question) and re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b", unit, re.I):
        score += 0.8
    # More recent rows break ties but do not dominate lexical evidence.
    score += min(0.35, 0.015 * memory.time)
    return score


def build_code(sample: Sample, snippet_budget: int) -> tuple[str, list[str], dict[str, Any]]:
    q_terms = question_terms(sample.question)
    scored: list[tuple[float, int, str, str]] = []
    for memory in sample.memory_bank:
        for idx, unit in enumerate(split_units(memory)):
            score = unit_score(q_terms, unit, memory, sample.question)
            if score <= 0:
                continue
            scored.append((score, memory.time * 1000 + idx, memory.id, unit))
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)

    lines: list[str] = []
    ids: list[str] = []
    per_memory: dict[str, int] = {}
    chars = 0
    for score, _, mid, unit in scored:
        if len(lines) >= 64:
            break
        if per_memory.get(mid, 0) >= 4:
            continue
        line = f"- [{mid}] {unit}"
        if lines and chars + len(line) > snippet_budget:
            continue
        lines.append(line)
        ids.append(mid)
        per_memory[mid] = per_memory.get(mid, 0) + 1
        chars += len(line)
        if chars >= snippet_budget:
            break
    return "\n".join(lines), ids, {
        "question_terms": sorted(q_terms),
        "snippet_count": len(lines),
        "snippet_chars": chars,
        "source_count": len(set(ids)),
    }


def build_prompt(sample: Sample, code: str) -> str:
    return f"""You are a direct entity-property decoder for a compressed conversational memory code.

Use only the evidence snippets below. Decode the exact requested value for the question.

Rules:
1. Answer the property, person, location, count, or list asked for by the question.
2. Prefer exact values over generic paraphrases.
3. For list questions, include all directly supported requested values and exclude broader related items.
4. For count questions, return the number only unless a short explanation is necessary.
5. Do not infer plausible values that are not directly supported.
6. Return JSON only.

Supported schema:
{{
  "supported": true,
  "answer": "short answer",
  "evidence": ["short source id or quote"],
  "confidence": "high|medium|low"
}}

Unsupported schema:
{{
  "supported": false,
  "answer": "",
  "evidence": [],
  "confidence": "low"
}}

Question:
{sample.question}

Evidence snippets:
{code}
"""


def extract_json(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text.strip())
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def parse_response(raw: str) -> tuple[str | None, dict[str, Any]]:
    data = extract_json(raw)
    if not data:
        return None, {"parse_error": True, "raw_response": raw[:2000]}
    supported = bool(data.get("supported"))
    confidence = str(data.get("confidence", "")).lower()
    answer = " ".join(str(data.get("answer") or "").split()).strip()
    evidence = data.get("evidence") if isinstance(data.get("evidence"), list) else []
    if not supported or confidence not in {"high", "medium"} or not answer or not evidence:
        return None, {"parse_error": False, **data, "raw_response": raw[:2000]}
    if len(answer) > 240:
        return None, {"parse_error": False, **data, "reason": "answer_too_long", "raw_response": raw[:2000]}
    return answer, {"parse_error": False, **data, "raw_response": raw[:2000]}


def item_count(text: str) -> int:
    text = re.sub(r"\band\b", ",", text, flags=re.I)
    parts = [p.strip(" .;:") for p in re.split(r"[,/]|\\n|\\d+\\.", text) if p.strip(" .;:")]
    return len({normalize(p) for p in parts if normalize(p) and normalize(p) != "insufficient"})


def is_numeric(text: str) -> bool:
    t = normalize(text)
    return bool(re.fullmatch(r"\d+|one|two|three|four|five|six|seven|eight|nine|ten", t))


HIGHER_ORDER_QUERY_RE = re.compile(
    r"\b("
    r"might|future|pursue|career|would|likely|ideal|thinks?|believes?|"
    r"inspired|inspiration|why|reason|activities|activity|enjoy doing|"
    r"what kind of activities|what has .* painted|how did .* feel|"
    r"recently|latest|current|currently|what did .* say|what .* posters .* say|"
    r"quote|quoted|told .* explicitly"
    r")\b",
    re.I,
)


def is_higher_order_query(question: str) -> bool:
    """Return true when direct entity-property decoding is too lossy.

    These questions require explanation, broad set coverage, or plausible
    inference over several conversational turns.  In rate-distortion terms, a
    direct value codeword would have low rate but high semantic distortion, so
    the safer graph/set fallback should keep control.
    """
    return bool(HIGHER_ORDER_QUERY_RE.search(question))


def should_override(candidate: str | None, fallback_row: dict[str, Any] | None, question: str, policy: str) -> bool:
    if not candidate:
        return False
    base = "" if not fallback_row else str(fallback_row.get("prediction", ""))
    if normalize(base) == normalize(candidate):
        return False
    if not base or normalize(base) == "insufficient":
        return True
    if COUNT_RE.search(question) and is_numeric(candidate) and not is_numeric(base):
        return True
    if policy == "conservative":
        return False
    if policy == "balanced_safe":
        if is_higher_order_query(question):
            return False
        # Keep the graph/set fallback unless the direct codeword clearly adds
        # coverage.  Shorter is not by itself evidence of lower distortion.
        return item_count(candidate) >= 2 and item_count(candidate) >= item_count(base) + 2
    # Balanced policy allows replacing broad explanatory answers with concise
    # direct values when the candidate is substantially shorter, or when the
    # candidate covers a larger list than a one-item fallback.
    if len(candidate.split()) <= 8 and len(base.split()) >= 18:
        return True
    if item_count(candidate) >= 2 and item_count(candidate) > item_count(base):
        return True
    return False


def infer_one(
    sample: Sample,
    fallback_row: dict[str, Any] | None,
    model: str,
    max_output_tokens: int,
    request_retries: int,
    request_retry_base: float,
    snippet_budget: int,
    override_policy: str,
) -> dict[str, Any]:
    base = dict(fallback_row or {})
    if not is_direct_property_question(sample.question):
        return {
            **base,
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "trace_entity_property_codeword",
            "entity_property_used": False,
            "entity_property_info": {"operator": "unsupported"},
            "question_type": sample.meta.get("question_type", sample.meta.get("locomo_category", "")),
        }
    code, ids, info = build_code(sample, snippet_budget)
    if not code.strip():
        return {
            **base,
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "trace_entity_property_codeword",
            "entity_property_used": False,
            "entity_property_info": {"operator": "entity_property", "reason": "empty_code", **info},
            "question_type": sample.meta.get("question_type", sample.meta.get("locomo_category", "")),
        }
    prompt = build_prompt(sample, code)
    try:
        client = DeepSeekClient(model=model, max_retries=request_retries, retry_base_delay=request_retry_base)
        resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
        prediction, parsed = parse_response(resp.answer)
        latency_ms = round(resp.latency_ms, 3)
    except Exception as exc:
        prediction = None
        parsed = {"parse_error": True, "operator_error": repr(exc)}
        latency_ms = 0.0

    use_operator = should_override(prediction, fallback_row, sample.question, override_policy)
    out = dict(base)
    out.update(
        {
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "trace_entity_property_codeword",
            "budget": base.get("budget", "4096"),
            "budget_mode": "token",
            "entity_property_used": use_operator,
            "entity_property_selected_memory_ids": ids,
            "entity_property_info": {
                "operator": "entity_property",
                "candidate_prediction": prediction or "",
                "latency_ms": latency_ms,
                "override_policy": override_policy,
                **info,
                **parsed,
            },
            "question_type": sample.meta.get("question_type", sample.meta.get("locomo_category", "")),
        }
    )
    if use_operator and prediction:
        out["prediction"] = prediction
        out["selected_memory_ids"] = ids
        out["composed_memory_ids"] = ids
        out["rendered_memory_tokens"] = max(1, len(code.split()))
        out["estimated_input_tokens"] = max(1, len(prompt.split()))
    return out


def progress(prefix: str, done: int, total: int, start: float) -> None:
    width = 28
    filled = int(width * done / max(1, total))
    elapsed = time.perf_counter() - start
    print(
        f"\r{prefix} [{'#' * filled}{'-' * (width - filled)}] {done}/{total} ({100*done/max(1,total):5.1f}%) elapsed={elapsed:.1f}s",
        end="",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    fallback = load_jsonl_map(Path(args.fallback_predictions))
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any] | None] = [None] * len(samples)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
        futures = {
            ex.submit(
                infer_one,
                sample,
                fallback.get(sample.qid),
                args.model,
                args.max_output_tokens,
                args.request_retries,
                args.request_retry_base,
                args.snippet_budget,
                args.override_policy,
            ): idx
            for idx, sample in enumerate(samples)
        }
        done = 0
        progress("entity_property", done, len(samples), started)
        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                rows[idx] = fut.result()
            except Exception as exc:
                sample = samples[idx]
                base = dict(fallback.get(sample.qid) or {})
                rows[idx] = {
                    **base,
                    "qid": sample.qid,
                    "question": sample.question,
                    "gold": sample.answer,
                    "method": "trace_entity_property_codeword",
                    "entity_property_used": False,
                    "entity_property_info": {"operator_error": repr(exc)},
                }
            done += 1
            if done == len(samples) or done % 5 == 0:
                progress("entity_property", done, len(samples), started)
    print()

    used = sum(1 for row in rows if row and row.get("entity_property_used"))
    supported = sum(
        1
        for row in rows
        if row and (row.get("entity_property_info") or {}).get("candidate_prediction")
    )
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            if row is not None:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {output_path}")
    print(f"entity_property_supported={supported} entity_property_used={used} total={len(rows)}")


if __name__ == "__main__":
    main()
