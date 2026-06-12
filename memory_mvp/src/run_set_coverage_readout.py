#!/usr/bin/env python3
"""Set-valued readout over a rate-constrained evidence snippet code.

This diagnostic targets a remaining LoCoMo failure mode that is still aligned
with TRACE's information-compression view: set/list questions need coverage of
multiple value-bearing snippets, not just the single most similar memory.  The
operator is label-free.  It uses only the question and memory bank to build a
small snippet code, then replaces the fallback answer only when the decoded set
is high-confidence and more informative than the fallback.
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


SET_HEAD_RE = re.compile(
    r"^\s*(what|which|where)\b",
    flags=re.IGNORECASE,
)
EXCLUDE_RE = re.compile(
    r"\b("
    r"when|what date|what time|how many|how much|how long|why|would|"
    r"is it likely|does .+ likely|total|average|what is the order|order of|"
    r"order from first to last|first to last|in order|starting from the earliest|"
    r"from earliest|earliest"
    r")\b",
    flags=re.IGNORECASE,
)
SET_SIGNAL_RE = re.compile(
    r"\b("
    r"activities|events|books|items|cities|places|locations|types|kinds|symbols|"
    r"instruments|artists|bands|shelters|attributes|traits|hobbies|sports|"
    r"foods|restaurants|movies|shows|podcasts|classes|workshops|projects|"
    r"has|have|seen|visited|read|bought|participated|attended|volunteer"
    r")\b",
    flags=re.IGNORECASE,
)

STOPWORDS = {
    "a",
    "about",
    "after",
    "all",
    "and",
    "are",
    "around",
    "been",
    "besides",
    "did",
    "do",
    "does",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "kind",
    "like",
    "many",
    "me",
    "might",
    "my",
    "of",
    "on",
    "or",
    "recently",
    "the",
    "to",
    "type",
    "what",
    "where",
    "which",
    "with",
}

SEMANTIC_EXPANSIONS = {
    "artist": {"artist", "artists", "band", "bands", "concert", "music", "musical", "singer", "song", "songs"},
    "band": {"artist", "artists", "band", "bands", "concert", "music", "musical", "singer", "song", "songs"},
    "book": {"book", "books", "read", "reading", "novel", "novels", "author"},
    "shelter": {"shelter", "shelters", "volunteer", "volunteered", "volunteering"},
    "camp": {"camp", "camped", "camping", "beach", "mountain", "mountains", "forest"},
    "city": {"city", "cities", "visited", "travel", "trip", "went"},
    "event": {"event", "events", "attended", "participated", "conference", "parade", "workshop", "program"},
    "instrument": {"instrument", "instruments", "play", "plays", "played", "violin", "clarinet", "guitar", "piano"},
    "activity": {"activity", "activities", "does", "done", "partake", "hobby", "hobbies"},
    "symbol": {"symbol", "symbols", "flag", "transgender", "rainbow"},
    "item": {"item", "items", "bought", "purchased", "buy", "bought"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run set-coverage readout over TRACE fallback predictions.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--max_output_tokens", type=int, default=320)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--snippet_budget", type=int, default=5200, help="Approximate character budget for evidence snippets.")
    parser.add_argument(
        "--decoder_profile",
        choices=["standard", "strict_modifiers"],
        default="standard",
        help="Strict mode preserves question modifiers and avoids broad set over-expansion.",
    )
    parser.add_argument(
        "--override_policy",
        choices=["conservative", "always_supported", "strict_repair"],
        default="conservative",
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


def normalized(text: Any) -> str:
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


def content_tokens(question: str) -> set[str]:
    out = {stem(t) for t in tokens(question) if len(t) > 2 and t not in STOPWORDS}
    expanded = set(out)
    for token in out:
        for key, values in SEMANTIC_EXPANSIONS.items():
            if token == key or token in values:
                expanded.update(stem(v) for v in values)
    return expanded


def is_set_question(question: str) -> bool:
    q = question.strip().lower()
    if not SET_HEAD_RE.search(q):
        return False
    if EXCLUDE_RE.search(q):
        return False
    if SET_SIGNAL_RE.search(q):
        return True
    # "What did X research?" and similar single-slot extraction questions are
    # still set-code compatible because the useful evidence is a value-bearing
    # snippet rather than a temporal or arithmetic operator.
    return bool(re.search(r"^\s*what\s+(did|does|do|is|are)\b", q))


def split_units(memory: MemoryItem) -> list[str]:
    units: list[str] = []
    for raw in re.split(r"\n+", memory.text):
        text = " ".join(raw.split()).strip()
        if not text:
            continue
        if len(text) > 420:
            parts = re.split(r"(?<=[.!?])\s+", text)
            units.extend(p.strip() for p in parts if p.strip())
        else:
            units.append(text)
    return units


def unit_score(question_terms: set[str], unit: str, memory: MemoryItem, used_memories: set[str]) -> float:
    unit_terms = {stem(t) for t in tokens(unit)}
    overlap = question_terms & unit_terms
    score = 2.0 * len(overlap)
    if memory.id not in used_memories:
        score += 0.35
    if re.search(r"\b(image caption|session date)\b", unit, flags=re.IGNORECASE):
        score -= 0.4
    if re.search(r"\b(insufficient|i don't know|not enough)\b", unit, flags=re.IGNORECASE):
        score -= 1.0
    # User/person utterances are usually value-bearing in LoCoMo; assistant
    # praise and generic advice are less useful for set extraction.
    if re.search(r"\b(D\d+:\d+)\):", unit):
        score += 0.2
    return score


def build_snippet_code(sample: Sample, snippet_budget: int) -> tuple[str, list[str], dict[str, Any]]:
    q_terms = content_tokens(sample.question)
    scored: list[tuple[float, int, str, str]] = []
    used: set[str] = set()
    for memory in sample.memory_bank:
        for idx, unit in enumerate(split_units(memory)):
            score = unit_score(q_terms, unit, memory, used)
            if score <= 0:
                continue
            scored.append((score, memory.time * 1000 + idx, memory.id, unit))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    selected: list[tuple[str, str]] = []
    selected_ids: list[str] = []
    used_memories: set[str] = set()
    char_count = 0
    for score, _, memory_id, unit in scored:
        if len(selected) >= 48:
            break
        if memory_id in used_memories and sum(1 for mid, _ in selected if mid == memory_id) >= 3:
            continue
        line = f"- [{memory_id}] {unit}"
        if char_count + len(line) > snippet_budget and selected:
            continue
        selected.append((memory_id, line))
        selected_ids.append(memory_id)
        used_memories.add(memory_id)
        char_count += len(line)
        if char_count >= snippet_budget:
            break
    code = "\n".join(line for _, line in selected)
    info = {
        "question_terms": sorted(q_terms),
        "snippet_count": len(selected),
        "snippet_chars": char_count,
        "source_count": len(set(selected_ids)),
    }
    return code, selected_ids, info


def build_prompt(sample: Sample, snippet_code: str, decoder_profile: str) -> str:
    if decoder_profile == "strict_modifiers":
        profile_rules = """Additional strict decoding rules:
6. Preserve every modifier in the question: person, relationship, time period, location, activity context, and purpose.
7. Do not answer a broader neighboring set. For example, "with family on hikes" is not "all family activities"; "transgender-specific events" is not all LGBTQ events; "plans for summer" is not all future plans.
8. If a snippet supports only a related but broader value, leave it out.
9. Prefer exact quoted values over paraphrases when the requested answer is a book, artist, object, event, symbol, or activity.
10. If the evidence supports only a partial answer, return the partial answer with confidence medium; do not invent missing items."""
    else:
        profile_rules = ""
    return f"""You are a set-valued evidence decoder for a compressed long-term memory code.

Use only the evidence snippets below.  Decode the shortest supported answer to the question.

Rules:
1. If the question asks for multiple values, return every directly supported value you can find.
2. Deduplicate aliases and keep the answer concise.
3. Do not add plausible values that are not directly supported.
4. If no evidence supports an answer, return supported=false.
5. Return JSON only.
{profile_rules}

JSON schema:
{{
  "supported": true,
  "answer": "short answer or comma-separated list",
  "items": ["item 1", "item 2"],
  "evidence": ["source snippet id or short quote"],
  "confidence": "high|medium|low"
}}

Unsupported schema:
{{
  "supported": false,
  "answer": "",
  "items": [],
  "evidence": [],
  "confidence": "low"
}}

Question:
{sample.question}

Evidence snippets:
{snippet_code}
"""


def extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def item_count(text: str) -> int:
    text = re.sub(r"\band\b", ",", text, flags=re.IGNORECASE)
    parts = [p.strip(" .;:") for p in re.split(r"[,/]|\\n|\\d+\\.", text) if p.strip(" .;:")]
    return len({normalized(p) for p in parts if normalized(p) and normalized(p) != "insufficient"})


def parse_response(raw: str) -> tuple[str | None, dict[str, Any]]:
    data = extract_json(raw)
    if not data:
        return None, {"parse_error": True, "raw_response": raw[:2000]}
    supported = bool(data.get("supported"))
    confidence = str(data.get("confidence", "")).lower()
    items = data.get("items") if isinstance(data.get("items"), list) else []
    answer = " ".join(str(data.get("answer") or "").split()).strip()
    if not answer and items:
        answer = ", ".join(" ".join(str(x).split()).strip() for x in items if str(x).strip())
    evidence = data.get("evidence") if isinstance(data.get("evidence"), list) else []
    if not supported or confidence not in {"high", "medium"} or not answer or not evidence:
        return None, {"parse_error": False, **data, "raw_response": raw[:2000]}
    if len(answer) > 260:
        return None, {"parse_error": False, **data, "reason": "answer_too_long", "raw_response": raw[:2000]}
    return answer, {"parse_error": False, **data, "raw_response": raw[:2000]}


def should_override(candidate: str | None, fallback_row: dict[str, Any] | None, policy: str) -> bool:
    if not candidate:
        return False
    base = "" if not fallback_row else str(fallback_row.get("prediction", ""))
    if normalized(base) == normalized(candidate):
        return False
    if policy == "always_supported":
        return True
    if not base or normalized(base) == "insufficient":
        return True
    cand_items = item_count(candidate)
    base_items = item_count(base)
    if policy == "strict_repair":
        if cand_items >= 2 and cand_items >= base_items:
            return True
        if len(candidate.split()) <= 10 and len(base.split()) >= 18:
            return True
        return False
    if cand_items >= 2 and base_items <= 1 and cand_items > base_items:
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
    decoder_profile: str,
    override_policy: str,
) -> dict[str, Any]:
    base = dict(fallback_row or {})
    if not is_set_question(sample.question):
        return {
            **base,
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "trace_set_coverage_readout",
            "set_coverage_used": False,
            "set_coverage_info": {"operator": "unsupported"},
            "question_type": sample.meta.get("question_type", sample.meta.get("locomo_category", "")),
        }

    snippet_code, selected_ids, info = build_snippet_code(sample, snippet_budget)
    if not snippet_code.strip():
        return {
            **base,
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "trace_set_coverage_readout",
            "set_coverage_used": False,
            "set_coverage_info": {"operator": "set_coverage", "reason": "empty_code", **info},
            "question_type": sample.meta.get("question_type", sample.meta.get("locomo_category", "")),
        }
    prompt = build_prompt(sample, snippet_code, decoder_profile)
    try:
        client = DeepSeekClient(model=model, max_retries=request_retries, retry_base_delay=request_retry_base)
        resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
        prediction, parsed = parse_response(resp.answer)
        latency_ms = round(resp.latency_ms, 3)
    except Exception as exc:
        prediction = None
        parsed = {"parse_error": True, "operator_error": repr(exc)}
        latency_ms = 0.0
    use_operator = should_override(prediction, fallback_row, override_policy)
    out = dict(base)
    out.update(
        {
            "qid": sample.qid,
            "question": sample.question,
            "gold": sample.answer,
            "method": "trace_set_coverage_readout",
            "budget": base.get("budget", "4096"),
            "budget_mode": "token",
            "set_coverage_used": use_operator,
            "set_coverage_selected_memory_ids": selected_ids,
            "set_coverage_info": {
                "operator": "set_coverage",
                "candidate_prediction": prediction or "",
                "latency_ms": latency_ms,
                "decoder_profile": decoder_profile,
                "override_policy": override_policy,
                **info,
                **parsed,
            },
            "question_type": sample.meta.get("question_type", sample.meta.get("locomo_category", "")),
        }
    )
    if use_operator and prediction:
        out["prediction"] = prediction
        out["selected_memory_ids"] = selected_ids
        out["composed_memory_ids"] = selected_ids
        out["rendered_memory_tokens"] = max(1, len(snippet_code.split()))
        out["estimated_input_tokens"] = max(1, len(prompt.split()))
    return out


def progress(prefix: str, done: int, total: int, start: float) -> None:
    width = 28
    filled = int(width * done / max(1, total))
    elapsed = time.perf_counter() - start
    print(f"\r{prefix} [{'#' * filled}{'-' * (width - filled)}] {done}/{total} ({100*done/max(1,total):5.1f}%) elapsed={elapsed:.1f}s", end="", flush=True)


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
                args.decoder_profile,
                args.override_policy,
            ): idx
            for idx, sample in enumerate(samples)
        }
        done = 0
        progress("set_coverage", done, len(samples), started)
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
                    "method": "trace_set_coverage_readout",
                    "set_coverage_used": False,
                    "set_coverage_info": {"operator_error": repr(exc)},
                }
            done += 1
            if done == len(samples) or done % 5 == 0:
                progress("set_coverage", done, len(samples), started)
    print()
    used = sum(1 for row in rows if row and row.get("set_coverage_used"))
    supported = sum(
        1
        for row in rows
        if row and (row.get("set_coverage_info") or {}).get("candidate_prediction")
    )
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            if row is not None:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {output_path}")
    print(f"set_coverage_supported={supported} set_coverage_used={used} total={len(rows)}")


if __name__ == "__main__":
    main()
