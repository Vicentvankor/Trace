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
from retrieval.selectors import select_multi_session_chain_evidence_token_budget, select_relevance_token_budget
from src.dataset_loader import MemoryItem, Sample, load_dataset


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
    "can",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
}


MULTI_PROMPT = """You are a precise reader over a compiled multi-session evidence chain.

The chain groups candidate evidence by source/session. Answer the question by selecting the rows that match the requested object, scope, and operation.

Rules:
1. Use only user-specific evidence, not generic assistant advice or examples.
2. For count/list questions, count distinct matching items/events after merging duplicates.
3. For total/difference/duration questions, compute only from rows that satisfy the exact scope.
4. If the chain has partial but sufficient evidence, answer with the best supported short answer.
5. Say INSUFFICIENT only when no usable evidence exists.

[Compiled Multi-Session Evidence Chain]
{schema}

[Question]
{question}

Answer with a short final answer only."""


LOCOMO_PROMPT = """You are a precise reader over a compiled entity-event memory chain.

The chain lists conversation events by source session and participant. Answer the question by following the relevant entity/event links.

Rules:
1. Prefer direct events involving the entities named or implied by the question.
2. For multi-hop questions, connect the minimum necessary events across sessions.
3. Ignore generic social chatter unless it explains the answer.
4. If the chain has partial but sufficient evidence, answer with the best supported short answer.
5. Say INSUFFICIENT only when no usable evidence exists.

[Compiled Entity-Event Chain]
{schema}

[Question]
{question}

Answer with a short final answer only."""


LOCOMO_HOP_PROMPT = """You are a precise multi-hop memory reasoner.

Use the conversation evidence to build a small relation graph, then answer the question.

Internal reasoning procedure:
1. Identify the target person/entity in the question.
2. Extract relation tuples from the evidence:
   (subject/person, relation/action/preference/trait, object/value, time/session, evidence).
3. Link the minimum necessary tuples into a hop chain.
4. For "would likely" questions, infer the likely answer only from the linked tuples.
5. For yes/no questions, answer yes/no plus a short reason.
6. For attribute questions, answer only the requested attributes.

Important:
- Do not use generic social filler unless it explains the answer.
- Do not over-refuse. If evidence supports a likely answer, answer it.
- If there is truly no relevant evidence, answer INSUFFICIENT.

[Evidence Sources]
{schema}

[Question]
{question}

Answer with a short final answer only."""


LOCOMO_INFERENCE_PROMPT = """You are a precise reader for inferential long-term memory questions.

The evidence may not state the final answer verbatim. Many questions ask for a likely conclusion, a trait, preference, or counterfactual judgment. Infer only from the evidence.

Decision rules:
1. For "would", "would likely", "be considered", and counterfactual questions, answer with the most likely yes/no conclusion plus a short evidence-based reason.
2. For trait/personality questions, infer concise traits from repeated actions, goals, and reactions in the evidence.
3. For career/preference/identity questions, distinguish the target person from the conversation partner.
4. Use INSUFFICIENT only when the evidence says almost nothing relevant about the target person or attribute.
5. Do not copy generic social praise unless it directly supports the requested conclusion.

[Evidence Sources]
{schema}

[Question]
{question}

Answer with a short final answer only."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run schema-chain readers for schema_miss experiments.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--fallback_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument(
        "--schema",
        choices=[
            "multi_session_chain_v2",
            "locomo_entity_event_chain",
            "locomo_hop_graph",
            "locomo_inference_chain",
        ],
        required=True,
    )
    parser.add_argument("--target", choices=["longmemeval_multi_session", "locomo_multi_hop"], required=True)
    parser.add_argument("--selection", choices=["fallback", "selector", "oracle_sources"], default="fallback")
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--max_output_tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def tokenize(text: object) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_tokens(text: object) -> set[str]:
    return {tok for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 2}


def split_sentences(text: object) -> list[str]:
    compact = " ".join(str(text).split())
    if not compact:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\s+(?=(?:[A-Z][a-z]+ \(D\d+:\d+\)|user:|assistant:))", compact)
    return [part.strip() for part in parts if part.strip()]


def is_target(sample: Sample, target: str) -> bool:
    if target == "longmemeval_multi_session":
        return str(sample.meta.get("question_type", "")) == "multi-session"
    if target == "locomo_multi_hop":
        return str(sample.meta.get("locomo_category", "")) == "3"
    return False


def memory_by_id(sample: Sample) -> dict[str, MemoryItem]:
    return {memory.id: memory for memory in sample.memory_bank}


def fallback_selected(sample: Sample, fallback_row: dict[str, Any] | None) -> list[MemoryItem]:
    if not fallback_row:
        return []
    by_id = memory_by_id(sample)
    ids = [str(x) for x in fallback_row.get("composed_memory_ids") or fallback_row.get("selected_memory_ids") or []]
    return [by_id[mid] for mid in ids if mid in by_id]


def source_id(memory_id: object) -> str:
    text = str(memory_id)
    if "__chunk_" in text:
        return text.split("__chunk_", 1)[0]
    return text


def oracle_source_selected(sample: Sample) -> list[MemoryItem]:
    answer_sources = {str(x) for x in sample.meta.get("answer_session_ids", [])}
    if not answer_sources:
        return []
    selected: list[MemoryItem] = []
    for memory in sample.memory_bank:
        mid = str(memory.id)
        if mid in answer_sources or source_id(mid) in answer_sources:
            selected.append(memory)
    return sorted(selected, key=lambda memory: memory.time)


def select_for_schema(
    sample: Sample,
    fallback_row: dict[str, Any] | None,
    schema: str,
    budget: int,
    selection: str,
) -> list[MemoryItem]:
    if selection == "oracle_sources":
        selected = oracle_source_selected(sample)
        if selected:
            return selected
    if selection == "fallback":
        selected = fallback_selected(sample, fallback_row)
        if selected:
            return selected
    if schema == "multi_session_chain_v2":
        return select_multi_session_chain_evidence_token_budget(sample.memory_bank, sample.question, budget)
    return select_relevance_token_budget(sample.memory_bank, sample.question, budget)


def operation_hint(question: str) -> str:
    q = question.lower()
    if re.search(r"\bhow much more\b|\bdifference\b|\bcompared to\b|\bpercentage\b", q):
        return "difference"
    if re.search(r"\bhow much total\b|\btotal (?:amount|money|cost)\b|\bin total\b", q):
        return "sum"
    if re.search(r"\bwhich\b.*\b(most|highest|largest|least|lowest|smallest)\b", q):
        return "argmax"
    if re.search(r"\bhow many (?:days|weeks|months|years|hours)\b|\bhow long\b", q):
        return "duration"
    if re.search(r"\bhow many\b|\bnumber of\b|\btotal number\b", q):
        return "count"
    return "lookup"


def value_spans(text: str) -> str:
    money = re.findall(r"\$\s*[0-9][0-9,]*(?:\.\d+)?", text)
    nums = re.findall(
        r"\b\d+(?::\d+)?(?:\.\d+)?\s*(?:days?|weeks?|months?|years?|hours?|items?|projects?|plants?|miles?|episodes?|people|%)?\b",
        text,
        flags=re.IGNORECASE,
    )
    dates = re.findall(
        r"\b(?:\d{1,2}[/.-]\d{1,2}(?:[/.-]\d{2,4})?|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}|"
        r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|yesterday|last\s+\w+)\b",
        text,
        flags=re.IGNORECASE,
    )
    values = money + nums + dates
    return ", ".join(dict.fromkeys(v.strip() for v in values if v.strip()).keys())[:120]


def user_specific(sent: str) -> bool:
    return bool(
        re.search(
            r"\b(user:|I\b|I'm\b|I've\b|I'll\b|my\b|me\b|we\b|we've\b|our\b|"
            r"[A-Z][a-z]+ \(D\d+:\d+\):)",
            sent,
        )
    )


def generic_or_advice(sent: str) -> bool:
    return bool(
        re.search(
            r"\b(assistant:|you can|you should|i recommend|here are|for example|generic|options include|"
            r"try searching|some tips|would recommend)\b",
            sent,
            re.IGNORECASE,
        )
    )


def multi_session_schema(sample: Sample, memories: list[MemoryItem], max_rows: int = 36) -> str:
    q_tokens = content_tokens(sample.question)
    op = operation_hint(sample.question)
    rows: list[tuple[float, int, str, str, str, str, str, str]] = []
    for memory in memories:
        sentences = split_sentences(memory.text)
        for idx, sent in enumerate(sentences):
            s_tokens = content_tokens(sent)
            overlap = sorted(q_tokens & s_tokens)
            values = value_spans(sent)
            personal = user_specific(sent)
            generic = generic_or_advice(sent)
            if not overlap and not values:
                continue
            if generic and len(overlap) < 3:
                continue
            start, end = max(0, idx - 1), min(len(sentences), idx + 2)
            context = " ".join(sentences[start:end])[:560]
            role = "candidate"
            if generic:
                role = "exclude_generic"
            elif values and personal:
                role = "include_if_object_matches"
            elif personal:
                role = "context_link"
            score = 3.0 * len(overlap) + (2.0 if values else 0.0) + (1.0 if personal else 0.0) - (2.0 if generic else 0.0)
            rows.append((score, memory.time, memory.id, values or "none", ", ".join(overlap[:10]) or "none", role, sent[:260], context))

    rows.sort(key=lambda row: (-row[0], -row[1], row[2]))
    lines = [
        "[Schema]",
        "multi_session_evidence_chain_v2",
        "",
        "[Question Decomposition]",
        f"operation: {op}",
        f"question_terms: {', '.join(sorted(q_tokens))}",
        "",
        "[Evidence Chain Rows]",
        "| row | source_id | t | values | matched_terms | role | candidate_event_or_fact | local_context |",
        "| ---: | --- | ---: | --- | --- | --- | --- | --- |",
    ]
    seen: set[str] = set()
    emitted = 0
    for _score, time_value, mid, values, terms, role, fact, context in rows:
        key = " ".join(context.lower().split())[:220]
        if key in seen:
            continue
        seen.add(key)
        emitted += 1
        lines.append(
            f"| {emitted} | {mid} | {time_value} | {values.replace('|', '/')} | {terms.replace('|', '/')} | "
            f"{role} | {fact.replace('|', '/')} | {context.replace('|', '/')} |"
        )
        if emitted >= max_rows:
            break
    if emitted == 0:
        lines.append("| 0 | none |  | none | none | no_evidence | no candidate evidence extracted | |")
    lines.extend(
        [
            "",
            "[Readout Plan]",
            "1. Filter rows to the exact object/scope in the question.",
            "2. Merge duplicate mentions of the same real-world item/event.",
            "3. Apply the operation from Question Decomposition.",
            "4. Return only the final answer.",
        ]
    )
    return "\n".join(lines)


def speaker(sent: str) -> str:
    match = re.match(r"([A-Z][A-Za-z]+)\s+\(D\d+:\d+\):", sent)
    if match:
        return match.group(1)
    if sent.lower().startswith("user:"):
        return "user"
    if sent.lower().startswith("assistant:"):
        return "assistant"
    return "unknown"


def locomo_entity_event_schema(sample: Sample, memories: list[MemoryItem], max_rows: int = 42) -> str:
    q_tokens = content_tokens(sample.question)
    rows: list[tuple[float, int, str, str, str, str, str, str]] = []
    for memory in memories:
        date = str(getattr(memory, "date", "") or "")
        for sent in split_sentences(memory.text):
            s_tokens = content_tokens(sent)
            overlap = sorted(q_tokens & s_tokens)
            values = value_spans(sent)
            spk = speaker(sent)
            event_cue = bool(
                re.search(
                    r"\b(went|felt|said|told|asked|wanted|decided|helped|shared|remembered|planned|started|finished|"
                    r"bought|visited|attended|worked|volunteered|moved|met|called|texted|showed|sent|made|created)\b",
                    sent,
                    re.IGNORECASE,
                )
            )
            relation_cue = bool(re.search(r"\b(because|after|before|when|so|therefore|reminded|inspired|means|felt|feel)\b", sent, re.IGNORECASE))
            if not overlap and not (event_cue and values):
                continue
            score = 3.0 * len(overlap) + (1.5 if event_cue else 0.0) + (1.0 if relation_cue else 0.0) + (0.5 if values else 0.0)
            role = "entity_event"
            if relation_cue:
                role = "relation_or_reason"
            rows.append((score, memory.time, memory.id, date, spk, values or "none", role, sent[:520]))

    rows.sort(key=lambda row: (-row[0], -row[1], row[2]))
    lines = [
        "[Schema]",
        "locomo_entity_event_chain",
        "",
        "[Question Decomposition]",
        f"question_terms: {', '.join(sorted(q_tokens))}",
        "readout: follow participant/entity events across sessions; connect reasons, preferences, actions, and outcomes.",
        "",
        "[Entity-Event Rows]",
        "| row | source_id | session_time | session_date | speaker | values | role | event_or_relation |",
        "| ---: | --- | ---: | --- | --- | --- | --- | --- |",
    ]
    seen: set[str] = set()
    emitted = 0
    for _score, time_value, mid, date, spk, values, role, event in rows:
        key = " ".join(event.lower().split())[:240]
        if key in seen:
            continue
        seen.add(key)
        emitted += 1
        lines.append(
            f"| {emitted} | {mid} | {time_value} | {date.replace('|', '/')} | {spk} | {values.replace('|', '/')} | "
            f"{role} | {event.replace('|', '/')} |"
        )
        if emitted >= max_rows:
            break
    if emitted == 0:
        lines.append("| 0 | none |  |  |  | none | no_evidence | no candidate event extracted |")
    lines.extend(
        [
            "",
            "[Readout Plan]",
            "1. Identify the entities or participants in the question.",
            "2. Link rows that describe their actions, reasons, feelings, or outcomes.",
            "3. Prefer rows with direct speaker evidence over generic context.",
            "4. Return only the final answer.",
        ]
    )
    return "\n".join(lines)


def locomo_hop_graph_schema(sample: Sample, memories: list[MemoryItem], max_chars_per_source: int = 2600) -> str:
    q_tokens = content_tokens(sample.question)
    lines = [
        "[Schema]",
        "locomo_hop_graph_sources",
        "",
        "[Question Terms]",
        ", ".join(sorted(q_tokens)) or "none",
        "",
        "[Sources]",
    ]
    if not memories:
        lines.append("(none)")
        return "\n".join(lines)

    for idx, memory in enumerate(sorted(memories, key=lambda m: m.time), start=1):
        date = str(getattr(memory, "date", "") or "")
        lines.append(f"Source {idx}: id={memory.id} | session_time={memory.time} | session_date={date}")
        rows: list[str] = []
        for sent in split_sentences(memory.text):
            s_tokens = content_tokens(sent)
            overlap = q_tokens & s_tokens
            has_person = bool(re.match(r"[A-Z][A-Za-z]+ \(D\d+:\d+\):", sent))
            has_relation = bool(
                re.search(
                    r"\b(want|wanted|like|liked|love|loved|prefer|support|supported|because|"
                    r"feel|felt|hope|hoped|plan|planned|goal|dream|career|family|friend|"
                    r"religious|political|patriotic|beach|mountain|music|book|collect|"
                    r"adopt|adoption|counsel|counseling|therapy|volunteer|community)\b",
                    sent,
                    re.IGNORECASE,
                )
            )
            if overlap or has_relation or has_person:
                rows.append(sent)
        if not rows:
            rows = split_sentences(memory.text)[:6]
        text = " ".join(rows)
        if len(text) > max_chars_per_source:
            text = text[: max_chars_per_source - 3].rstrip() + "..."
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def build_schema(sample: Sample, memories: list[MemoryItem], schema: str) -> str:
    if schema == "multi_session_chain_v2":
        return multi_session_schema(sample, memories)
    if schema in {"locomo_hop_graph", "locomo_inference_chain"}:
        return locomo_hop_graph_schema(sample, memories)
    return locomo_entity_event_schema(sample, memories)


def infer_one(
    sample: Sample,
    fallback_row: dict[str, Any] | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    selected = select_for_schema(sample, fallback_row, args.schema, args.budget, args.selection)
    schema_text = build_schema(sample, selected, args.schema)
    if args.schema == "multi_session_chain_v2":
        prompt_template = MULTI_PROMPT
    elif args.schema == "locomo_hop_graph":
        prompt_template = LOCOMO_HOP_PROMPT
    elif args.schema == "locomo_inference_chain":
        prompt_template = LOCOMO_INFERENCE_PROMPT
    else:
        prompt_template = LOCOMO_PROMPT
    prompt = prompt_template.format(
        schema=schema_text,
        question=sample.question,
    )
    client = DeepSeekClient(model=args.model, max_retries=args.request_retries, retry_base_delay=args.request_retry_base)
    started = time.perf_counter()
    try:
        resp = client.chat(prompt, temperature=0.0, max_tokens=args.max_output_tokens)
        prediction = resp.answer.strip()
        error = ""
    except Exception as exc:
        prediction = str((fallback_row or {}).get("prediction", "__ERROR__"))
        error = repr(exc)
    latency_ms = (time.perf_counter() - started) * 1000.0
    return {
        **dict(fallback_row or {}),
        "qid": sample.qid,
        "question": sample.question,
        "gold": sample.answer,
        "prediction": prediction,
        "method": args.schema,
        "budget": str(args.budget),
        "budget_mode": "token",
        "selected_memory_ids": [memory.id for memory in selected],
        "composed_memory_ids": [memory.id for memory in selected],
        "num_selected": len(selected),
        "selected_memory_tokens": sum(memory.tokens for memory in selected),
        "raw_selected_memory_tokens": sum(memory.tokens for memory in selected),
        "rendered_memory_tokens": max(1, len(schema_text.split())),
        "estimated_input_tokens": max(1, len(schema_text.split())) + max(1, len(sample.question.split())) + 140,
        "latency_ms": round(latency_ms, 3),
        "model": args.model,
        "question_type": str(sample.meta.get("question_type", "")),
        "locomo_category": str(sample.meta.get("locomo_category", "")),
        "schema_chain_used": True,
        "schema_chain_info": {
            "schema": args.schema,
            "target": args.target,
            "selection": args.selection,
            "error": error,
        },
    }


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
    samples = [sample for sample in load_dataset(args.data) if is_target(sample, args.target)]
    if args.limit > 0:
        samples = samples[: args.limit]
    fallback = load_jsonl_map(Path(args.fallback_predictions))
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    total = len(samples)
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
        futures = [ex.submit(infer_one, sample, fallback.get(sample.qid), args) for sample in samples]
        done = 0
        progress(args.schema, done, total, started)
        for fut in as_completed(futures):
            rows.append(fut.result())
            done += 1
            progress(args.schema, done, total, started)
    print()

    rows.sort(key=lambda row: str(row.get("qid", "")))
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {out_path}")
    print(f"schema={args.schema} target={args.target} rows={len(rows)}")


if __name__ == "__main__":
    main()
