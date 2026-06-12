from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.deepseek_client import DeepSeekClient
from src.dataset_loader import Sample, load_dataset
from src.run_baselines import normalize_external_route, render_progress


ROUTE_LABELS = [
    "assistant-recall",
    "knowledge-update",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "default",
]


ROUTER_PROMPT = """You are routing a long-term assistant-memory question to an evidence contract.

Use only the question text. Do not use benchmark labels, answers, source ids, or judge outputs.

Choose exactly one route label:
- assistant-recall: asks what the assistant previously said, recommended, suggested, explained, or promised.
- knowledge-update: asks for the current user fact, user property, profile value, or latest updated value.
- single-session-preference: asks for a recommendation/action under user preferences or constraints.
- multi-session: asks for counting, summing, comparing, grouping, or aggregating evidence across sessions.
- temporal-reasoning: asks about dates, elapsed time, before/after order, duration, or event timing.
- default: none of the above is clearly indicated.

Question:
{question}

Return JSON only:
{{"route_label": "<one label>", "route_reason": "<brief reason>"}}"""


FEWSHOT_ROUTER_PROMPT = """You are routing a long-term assistant-memory question to an evidence contract.

Use only the question text. Do not use benchmark labels, answers, source ids, or judge outputs.

Choose exactly one route label:
- assistant-recall: asks what the assistant previously said, recommended, suggested, explained, or promised.
- knowledge-update: asks for the current user fact, user property, profile value, or latest updated value.
- single-session-preference: asks for a recommendation/action under user preferences or constraints.
- multi-session: asks for counting, summing, comparing, grouping, or aggregating evidence across sessions.
- temporal-reasoning: asks about dates, elapsed time, before/after order, duration, or event timing.
- default: none of the above is clearly indicated.

Calibration examples:
{few_shot_examples}

Question:
{question}

Return JSON only:
{{"route_label": "<one label>", "route_reason": "<brief reason>"}}"""


CONTEXTUAL_ROUTER_PROMPT = """You are routing a long-term assistant-memory question to an evidence contract.

Use only the question and candidate memory cues below. Do not use benchmark labels, answers, source ids marked as gold, or judge outputs.
The cues are partial and noisy; they are provided only to identify the operation type, not to answer the question.

Choose exactly one route label:
- assistant-recall: asks what the assistant previously said, recommended, suggested, explained, or promised.
- knowledge-update: asks for the current user fact, user property, profile value, or latest updated value.
- single-session-preference: asks for a recommendation/action under user preferences or constraints.
- multi-session: asks for counting, summing, comparing, grouping, or aggregating evidence across sessions.
- temporal-reasoning: asks about dates, elapsed time, before/after order, duration, or event timing.
- default: none of the above is clearly indicated.

Question:
{question}

Candidate memory cues:
{memory_cues}

Return JSON only:
{{"route_label": "<one label>", "route_reason": "<brief reason>"}}"""


CONTEXTUAL_FEWSHOT_ROUTER_PROMPT = """You are routing a long-term assistant-memory question to an evidence contract.

Use only the question and candidate memory cues below. Do not use benchmark labels, answers, source ids marked as gold, or judge outputs.
The cues are partial and noisy; they are provided only to identify the operation type, not to answer the question.

Choose exactly one route label:
- assistant-recall: asks what the assistant previously said, recommended, suggested, explained, or promised.
- knowledge-update: asks for the current user fact, user property, profile value, or latest updated value.
- single-session-preference: asks for a recommendation/action under user preferences or constraints.
- multi-session: asks for counting, summing, comparing, grouping, or aggregating evidence across sessions.
- temporal-reasoning: asks about dates, elapsed time, before/after order, duration, or event timing.
- default: none of the above is clearly indicated.

Calibration examples:
{few_shot_examples}

Question:
{question}

Candidate memory cues:
{memory_cues}

Return JSON only:
{{"route_label": "<one label>", "route_reason": "<brief reason>"}}"""


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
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
    "with",
}


def route_from_question_type(question_type: str) -> str:
    qtype = str(question_type or "").strip().lower()
    mapping = {
        "single-session-assistant": "assistant-recall",
        "assistant-recall": "assistant-recall",
        "knowledge-update": "knowledge-update",
        "single-session-user": "knowledge-update",
        "user-fact": "knowledge-update",
        "single-session-preference": "single-session-preference",
        "preference": "single-session-preference",
        "multi-session": "multi-session",
        "temporal-reasoning": "temporal-reasoning",
        "temporal": "temporal-reasoning",
    }
    return mapping.get(qtype, "default")


def build_few_shot_examples(path: str, shots_per_label: int) -> str:
    if not path or shots_per_label <= 0:
        return ""
    samples = load_dataset(path)
    by_label: dict[str, list[Sample]] = {label: [] for label in ROUTE_LABELS if label != "default"}
    for sample in samples:
        label = route_from_question_type(str(sample.meta.get("question_type", "")))
        if label in by_label and len(by_label[label]) < shots_per_label:
            by_label[label].append(sample)
    lines: list[str] = []
    for label in ROUTE_LABELS:
        if label == "default":
            continue
        for sample in by_label.get(label, []):
            question = " ".join(sample.question.split())
            lines.append(f"- Q: {question}\n  route_label: {label}")
    return "\n".join(lines)


def tokenize_for_context(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text).lower())
        if len(token) > 2 and token not in STOPWORDS
    }


def truncate_words(text: str, max_words: int) -> str:
    words = str(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + " ..."


def format_memory_cues(sample: Sample, candidate_count: int, words_per_memory: int) -> str:
    q_tokens = tokenize_for_context(sample.question)
    ranked = []
    for memory in sample.memory_bank:
        m_tokens = tokenize_for_context(memory.text)
        overlap = len(q_tokens & m_tokens)
        ranked.append((overlap, int(getattr(memory, "time", 0)), memory))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    blocks: list[str] = []
    for _score, _time, memory in ranked[: max(0, candidate_count)]:
        text = truncate_words(memory.text.replace("\n", " "), words_per_memory)
        blocks.append(f"- time={getattr(memory, 'time', '')}, date={getattr(memory, 'date', '')}: {text}")
    return "\n".join(blocks) if blocks else "(no candidate cues)"


def parse_router_response(text: str) -> tuple[str, str]:
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        route = normalize_external_route(parsed.get("route_label") or parsed.get("route") or "")
        reason = str(parsed.get("route_reason") or parsed.get("reason") or "")
        return route, reason
    except Exception:
        pass

    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            route = normalize_external_route(parsed.get("route_label") or parsed.get("route") or "")
            reason = str(parsed.get("route_reason") or parsed.get("reason") or "")
            return route, reason
        except Exception:
            pass

    lowered = stripped.lower().replace("_", "-")
    for label in ROUTE_LABELS:
        if label in lowered:
            return normalize_external_route(label), stripped[:240]
    return "default", stripped[:240] or "unparseable router response"


def route_one(
    sample: Sample,
    use_mock: bool,
    client: DeepSeekClient | None,
    model: str,
    memory_context: str,
    candidate_count: int,
    words_per_memory: int,
    few_shot_examples: str,
) -> dict[str, Any]:
    if use_mock:
        label = "default"
        reason = "mock route"
        raw = json.dumps({"route_label": label, "route_reason": reason})
        latency_ms = 0.0
    else:
        if client is None:
            raise RuntimeError("DeepSeek client is required unless --mock is used.")
        if memory_context == "candidate_cues" and few_shot_examples:
            prompt = CONTEXTUAL_FEWSHOT_ROUTER_PROMPT.format(
                question=sample.question,
                memory_cues=format_memory_cues(sample, candidate_count, words_per_memory),
                few_shot_examples=few_shot_examples,
            )
        elif memory_context == "candidate_cues":
            prompt = CONTEXTUAL_ROUTER_PROMPT.format(
                question=sample.question,
                memory_cues=format_memory_cues(sample, candidate_count, words_per_memory),
            )
        elif few_shot_examples:
            prompt = FEWSHOT_ROUTER_PROMPT.format(question=sample.question, few_shot_examples=few_shot_examples)
        else:
            prompt = ROUTER_PROMPT.format(question=sample.question)
        resp = client.chat(prompt, temperature=0.0, max_tokens=120)
        label, reason = parse_router_response(resp.answer)
        raw = resp.answer
        latency_ms = resp.latency_ms
    return {
        "qid": sample.qid,
        "question": sample.question,
        "route_label": label,
        "route_reason": reason,
        "raw_response": raw,
        "model": model,
        "latency_ms": round(latency_ms, 3),
        "memory_context": memory_context,
    }


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            qid = str(row.get("qid", ""))
            if qid:
                done.add(qid)
    return done


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--thinking", default="disabled", choices=["disabled", "enabled"])
    parser.add_argument("--reasoning_effort", default="", choices=["", "low", "medium", "high", "max"])
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--request_retries", type=int, default=4)
    parser.add_argument("--request_retry_base", type=float, default=0.8)
    parser.add_argument("--request_timeout", type=float, default=45.0)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--memory_context",
        default="none",
        choices=["none", "candidate_cues"],
        help="Whether the router sees only the question or also short non-gold memory cues.",
    )
    parser.add_argument("--candidate_count", type=int, default=10)
    parser.add_argument("--words_per_memory", type=int, default=35)
    parser.add_argument(
        "--few_shot_from",
        default="",
        help="Optional calibration JSONL; route labels are used only for few-shot router examples.",
    )
    parser.add_argument("--shots_per_label", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    if args.limit > 0:
        samples = samples[: args.limit]
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and out_path.exists():
        out_path.unlink()
    done_qids = load_done(out_path)
    pending_samples = [sample for sample in samples if sample.qid not in done_qids]
    few_shot_examples = build_few_shot_examples(args.few_shot_from, args.shots_per_label)

    client = (
        None
        if args.mock
        else DeepSeekClient(
            model=args.model,
            thinking=args.thinking,
            reasoning_effort=args.reasoning_effort or None,
            max_retries=args.request_retries,
            retry_base_delay=args.request_retry_base,
            request_timeout=args.request_timeout,
        )
    )

    lock = threading.Lock()
    total = len(pending_samples)
    started = time.perf_counter()
    done = 0
    prefix = f"llm-router:{Path(args.data).stem}"
    if not args.no_progress:
        print(
            f"{render_progress(0, total, prefix)} elapsed=0.0s resumed={len(done_qids)} pending={total}",
            flush=True,
        )

    with out_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
        futures = {
            ex.submit(
                route_one,
                sample,
                args.mock,
                client,
                args.model,
                args.memory_context,
                args.candidate_count,
                args.words_per_memory,
                few_shot_examples,
            ): sample.qid
            for sample in pending_samples
        }
        pending = set(futures)
        last_report = started
        while pending:
            completed, pending = wait(pending, timeout=5.0, return_when=FIRST_COMPLETED)
            if not completed:
                if not args.no_progress:
                    elapsed = time.perf_counter() - started
                    print(
                        f"{render_progress(done, total, prefix)} elapsed={elapsed:.1f}s pending={len(pending)}",
                        flush=True,
                    )
                continue
            for fut in completed:
                try:
                    row = fut.result()
                except Exception as exc:
                    qid = futures[fut]
                    row = {
                        "qid": qid,
                        "route_label": "default",
                        "route_reason": "router request error",
                        "raw_response": "",
                        "model": args.model,
                        "latency_ms": 0.0,
                        "route_error": str(exc),
                    }
                with lock:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                done += 1
            if not args.no_progress:
                now = time.perf_counter()
                if done == total or now - last_report >= 1.0:
                    elapsed = now - started
                    print(
                        f"{render_progress(done, total, prefix)} elapsed={elapsed:.1f}s pending={len(pending)}",
                        flush=True,
                    )
                    last_report = now

    if not args.no_progress:
        elapsed = time.perf_counter() - started
        print(f"{render_progress(total, total, prefix)} elapsed={elapsed:.1f}s output={out_path}", flush=True)


if __name__ == "__main__":
    main()
