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
from eval.metrics import classify_error, exact_match, simple_f1
from prompt.template import format_composed_memories
from src.dataset_loader import MemoryItem, Sample, load_dataset
from src.run_baselines import estimate_input_tokens, estimate_memory_tokens, estimate_rendered_memory_tokens


GENERIC_STRICT_PROMPT = """You are given compiled or partially compiled memories and a question.
Answer using only the provided memory evidence.
Only answer "INSUFFICIENT" when there is truly no evidence.
If partial or indirect evidence exists, provide the best supported short answer.

[Memory Evidence]
{evidence}

[Question]
{question}

Answer with a short final answer only."""


NO_MISSING_PROMPT = """You are given compiled or partially compiled memories and a question.
Answer using only the provided memory evidence.
Provide the best supported short answer from the available evidence.

[Memory Evidence]
{evidence}

[Question]
{question}

Answer with a short final answer only."""


PREFERENCE_RECOMMENDATION_PROMPT = """You are given a compact memory profile and a current question about the user's preferences.
Use the memories to answer the current question, not just to describe the user's profile.

Rules:
1. If the question asks for suggestions, tips, what to serve, what to buy, or what to choose, give a concrete personalized recommendation.
2. Ground the recommendation in the user's remembered preferences, constraints, resources, devices, ingredients, brands, or prior plans.
3. Do not output only a generic preference profile.
4. Only answer "INSUFFICIENT" when there is truly no relevant evidence.

[Memories]
{evidence}

[Question]
{question}

Answer with a short personalized recommendation only."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fixed-selection field ablations for compiled evidence.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--source_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--summary_json", default="")
    parser.add_argument(
        "--variant",
        required=True,
        choices=[
            "support_only",
            "no_suppression",
            "no_missing",
            "no_time_order",
            "no_reader_calibration",
            "equal_token_extractive",
            "no_canonical_raw_quotes",
            "randomized_field_names",
            "full_compiled_rerun",
        ],
    )
    parser.add_argument("--method_name", default="")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--request_retries", type=int, default=4)
    parser.add_argument("--request_retry_base", type=float, default=0.8)
    parser.add_argument("--max_output_tokens", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail_fast", action="store_true")
    return parser.parse_args()


def load_source_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("qid", ""))
            if qid:
                rows[qid] = row
    return rows


def load_completed(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            qid = str(row.get("qid", ""))
            if qid and not row.get("request_error"):
                rows[qid] = row
    return rows


def selected_from_source(sample: Sample, source_row: dict[str, Any]) -> list[MemoryItem]:
    by_id = {str(memory.id): memory for memory in sample.memory_bank}
    selected: list[MemoryItem] = []
    missing: list[str] = []
    for mid in source_row.get("selected_memory_ids", []):
        memory = by_id.get(str(mid))
        if memory is None:
            missing.append(str(mid))
            continue
        selected.append(memory)
    if missing:
        source_row["_missing_selected_memory_ids"] = missing
    return selected


def tokens(text: str) -> set[str]:
    stop = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "what",
        "when",
        "where",
        "which",
        "how",
        "many",
        "much",
        "did",
        "does",
        "have",
        "has",
        "was",
        "were",
        "this",
        "that",
        "about",
        "from",
        "into",
        "your",
        "you",
        "my",
        "me",
        "i",
    }
    return {x for x in re.findall(r"[a-z0-9]+", text.lower()) if len(x) > 2 and x not in stop}


def split_sentences(text: str) -> list[str]:
    text = " ".join(str(text).split())
    pieces = re.split(r"(?<=[.!?])\s+", text)
    return [piece.strip() for piece in pieces if piece.strip()]


def support_only_render(selected: list[MemoryItem], question: str, max_rows: int = 18) -> str:
    q = tokens(question)
    rows: list[tuple[float, int, str, str]] = []
    for memory in selected:
        for sentence in split_sentences(memory.text):
            s = tokens(sentence)
            overlap = len(q & s)
            if overlap <= 0:
                continue
            rows.append((float(overlap), memory.time, memory.id, sentence[:520]))
    rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
    lines = [
        "[Generic Support Snippets]",
        "The selected memory IDs are fixed from RC-TCMC, but operation-specific slots, suppression fields, missing-evidence fields, and readout contracts are removed.",
        "",
        "[Question]",
        question,
        "",
        "[Snippets]",
    ]
    if not rows:
        lines.append("(none)")
    else:
        seen: set[str] = set()
        emitted = 0
        for score, time_value, memory_id, sentence in rows:
            key = " ".join(sentence.lower().split())[:200]
            if key in seen:
                continue
            seen.add(key)
            emitted += 1
            lines.append(f"{emitted}. source={memory_id} | t={time_value} | score={score:.1f} | {sentence}")
            if emitted >= max_rows:
                break
    return "\n".join(lines)


def extractive_render(
    selected: list[MemoryItem],
    question: str,
    target_tokens: int,
    max_rows: int = 60,
) -> str:
    q = tokens(question)
    rows: list[tuple[float, int, str, str]] = []
    for memory in selected:
        for sentence in split_sentences(memory.text):
            s = tokens(sentence)
            overlap = len(q & s)
            score = float(overlap) + (0.1 * memory.time)
            if overlap <= 0 and len(sentence.split()) > 18:
                continue
            rows.append((score, memory.time, memory.id, sentence[:520]))
    rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
    lines = [
        "[Equal-Token Extractive Evidence]",
        "The selected memory IDs are fixed. This control keeps raw extracted snippets under the same token target without TRACE slot labels, canonical values, suppression fields, or missing-evidence fields.",
        "",
        "[Question]",
        question,
        "",
        "[Snippets]",
    ]
    emitted = 0
    seen: set[str] = set()
    for _score, time_value, memory_id, sentence in rows:
        key = " ".join(sentence.lower().split())[:220]
        if key in seen:
            continue
        candidate = f"{emitted + 1}. source={memory_id} | t={time_value} | {sentence}"
        if estimate_rendered_memory_tokens("\n".join(lines + [candidate])) > max(80, target_tokens):
            continue
        seen.add(key)
        lines.append(candidate)
        emitted += 1
        if emitted >= max_rows:
            break
    if emitted == 0:
        lines.append("(none)")
    return "\n".join(lines)


def raw_quote_scaffold(selected: list[MemoryItem], question: str, route: str, target_tokens: int) -> str:
    q = tokens(question)
    rows: list[tuple[float, int, str, str]] = []
    for memory in selected:
        sentences = split_sentences(memory.text)
        if not sentences:
            sentences = [memory.text]
        for sentence in sentences:
            s = tokens(sentence)
            overlap = len(q & s)
            if overlap <= 0 and len(rows) > 0:
                continue
            rows.append((float(overlap), memory.time, memory.id, sentence[:640]))
    rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
    lines = [
        "[TRACE Contract Scaffold Without Canonicalized Values]",
        f"contract={route or 'unknown'}",
        "The selected memory IDs and contract are fixed, but canonical slot values are not emitted. Each row is only a raw quote from the selected memories.",
        "",
        "[Question]",
        question,
        "",
        "[Raw Evidence Quotes]",
    ]
    emitted = 0
    seen: set[str] = set()
    for _score, time_value, memory_id, sentence in rows:
        key = " ".join(sentence.lower().split())[:220]
        if key in seen:
            continue
        candidate = f"{emitted + 1}. source={memory_id} | t={time_value} | quote: {sentence}"
        if estimate_rendered_memory_tokens("\n".join(lines + [candidate])) > max(80, target_tokens):
            continue
        lines.append(candidate)
        seen.add(key)
        emitted += 1
    if emitted == 0:
        lines.append("(none)")
    return "\n".join(lines)


def randomize_field_names(text: str) -> str:
    replacements = [
        (r"\[Temporal Fact Snippets\]", "[Section R3]"),
        (r"\[Personal Fact Evidence\]", "[Section R3]"),
        (r"\[Question-Conditioned Evidence Chain\]", "[Section R3]"),
        (r"\[Preference Profile\]", "[Section R3]"),
        (r"\[Assistant Recall Evidence\]", "[Section R3]"),
        (r"\[Candidate User Facts\]", "[Block A]"),
        (r"\[Candidate Evidence Rows\]", "[Block A]"),
        (r"\[Top Temporal Fact Snippets\]", "[Block A]"),
        (r"\[Queried Event Hints\]", "[Block B]"),
        (r"\bdate/time:", "field_a:"),
        (r"\bsource:", "field_b:"),
        (r"\bsource=", "field_b="),
        (r"\bt=", "field_t="),
        (r"\bmatched_terms:", "field_c:"),
        (r"\bmatched_terms=", "field_c="),
        (r"\bcandidate_fact:", "field_d:"),
        (r"\blocal_context:", "field_e:"),
        (r"\bevidence:", "field_d:"),
        (r"\bfact:", "field_d:"),
        (r"\bscore=", "field_s="),
    ]
    out = text
    for pattern, repl in replacements:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    return out


def strip_lines(text: str, deny_patterns: list[str]) -> str:
    deny = [re.compile(pattern, flags=re.IGNORECASE) for pattern in deny_patterns]
    out: list[str] = []
    for line in text.splitlines():
        if any(pattern.search(line) for pattern in deny):
            continue
        out.append(line)
    return "\n".join(out).strip() or "(empty after ablation)"


def remove_suppression(text: str) -> str:
    return strip_lines(
        text,
        [
            r"stale",
            r"superseded",
            r"older",
            r"outdated",
            r"conflict",
            r"avoid",
            r"negative",
            r"distract",
            r"exclude",
            r"ignore",
            r"prefer .* newer",
            r"prefer .* direct",
        ],
    )


def remove_missing(text: str) -> str:
    return strip_lines(
        text,
        [
            r"missing",
            r"insufficient",
            r"not contain",
            r"no evidence",
            r"none extracted",
            r"\(none\)",
        ],
    )


def remove_time_order(text: str) -> str:
    text = re.sub(r"\bt=\d+\b", "t=REMOVED", text)
    text = re.sub(r"\|\s*t\s*\|\s*", "| t_removed | ", text)
    text = re.sub(r"\|\s*\d{1,4}\s*\|", "| REMOVED |", text)
    text = re.sub(
        r"\b(?:19|20)\d{2}[/-]\d{1,2}[/-]\d{1,2}\b",
        "DATE_REMOVED",
        text,
    )
    text = re.sub(
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?\b",
        "DATE_REMOVED",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        "DAY_REMOVED",
        text,
        flags=re.IGNORECASE,
    )
    return text


def source_mode(source_row: dict[str, Any]) -> str:
    return str(
        source_row.get("effective_composition_mode")
        or source_row.get("composition_mode")
        or "chronological"
    )


def render_variant(sample: Sample, source_row: dict[str, Any], selected: list[MemoryItem], variant: str) -> tuple[str, str]:
    mode = source_mode(source_row)
    full = format_composed_memories(selected, sample.question, mode=mode)
    target_tokens = int(float(source_row.get("rendered_memory_tokens") or estimate_rendered_memory_tokens(full)))
    if variant == "support_only":
        return support_only_render(selected, sample.question), GENERIC_STRICT_PROMPT
    if variant == "no_suppression":
        return remove_suppression(full), GENERIC_STRICT_PROMPT
    if variant == "no_missing":
        return remove_missing(full), NO_MISSING_PROMPT
    if variant == "no_time_order":
        return remove_time_order(full), GENERIC_STRICT_PROMPT
    if variant == "no_reader_calibration":
        return full, GENERIC_STRICT_PROMPT
    if variant == "equal_token_extractive":
        return extractive_render(selected, sample.question, target_tokens=target_tokens), GENERIC_STRICT_PROMPT
    if variant == "no_canonical_raw_quotes":
        return raw_quote_scaffold(
            selected,
            sample.question,
            str(source_row.get("heuristic_route_label", "")),
            target_tokens=target_tokens,
        ), GENERIC_STRICT_PROMPT
    if variant == "randomized_field_names":
        return randomize_field_names(full), GENERIC_STRICT_PROMPT
    if variant == "full_compiled_rerun":
        route = str(source_row.get("heuristic_route_label", ""))
        if route == "single-session-preference":
            return full, PREFERENCE_RECOMMENDATION_PROMPT
        return full, GENERIC_STRICT_PROMPT
    raise ValueError(f"unsupported variant: {variant}")


def mock_answer(sample: Sample) -> str:
    if sample.answer == "INSUFFICIENT":
        return "INSUFFICIENT"
    return sample.answer if abs(hash((sample.qid, "field-ablation"))) % 10 < 7 else "INSUFFICIENT"


def infer_one(sample: Sample, source_row: dict[str, Any], client: DeepSeekClient | None, args: argparse.Namespace) -> dict[str, Any]:
    selected = selected_from_source(sample, source_row)
    rendered, template = render_variant(sample, source_row, selected, args.variant)
    prompt = template.format(evidence=rendered, question=sample.question)
    if args.mock:
        pred = mock_answer(sample)
        latency_ms = 1.0
    else:
        if client is None:
            raise RuntimeError("client required unless --mock is used")
        resp = client.chat(prompt, temperature=0.0, max_tokens=args.max_output_tokens)
        pred = resp.answer
        latency_ms = resp.latency_ms
    em = exact_match(pred, sample.answer)
    f1 = simple_f1(pred, sample.answer)
    return {
        "qid": sample.qid,
        "method": args.method_name or f"field_ablation_{args.variant}",
        "variant": args.variant,
        "budget": str(source_row.get("budget", "")),
        "budget_mode": str(source_row.get("budget_mode", "")),
        "question": sample.question,
        "gold": sample.answer,
        "prediction": pred,
        "selected_memory_ids": [memory.id for memory in selected],
        "source_selected_memory_ids": source_row.get("selected_memory_ids", []),
        "num_selected": len(selected),
        "selected_memory_tokens": estimate_memory_tokens(selected),
        "raw_selected_memory_tokens": estimate_memory_tokens(selected),
        "rendered_memory_tokens": estimate_rendered_memory_tokens(rendered),
        "estimated_input_tokens": estimate_input_tokens(prompt),
        "latency_ms": round(latency_ms, 3),
        "exact_match": em,
        "f1": round(f1, 4),
        "error_type": classify_error(sample.answer, pred),
        "model": args.model,
        "source_method": source_row.get("method", ""),
        "source_effective_composition_mode": source_mode(source_row),
        "source_effective_prompt_mode": source_row.get("effective_prompt_mode", ""),
        "source_heuristic_route_label": source_row.get("heuristic_route_label", ""),
        "missing_selected_memory_ids": source_row.get("_missing_selected_memory_ids", []),
    }


def error_row(sample: Sample, source_row: dict[str, Any], args: argparse.Namespace, error: Exception) -> dict[str, Any]:
    return {
        "qid": sample.qid,
        "method": args.method_name or f"field_ablation_{args.variant}",
        "variant": args.variant,
        "budget": str(source_row.get("budget", "")),
        "budget_mode": str(source_row.get("budget_mode", "")),
        "question": sample.question,
        "gold": sample.answer,
        "prediction": "__ERROR__",
        "selected_memory_ids": [],
        "source_selected_memory_ids": source_row.get("selected_memory_ids", []),
        "num_selected": 0,
        "selected_memory_tokens": 0,
        "raw_selected_memory_tokens": 0,
        "rendered_memory_tokens": 0,
        "estimated_input_tokens": 0,
        "latency_ms": 0.0,
        "exact_match": 0.0,
        "f1": 0.0,
        "error_type": "request_error",
        "request_error": str(error),
        "model": args.model,
        "source_method": source_row.get("method", ""),
        "source_effective_composition_mode": source_mode(source_row),
        "source_effective_prompt_mode": source_row.get("effective_prompt_mode", ""),
        "source_heuristic_route_label": source_row.get("heuristic_route_label", ""),
        "missing_selected_memory_ids": [],
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def progress(done: int, total: int, prefix: str, width: int = 28) -> str:
    ratio = done / max(1, total)
    filled = int(ratio * width)
    return f"{prefix} [{'#' * filled}{'-' * (width - filled)}] {done}/{total} ({ratio*100:5.1f}%)"


def main() -> None:
    args = parse_args()
    data = load_dataset(args.data)
    source_rows = load_source_rows(Path(args.source_predictions))
    samples = [sample for sample in data if sample.qid in source_rows]
    if args.limit > 0:
        samples = samples[: args.limit]

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and out_path.exists():
        out_path.unlink()
    completed = {} if args.overwrite else load_completed(out_path)
    pending = [(idx, sample) for idx, sample in enumerate(samples) if sample.qid not in completed]

    client = (
        None
        if args.mock
        else DeepSeekClient(
            model=args.model,
            max_retries=args.request_retries,
            retry_base_delay=args.request_retry_base,
        )
    )
    prefix = args.method_name or f"field_ablation_{args.variant}"
    total = len(samples)
    done = len(completed)
    started = time.perf_counter()
    print(progress(done, total, prefix), end="\r", flush=True)
    new_rows: dict[str, dict[str, Any]] = {}
    with out_path.open("a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
            futures = {
                ex.submit(infer_one, sample, source_rows[sample.qid], client, args): (idx, sample)
                for idx, sample in pending
            }
            for fut in as_completed(futures):
                idx, sample = futures[fut]
                try:
                    row = fut.result()
                except Exception as exc:
                    if args.fail_fast:
                        raise
                    row = error_row(sample, source_rows[sample.qid], args, exc)
                new_rows[row["qid"]] = row
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
                done += 1
                print(progress(done, total, prefix), end="\r", flush=True)
    print(f"{progress(total, total, prefix)} elapsed={time.perf_counter() - started:.1f}s")

    all_rows = dict(completed)
    all_rows.update(new_rows)
    ordered = [all_rows[sample.qid] for sample in samples if sample.qid in all_rows]
    summary = {
        "method": args.method_name or f"field_ablation_{args.variant}",
        "variant": args.variant,
        "n": len(ordered),
        "exact_match": round(mean([float(row.get("exact_match", 0.0)) for row in ordered]), 4),
        "f1": round(mean([float(row.get("f1", 0.0)) for row in ordered]), 4),
        "avg_input_tokens": round(mean([float(row.get("estimated_input_tokens", 0.0)) for row in ordered]), 2),
        "avg_rendered_memory_tokens": round(mean([float(row.get("rendered_memory_tokens", 0.0)) for row in ordered]), 2),
        "avg_raw_selected_memory_tokens": round(
            mean([float(row.get("raw_selected_memory_tokens", 0.0)) for row in ordered]), 2
        ),
        "errors": sum(1 for row in ordered if row.get("request_error")),
        "output_jsonl": str(out_path),
        "source_predictions": args.source_predictions,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
