from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.deepseek_client import DeepSeekClient
from eval.metrics import classify_error, exact_match, mean, simple_f1
from prompt.template import build_prompt, compose_memories, format_composed_memories
from retrieval.selectors import (
    select_full_context,
    select_ours_adaptive,
    select_ours_coverage,
    select_ours_memory_temporal,
    select_ours_memory_temporal_adaptive,
    select_ours_min,
    select_ours_query_temporal,
    select_ours_query_temporal_adaptive,
    select_ours_routed_versioned,
    select_ours_routed_versioned_adaptive,
    select_ours_routed_versioned_strict,
    select_ours_routed_versioned_strict_plus,
    select_ours_routed_versioned_strict_plus_token_budget,
    select_ours_score,
    select_ours_sqrt_cost,
    select_ours_temporal,
    select_ours_temporal_adaptive,
    select_ours_temporal_suppress,
    select_ours_temporal_suppress_adaptive,
    select_ours_versioned,
    select_ours_versioned_adaptive,
    select_ours_versioned_strict,
    select_personal_fact_evidence_token_budget,
    select_preference_evidence_token_budget,
    select_preference_session_evidence_adaptive_token_budget,
    select_preference_session_evidence_token_budget,
    select_multi_session_chain_evidence_token_budget,
    select_multi_source_coverage_token_budget,
    select_routed_versioned_latest_evidence,
    select_routed_versioned_latest_evidence_token_budget,
    select_routed_versioned_compact_evidence_token_budget,
    select_recency_topk,
    select_recency_token_budget,
    select_relevance_topk,
    select_relevance_token_budget,
    select_adaptive_stale_filtered_relevance_token_budget,
    select_assistant_recall_evidence_token_budget,
    select_stale_filtered_coverage_token_budget,
    select_stale_filtered_relevance_token_budget,
    select_stale_filtered_relevance_topk,
    select_temporal_pair_completion_evidence_token_budget,
    select_temporal_slot_evidence_token_budget,
    select_trace_rate_distortion_code_token_budget,
    select_trace_rate_distortion_token_budget,
)
from src.compose_adaptive_task_router import (
    classify_contract_policy_v9,
    classify_heuristic_v4,
    classify_heuristic_v5,
    classify_heuristic_v8,
)
from src.dataset_loader import Sample, load_dataset


RoutePredictions = dict[str, tuple[str, str]]


def estimate_text_tokens(text: str) -> int:
    # Keep this dependency-free for reproducible sweeps. This is an approximate
    # whitespace token count, used consistently across rendered prompts.
    return len(str(text).split())


def estimate_input_tokens(prompt: str) -> int:
    return estimate_text_tokens(prompt)


def estimate_rendered_memory_tokens(rendered_memories: str) -> int:
    return estimate_text_tokens(rendered_memories)


def estimate_memory_tokens(memories: List) -> int:
    return int(sum(int(getattr(m, "tokens", 0)) for m in memories))


def source_id_for_memory(memory) -> str:
    source_id = getattr(memory, "source_memory_id", None)
    if source_id:
        return str(source_id)
    mid = str(getattr(memory, "id", ""))
    if "__chunk_" in mid:
        return mid.split("__chunk_", 1)[0]
    return mid


def heuristic_route(sample: Sample) -> Tuple[str, str]:
    route_sample = {
        "question": sample.question,
        "memory_bank": [{"text": m.text} for m in sample.memory_bank],
    }
    return classify_heuristic_v4(route_sample)


def heuristic_route_v2(sample: Sample) -> Tuple[str, str]:
    route_sample = {
        "question": sample.question,
        "memory_bank": [{"text": m.text} for m in sample.memory_bank],
    }
    return classify_heuristic_v5(route_sample)


def heuristic_route_v8(sample: Sample) -> Tuple[str, str]:
    route_sample = {
        "question": sample.question,
        "memory_bank": [{"text": m.text} for m in sample.memory_bank],
    }
    return classify_heuristic_v8(route_sample)


def contract_route_v9(sample: Sample) -> Tuple[str, str]:
    route_sample = {
        "question": sample.question,
        "memory_bank": [{"text": m.text} for m in sample.memory_bank],
    }
    return classify_contract_policy_v9(route_sample)


def route_for_method(sample: Sample, method: str, composition_mode: str = "") -> Tuple[str, str]:
    if method in {"trace_rate_distortion", "trace_rate_distortion_code"}:
        return contract_route_v9(sample)
    if method == "heuristic_routed_bec_v8" or composition_mode == "heuristic_routed_bec_v8":
        return heuristic_route_v8(sample)
    if method in {"heuristic_routed_bec_v2", "heuristic_routed_bec_v3"} or composition_mode in {
        "heuristic_routed_bec_v2",
        "heuristic_routed_bec_v3",
    }:
        return heuristic_route_v2(sample)
    return heuristic_route(sample)


def normalize_external_route(route: object) -> str:
    route_l = str(route or "").strip().lower().replace("_", "-")
    aliases = {
        "assistant": "assistant-recall",
        "assistant-recall": "assistant-recall",
        "single-session-assistant": "assistant-recall",
        "knowledge-update": "knowledge-update",
        "update": "knowledge-update",
        "personal-fact": "knowledge-update",
        "user-fact": "knowledge-update",
        "single-session-user": "knowledge-update",
        "preference": "single-session-preference",
        "recommendation": "single-session-preference",
        "single-session-preference": "single-session-preference",
        "multi-session": "multi-session",
        "aggregation": "multi-session",
        "aggregate": "multi-session",
        "temporal": "temporal-reasoning",
        "temporal-reasoning": "temporal-reasoning",
        "default": "default",
        "other": "default",
        "unknown": "default",
    }
    return aliases.get(route_l, "default")


def load_route_predictions(path: str | Path | None) -> RoutePredictions:
    if not path:
        return {}
    out: RoutePredictions = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("qid", ""))
            if not qid:
                continue
            route = normalize_external_route(
                row.get("route_label")
                or row.get("predicted_route")
                or row.get("route")
                or row.get("label")
                or row.get("prediction")
            )
            reason = str(row.get("route_reason") or row.get("reason") or row.get("raw_response") or "")
            out[qid] = (route, reason)
    return out


def external_route(sample: Sample, route_predictions: RoutePredictions | None) -> Tuple[str, str]:
    if route_predictions and sample.qid in route_predictions:
        return route_predictions[sample.qid]
    return "default", "missing external route prediction"


def select_oracle_answer_sources(sample: Sample, budget: str, budget_mode: str) -> List:
    gold_sources = {str(x) for x in sample.meta.get("answer_session_ids", [])}
    selected = [m for m in sample.memory_bank if source_id_for_memory(m) in gold_sources]
    selected = sorted(selected, key=lambda m: (m.time, m.id))
    if budget == "all":
        return selected
    limit = int(budget)
    if budget_mode == "token":
        out = []
        used = 0
        for memory in selected:
            cost = int(getattr(memory, "tokens", 0))
            if out and used + cost > limit:
                continue
            if not out and cost > limit:
                out.append(memory)
                break
            out.append(memory)
            used += cost
        return out
    return selected[:limit]


def mock_answer(sample: Sample) -> str:
    # Deterministic fallback for local smoke tests.
    if sample.answer == "INSUFFICIENT":
        return "INSUFFICIENT"
    if hash(sample.qid) % 10 < 8:
        return sample.answer
    return "INSUFFICIENT"


COMPACTION_PROMPT = """You are compressing retrieved long-term assistant memories for a downstream answer reader.

Question:
{question}

Retrieved memories:
{memories}

Create a compact evidence summary for answering the question.

Rules:
- Use only information explicitly supported by the retrieved memories.
- Preserve concrete values, dates, time anchors, units, names, and source ids when useful.
- If memories contain conflicting old and new values, state which value is newer and which value is stale.
- If the question requires counting, comparison, duration, or aggregation, list the relevant rows before any conclusion.
- If the retrieved memories do not contain enough evidence, say which required evidence is missing.
- Do not add generic advice or outside knowledge.

Return only the compact evidence summary, not a final answer."""


COMPACTION_ANSWER_PROMPT = """You are given a compact evidence summary derived from past memories and a question.
Answer the question using only the evidence summary.
Only answer "INSUFFICIENT" when the summary states that required evidence is missing or contains no support.

[Compact Evidence Summary]
{summary}

[Question]
{question}

Answer with a short final answer only."""


STRUCTURED_EVIDENCE_COMPILER_PROMPT = """You are a strong LLM evidence compiler baseline for long-term assistant memory.

Question:
{question}

Retrieved memories:
{memories}

Use only the retrieved memories. Build a compact structured evidence object and answer the question.

Return exactly these sections:
[SUPPORT]
- List only memories that directly support the answer. Include concrete values, dates, units, names, and source ids when useful.

[STALE_OR_CONFLICTING]
- List older, superseded, conflicting, duplicate, or topical-but-non-answering memories. If none, write "none".

[MISSING]
- State any required evidence that is missing. If enough evidence is present, write "none".

[REASONING]
- One concise sentence explaining how the support determines the answer.

FINAL_ANSWER: <short final answer or INSUFFICIENT>

Do not use outside knowledge. Do not answer from stale or conflicting memories unless the support resolves the conflict."""


OPERATION_AWARE_LLM_COMPILER_PROMPT = """You are a strong operation-aware LLM evidence compiler baseline for long-term assistant memory.

Question:
{question}

Retrieved memories:
{memories}

Use only the retrieved memories. First infer the memory operation, then compile the evidence into operation-specific fields, and answer.

Allowed operations:
- knowledge-update: current value after updates; suppress older same-slot values.
- multi-session: count, sum, compare, select, or aggregate evidence across sessions.
- temporal-reasoning: compare dates, elapsed time, before/after order, or relative time.
- single-session-preference: infer actionable preference or recommendation constraints.
- single-session-assistant: recall something the assistant previously said.
- single-session-user: recall a directly stated user fact.
- insufficient-evidence: use only when the retrieved memories contain no direct or partial support for any non-insufficient operation.

First choose the best non-insufficient operation whenever the question asks for a fact, count, date, duration, preference, recommendation, or prior assistant statement.
Do not choose insufficient-evidence merely because evidence is incomplete, noisy, stale, or scattered; instead compile the best supported evidence and answer from it.
Use INSUFFICIENT only when the retrieved memories truly do not contain the required fact or when the question asks about something explicitly absent.

Return exactly these sections:
[OPERATION]
<one allowed operation>

[REQUIRED_SLOTS]
- List the operation-specific slots required to answer.

[SUPPORT]
- List memories that directly support the answer. Include source ids, concrete values, dates, units, names, and quoted facts when useful.

[SUPPRESSION]
- List stale, conflicting, duplicate, or topical-but-non-answering memories. If none, write "none".

[MISSING]
- State required evidence that is missing. If enough evidence is present, write "none".

[TEMPORAL_OR_NUMERIC_TOOL]
- For temporal questions, build an event/date/source table and compute elapsed time or ordering explicitly when possible.
- For aggregation questions, build rows with values/units/source ids and compute the result explicitly when possible.
- If no tool-like computation is needed, write "not needed".

[REASONING]
- One concise sentence explaining how the compiled evidence determines the answer.

FINAL_ANSWER: <short final answer or INSUFFICIENT>

Rules:
- Do not use outside knowledge.
- Do not answer from stale or conflicting memories unless support resolves the conflict.
- Prefer the best explicitly supported answer over INSUFFICIENT when there is direct or partial support.
- If conflicting memories exist, choose the current/newer value when dates or update language identify it.
- If the question asks for a recommendation or preference, answer with the supported preference constraints rather than saying INSUFFICIENT.
- Prefer exact short answers over explanations in FINAL_ANSWER."""


LLM_RERANKER_PROMPT = """You are reranking long-term assistant memories for a downstream reader.

Question:
{question}

Candidate memories:
{candidates}

Select and rank the memory IDs that are most useful for answering the question.
Prefer direct answer support, current values over stale values, evidence spanning required sessions, and memories with needed dates or units.
Do not invent memory IDs.
Return JSON only:
{{"ranked_ids": ["id1", "id2", "..."]}}"""


def parse_final_answer(text: str) -> str:
    marker = "FINAL_ANSWER:"
    for line in reversed(text.splitlines()):
        if marker in line:
            answer = line.split(marker, 1)[1].strip()
            return answer or "INSUFFICIENT"
    return text.strip()


def parse_operation_section(text: str) -> str:
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if line.strip().upper() == "[OPERATION]":
            for next_line in lines[idx + 1 :]:
                value = next_line.strip().strip("-").strip()
                if value:
                    return value
            return ""
    return ""


def truncate_words(text: str, max_words: int) -> str:
    words = str(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + " ..."


def format_reranker_candidates(memories: List, max_words_per_memory: int = 90) -> str:
    blocks: list[str] = []
    for memory in memories:
        mid = str(getattr(memory, "id", ""))
        time_value = str(getattr(memory, "time", ""))
        text = truncate_words(str(getattr(memory, "text", "")), max_words_per_memory)
        blocks.append(f"[{mid}] time={time_value}\n{text}")
    return "\n\n".join(blocks)


def parse_ranked_ids(text: str) -> list[str]:
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        ids = parsed.get("ranked_ids", [])
        if isinstance(ids, list):
            return [str(x) for x in ids]
    except Exception:
        pass

    match = re.search(r"\[[^\]]+\]", stripped, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass

    return re.findall(r"[A-Za-z0-9_.:-]+(?:__chunk_\d+)?", stripped)


def take_ranked_under_budget(ranked: List, token_budget: int) -> List:
    selected: list = []
    used = 0
    for memory in ranked:
        cost = max(1, int(getattr(memory, "tokens", 1)))
        if used + cost <= token_budget:
            selected.append(memory)
            used += cost
    return sorted(selected, key=lambda m: getattr(m, "time", ""))


def render_progress(done: int, total: int, prefix: str, width: int = 28) -> str:
    if total <= 0:
        return f"{prefix} [no-samples]"
    ratio = done / total
    filled = int(ratio * width)
    bar = "#" * filled + "-" * (width - filled)
    return f"{prefix} [{bar}] {done}/{total} ({ratio*100:5.1f}%)"


def load_successful_existing(path: Path) -> Dict[str, Dict]:
    if not path.exists():
        return {}
    rows: Dict[str, Dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("qid", ""))
            if not qid:
                continue
            if row.get("request_error") or row.get("prediction") == "__ERROR__":
                continue
            rows[qid] = row
    return rows


def select_memories(
    sample: Sample,
    method: str,
    budget: str,
    budget_mode: str,
    ours_alpha: float,
    ours_beta: float,
    ours_gamma: float,
    adaptive_threshold: float,
    route_predictions: RoutePredictions | None = None,
) -> List:
    k = None
    if budget != "all":
        k = int(budget)
    if budget_mode == "token" and method not in {
        "full_context",
        "oracle_answer_sources",
        "query_compaction",
        "structured_evidence_compiler",
        "operation_aware_llm_compiler",
        "llm_reranker",
        "recency_topk",
        "relevance_topk",
        "stale_filtered_relevance",
        "adaptive_stale_filtered_relevance",
        "stale_filtered_coverage",
        "ours_routed_versioned_strict_plus",
        "routed_versioned_latest_evidence",
        "routed_versioned_compact_evidence",
        "preference_evidence",
        "preference_session_evidence",
        "preference_session_evidence_adaptive",
        "personal_fact_evidence",
        "multi_session_evidence",
        "multi_session_chain_evidence",
        "multi_source_coverage",
        "temporal_slot_evidence",
        "routed_bec",
        "heuristic_routed_bec",
        "heuristic_routed_bec_v2",
        "heuristic_routed_bec_v3",
        "heuristic_routed_bec_v8",
        "trace_rate_distortion",
        "trace_rate_distortion_code",
        "external_routed_bec",
    }:
        raise ValueError(f"{method} does not support --budget_mode token yet")
    if method == "full_context":
        return select_full_context(sample.memory_bank)
    if method == "oracle_answer_sources":
        return select_oracle_answer_sources(sample, budget, budget_mode)
    if method in {"query_compaction", "structured_evidence_compiler", "operation_aware_llm_compiler"}:
        if k is None:
            raise ValueError(f"{method} requires integer token budget")
        if budget_mode != "token":
            raise ValueError(f"{method} currently supports --budget_mode token only")
        return select_adaptive_stale_filtered_relevance_token_budget(
            sample.memory_bank,
            sample.question,
            k,
            threshold=adaptive_threshold,
        )
    if method == "llm_reranker":
        if k is None:
            raise ValueError("llm_reranker requires integer token budget")
        if budget_mode != "token":
            raise ValueError("llm_reranker currently supports --budget_mode token only")
        candidate_budget = max(k * 2, k + 2048)
        return select_adaptive_stale_filtered_relevance_token_budget(
            sample.memory_bank,
            sample.question,
            candidate_budget,
            threshold=adaptive_threshold,
        )
    if method == "recency_topk":
        if k is None:
            raise ValueError("recency_topk requires integer budget")
        if budget_mode == "token":
            return select_recency_token_budget(sample.memory_bank, k)
        return select_recency_topk(sample.memory_bank, k)
    if method == "relevance_topk":
        if k is None:
            raise ValueError("relevance_topk requires integer budget")
        if budget_mode == "token":
            return select_relevance_token_budget(sample.memory_bank, sample.question, k)
        return select_relevance_topk(sample.memory_bank, sample.question, k)
    if method == "stale_filtered_relevance":
        if k is None:
            raise ValueError("stale_filtered_relevance requires integer budget")
        if budget_mode == "token":
            return select_stale_filtered_relevance_token_budget(sample.memory_bank, sample.question, k)
        return select_stale_filtered_relevance_topk(sample.memory_bank, sample.question, k)
    if method == "adaptive_stale_filtered_relevance":
        if k is None:
            raise ValueError("adaptive_stale_filtered_relevance requires integer max token budget")
        if budget_mode != "token":
            raise ValueError("adaptive_stale_filtered_relevance currently supports --budget_mode token only")
        return select_adaptive_stale_filtered_relevance_token_budget(
            sample.memory_bank,
            sample.question,
            k,
            threshold=adaptive_threshold,
        )
    if method == "stale_filtered_coverage":
        if k is None:
            raise ValueError("stale_filtered_coverage requires integer token budget")
        if budget_mode != "token":
            raise ValueError("stale_filtered_coverage currently supports --budget_mode token only")
        return select_stale_filtered_coverage_token_budget(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_min":
        if k is None:
            raise ValueError("ours_min requires integer budget")
        return select_ours_min(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_score":
        if k is None:
            raise ValueError("ours_score requires integer budget")
        return select_ours_score(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_sqrt_cost":
        if k is None:
            raise ValueError("ours_sqrt_cost requires integer budget")
        return select_ours_sqrt_cost(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_coverage":
        if k is None:
            raise ValueError("ours_coverage requires integer budget")
        return select_ours_coverage(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_adaptive":
        if k is None:
            raise ValueError("ours_adaptive requires integer max_k budget")
        return select_ours_adaptive(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
            threshold=adaptive_threshold,
        )
    if method == "ours_temporal":
        if k is None:
            raise ValueError("ours_temporal requires integer budget")
        return select_ours_temporal(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_temporal_adaptive":
        if k is None:
            raise ValueError("ours_temporal_adaptive requires integer max_k budget")
        return select_ours_temporal_adaptive(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
            threshold=adaptive_threshold,
        )
    if method == "ours_temporal_suppress":
        if k is None:
            raise ValueError("ours_temporal_suppress requires integer budget")
        return select_ours_temporal_suppress(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_temporal_suppress_adaptive":
        if k is None:
            raise ValueError("ours_temporal_suppress_adaptive requires integer max_k budget")
        return select_ours_temporal_suppress_adaptive(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
            threshold=adaptive_threshold,
        )
    if method == "ours_memory_temporal":
        if k is None:
            raise ValueError("ours_memory_temporal requires integer budget")
        return select_ours_memory_temporal(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_memory_temporal_adaptive":
        if k is None:
            raise ValueError("ours_memory_temporal_adaptive requires integer max_k budget")
        return select_ours_memory_temporal_adaptive(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
            threshold=adaptive_threshold,
        )
    if method == "ours_query_temporal":
        if k is None:
            raise ValueError("ours_query_temporal requires integer budget")
        return select_ours_query_temporal(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_query_temporal_adaptive":
        if k is None:
            raise ValueError("ours_query_temporal_adaptive requires integer max_k budget")
        return select_ours_query_temporal_adaptive(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
            threshold=adaptive_threshold,
        )
    if method == "ours_versioned":
        if k is None:
            raise ValueError("ours_versioned requires integer budget")
        return select_ours_versioned(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_versioned_adaptive":
        if k is None:
            raise ValueError("ours_versioned_adaptive requires integer max_k budget")
        return select_ours_versioned_adaptive(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
            threshold=adaptive_threshold,
        )
    if method == "ours_versioned_strict":
        if k is None:
            raise ValueError("ours_versioned_strict requires integer budget")
        return select_ours_versioned_strict(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_routed_versioned":
        if k is None:
            raise ValueError("ours_routed_versioned requires integer budget")
        return select_ours_routed_versioned(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_routed_versioned_strict":
        if k is None:
            raise ValueError("ours_routed_versioned_strict requires integer budget")
        return select_ours_routed_versioned_strict(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "ours_routed_versioned_strict_plus":
        if k is None:
            raise ValueError("ours_routed_versioned_strict_plus requires integer budget")
        if budget_mode == "token":
            return select_ours_routed_versioned_strict_plus_token_budget(
                sample.memory_bank,
                sample.question,
                k,
                alpha=ours_alpha,
                beta=ours_beta,
                gamma=ours_gamma,
            )
        return select_ours_routed_versioned_strict_plus(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "routed_versioned_latest_evidence":
        if k is None:
            raise ValueError("routed_versioned_latest_evidence requires integer budget")
        if budget_mode == "token":
            return select_routed_versioned_latest_evidence_token_budget(
                sample.memory_bank,
                sample.question,
                k,
                alpha=ours_alpha,
                beta=ours_beta,
                gamma=ours_gamma,
            )
        return select_routed_versioned_latest_evidence(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "routed_versioned_compact_evidence":
        if k is None:
            raise ValueError("routed_versioned_compact_evidence requires integer token budget")
        if budget_mode != "token":
            raise ValueError("routed_versioned_compact_evidence currently supports token budgets only")
        return select_routed_versioned_compact_evidence_token_budget(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "preference_evidence":
        if k is None:
            raise ValueError("preference_evidence requires integer token budget")
        if budget_mode != "token":
            raise ValueError("preference_evidence currently supports token budgets only")
        return select_preference_evidence_token_budget(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "preference_session_evidence":
        if k is None:
            raise ValueError("preference_session_evidence requires integer token budget")
        if budget_mode != "token":
            raise ValueError("preference_session_evidence currently supports token budgets only")
        return select_preference_session_evidence_token_budget(sample.memory_bank, sample.question, k)
    if method == "preference_session_evidence_adaptive":
        if k is None:
            raise ValueError("preference_session_evidence_adaptive requires integer token budget")
        if budget_mode != "token":
            raise ValueError("preference_session_evidence_adaptive currently supports token budgets only")
        return select_preference_session_evidence_adaptive_token_budget(sample.memory_bank, sample.question, k)
    if method == "personal_fact_evidence":
        if k is None:
            raise ValueError("personal_fact_evidence requires integer token budget")
        if budget_mode != "token":
            raise ValueError("personal_fact_evidence currently supports token budgets only")
        return select_personal_fact_evidence_token_budget(sample.memory_bank, sample.question, k)
    if method == "multi_session_evidence":
        if k is None:
            raise ValueError("multi_session_evidence requires integer token budget")
        if budget_mode != "token":
            raise ValueError("multi_session_evidence currently supports token budgets only")
        return select_stale_filtered_coverage_token_budget(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
        )
    if method == "multi_session_chain_evidence":
        if k is None:
            raise ValueError("multi_session_chain_evidence requires integer token budget")
        if budget_mode != "token":
            raise ValueError("multi_session_chain_evidence currently supports token budgets only")
        return select_multi_session_chain_evidence_token_budget(sample.memory_bank, sample.question, k)
    if method == "multi_source_coverage":
        if k is None:
            raise ValueError("multi_source_coverage requires integer token budget")
        if budget_mode != "token":
            raise ValueError("multi_source_coverage currently supports token budgets only")
        return select_multi_source_coverage_token_budget(sample.memory_bank, sample.question, k)
    if method == "temporal_slot_evidence":
        if k is None:
            raise ValueError("temporal_slot_evidence requires integer token budget")
        if budget_mode != "token":
            raise ValueError("temporal_slot_evidence currently supports token budgets only")
        return select_temporal_slot_evidence_token_budget(sample.memory_bank, sample.question, k)
    if method == "routed_bec":
        if k is None:
            raise ValueError("routed_bec requires integer token budget")
        if budget_mode != "token":
            raise ValueError("routed_bec currently supports token budgets only")
        question_type = str(sample.meta.get("question_type", ""))
        if question_type == "knowledge-update":
            return select_personal_fact_evidence_token_budget(sample.memory_bank, sample.question, k)
        if question_type == "single-session-preference":
            return select_preference_session_evidence_adaptive_token_budget(sample.memory_bank, sample.question, k)
        if question_type == "single-session-user":
            return select_personal_fact_evidence_token_budget(sample.memory_bank, sample.question, k)
        if question_type == "multi-session":
            return select_multi_session_chain_evidence_token_budget(sample.memory_bank, sample.question, k)
        if question_type == "temporal-reasoning":
            return select_stale_filtered_coverage_token_budget(
                sample.memory_bank,
                sample.question,
                k,
                alpha=ours_alpha,
                beta=ours_beta,
                gamma=ours_gamma,
            )
        return select_relevance_token_budget(sample.memory_bank, sample.question, k)
    if method == "heuristic_routed_bec":
        if k is None:
            raise ValueError("heuristic_routed_bec requires integer token budget")
        if budget_mode != "token":
            raise ValueError("heuristic_routed_bec currently supports token budgets only")
        route_label, _route_reason = heuristic_route(sample)
        if route_label == "knowledge-update":
            return select_personal_fact_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "multi-session":
            return select_multi_session_chain_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "temporal-reasoning":
            return select_stale_filtered_coverage_token_budget(
                sample.memory_bank,
                sample.question,
                k,
                alpha=ours_alpha,
                beta=ours_beta,
                gamma=ours_gamma,
            )
        return select_relevance_token_budget(sample.memory_bank, sample.question, k)
    if method == "heuristic_routed_bec_v2":
        if k is None:
            raise ValueError("heuristic_routed_bec_v2 requires integer token budget")
        if budget_mode != "token":
            raise ValueError("heuristic_routed_bec_v2 currently supports token budgets only")
        route_label, _route_reason = heuristic_route_v2(sample)
        if route_label == "knowledge-update":
            return select_personal_fact_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "single-session-preference":
            return select_preference_session_evidence_adaptive_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "multi-session":
            return select_multi_session_chain_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "temporal-reasoning":
            return select_temporal_pair_completion_evidence_token_budget(
                sample.memory_bank,
                sample.question,
                k,
                question_date=str(sample.meta.get("question_date", "")),
            )
        return select_relevance_token_budget(sample.memory_bank, sample.question, k)
    if method == "heuristic_routed_bec_v3":
        if k is None:
            raise ValueError("heuristic_routed_bec_v3 requires integer token budget")
        if budget_mode != "token":
            raise ValueError("heuristic_routed_bec_v3 currently supports token budgets only")
        route_label, _route_reason = heuristic_route_v2(sample)
        if route_label == "knowledge-update":
            return select_personal_fact_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "single-session-preference":
            return select_preference_session_evidence_adaptive_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "multi-session":
            return select_multi_session_chain_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "temporal-reasoning":
            return select_stale_filtered_coverage_token_budget(
                sample.memory_bank,
                sample.question,
                k,
                alpha=ours_alpha,
                beta=ours_beta,
                gamma=ours_gamma,
            )
        return select_relevance_token_budget(sample.memory_bank, sample.question, k)
    if method == "heuristic_routed_bec_v8":
        if k is None:
            raise ValueError("heuristic_routed_bec_v8 requires integer token budget")
        if budget_mode != "token":
            raise ValueError("heuristic_routed_bec_v8 currently supports token budgets only")
        route_label, _route_reason = contract_route_v9(sample)
        if route_label == "assistant-recall":
            return select_assistant_recall_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "knowledge-update":
            return select_personal_fact_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "single-session-preference":
            return select_preference_session_evidence_adaptive_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "multi-session":
            return select_multi_session_chain_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "temporal-reasoning":
            return select_temporal_slot_evidence_token_budget(sample.memory_bank, sample.question, k)
        return select_relevance_token_budget(sample.memory_bank, sample.question, k)
    if method == "trace_rate_distortion":
        if k is None:
            raise ValueError("trace_rate_distortion requires integer token budget")
        if budget_mode != "token":
            raise ValueError("trace_rate_distortion currently supports token budgets only")
        route_label, _route_reason = contract_route_v9(sample)
        return select_trace_rate_distortion_token_budget(
            sample.memory_bank,
            sample.question,
            k,
            route_label=route_label,
            question_date=str(sample.meta.get("question_date", "")),
        )
    if method == "trace_rate_distortion_code":
        if k is None:
            raise ValueError("trace_rate_distortion_code requires integer token budget")
        if budget_mode != "token":
            raise ValueError("trace_rate_distortion_code currently supports token budgets only")
        route_label, _route_reason = contract_route_v9(sample)
        return select_trace_rate_distortion_code_token_budget(
            sample.memory_bank,
            sample.question,
            k,
            route_label=route_label,
            question_date=str(sample.meta.get("question_date", "")),
        ).selected
    if method == "external_routed_bec":
        if k is None:
            raise ValueError("external_routed_bec requires integer token budget")
        if budget_mode != "token":
            raise ValueError("external_routed_bec currently supports token budgets only")
        route_label, _route_reason = external_route(sample, route_predictions)
        if route_label == "assistant-recall":
            return select_assistant_recall_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "knowledge-update":
            return select_personal_fact_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "single-session-preference":
            return select_preference_session_evidence_adaptive_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "multi-session":
            return select_multi_session_chain_evidence_token_budget(sample.memory_bank, sample.question, k)
        if route_label == "temporal-reasoning":
            return select_temporal_slot_evidence_token_budget(sample.memory_bank, sample.question, k)
        return select_relevance_token_budget(sample.memory_bank, sample.question, k)
    if method == "ours_routed_versioned_adaptive":
        if k is None:
            raise ValueError("ours_routed_versioned_adaptive requires integer max_k budget")
        return select_ours_routed_versioned_adaptive(
            sample.memory_bank,
            sample.question,
            k,
            alpha=ours_alpha,
            beta=ours_beta,
            gamma=ours_gamma,
            threshold=adaptive_threshold,
        )
    raise ValueError(f"Unsupported method: {method}")


def infer_one(
    sample: Sample,
    method: str,
    budget: str,
    budget_mode: str,
    use_mock: bool,
    client: DeepSeekClient | None,
    prompt_mode: str,
    ours_alpha: float,
    ours_beta: float,
    ours_gamma: float,
    adaptive_threshold: float,
    max_output_tokens: int,
    model: str,
    composition_mode: str,
    route_predictions: RoutePredictions | None = None,
) -> Dict:
    effective_composition_mode = composition_mode
    if composition_mode == "routed_temporal_table":
        question_type = str(getattr(sample, "meta", {}).get("question_type", ""))
        effective_composition_mode = "temporal_table" if question_type == "temporal-reasoning" else "chronological"
    elif composition_mode == "routed_temporal_table_hints":
        question_type = str(getattr(sample, "meta", {}).get("question_type", ""))
        effective_composition_mode = "temporal_table_hints" if question_type == "temporal-reasoning" else "chronological"
    elif composition_mode == "routed_temporal_event_table":
        question_type = str(getattr(sample, "meta", {}).get("question_type", ""))
        effective_composition_mode = "temporal_event_table" if question_type == "temporal-reasoning" else "chronological"
    elif composition_mode == "routed_temporal_event_source_table":
        question_type = str(getattr(sample, "meta", {}).get("question_type", ""))
        effective_composition_mode = "temporal_event_source_table" if question_type == "temporal-reasoning" else "chronological"
    elif composition_mode == "routed_temporal_fact_table_topk":
        question_type = str(getattr(sample, "meta", {}).get("question_type", ""))
        effective_composition_mode = "temporal_fact_table_topk" if question_type == "temporal-reasoning" else "chronological"
    elif composition_mode == "routed_temporal_fact_snippet_table":
        question_type = str(getattr(sample, "meta", {}).get("question_type", ""))
        effective_composition_mode = "temporal_fact_snippet_table" if question_type == "temporal-reasoning" else "chronological"
    elif composition_mode == "routed_temporal_reasoner":
        question_type = str(getattr(sample, "meta", {}).get("question_type", ""))
        effective_composition_mode = "temporal_reasoner" if question_type == "temporal-reasoning" else "chronological"
    elif composition_mode == "routed_bec":
        question_type = str(getattr(sample, "meta", {}).get("question_type", ""))
        if question_type == "temporal-reasoning":
            effective_composition_mode = "temporal_fact_snippet_table"
        elif question_type == "multi-session":
            effective_composition_mode = "multi_session_evidence_chain"
        elif question_type == "single-session-preference":
            effective_composition_mode = "preference_profile_composition"
        elif question_type == "single-session-user":
            effective_composition_mode = "personal_fact_evidence_table"
        else:
            effective_composition_mode = "chronological"
    selected = select_memories(
        sample,
        method,
        budget,
        budget_mode,
        ours_alpha,
        ours_beta,
        ours_gamma,
        adaptive_threshold,
        route_predictions,
    )
    reranker_raw_response = ""
    reranker_latency_ms = 0.0
    reranker_candidate_ids: list[str] = []
    llm_compiler_operation = ""
    if method == "llm_reranker":
        reranker_candidate_ids = [str(getattr(m, "id", "")) for m in selected]
        if use_mock:
            selected = take_ranked_under_budget(selected, int(budget))
        else:
            if client is None:
                raise RuntimeError("DeepSeek client is required unless --mock is used.")
            candidates = format_reranker_candidates(selected)
            reranker_prompt = LLM_RERANKER_PROMPT.format(question=sample.question, candidates=candidates)
            reranker_resp = client.chat(reranker_prompt, temperature=0.0, max_tokens=350)
            reranker_raw_response = reranker_resp.answer
            reranker_latency_ms = reranker_resp.latency_ms
            id_to_memory = {str(getattr(m, "id", "")): m for m in selected}
            ranked: list = []
            seen: set[str] = set()
            for mid in parse_ranked_ids(reranker_raw_response):
                if mid in id_to_memory and mid not in seen:
                    ranked.append(id_to_memory[mid])
                    seen.add(mid)
            for memory in selected:
                mid = str(getattr(memory, "id", ""))
                if mid not in seen:
                    ranked.append(memory)
            selected = take_ranked_under_budget(ranked, int(budget))
    if composition_mode == "routed_versioned_evidence_table":
        has_version_records = any(
            any(
                marker in str(getattr(memory, "text", "")).lower()
                for marker in (
                    "earlier record for this preference or fact:",
                    "older note about this question:",
                    "previous memory related to this:",
                    "before my latest update, my record for this was:",
                    "outdated profile note mentioned this question:",
                )
            )
            for memory in selected
        )
        effective_composition_mode = "versioned_evidence_table" if has_version_records else "chronological"
    elif composition_mode == "routed_bec":
        question_type = str(getattr(sample, "meta", {}).get("question_type", ""))
        if question_type == "knowledge-update":
            effective_composition_mode = "personal_fact_evidence_table"
        elif question_type == "single-session-preference":
            effective_composition_mode = "preference_profile_composition"
        elif question_type == "single-session-user":
            effective_composition_mode = "personal_fact_evidence_table"
    elif composition_mode == "heuristic_routed_bec":
        route_label, _route_reason = heuristic_route(sample)
        if route_label == "knowledge-update":
            effective_composition_mode = "personal_fact_evidence_table"
        elif route_label == "multi-session":
            effective_composition_mode = "multi_session_evidence_chain"
        elif route_label == "temporal-reasoning":
            effective_composition_mode = "temporal_pair_completion_table"
        else:
            effective_composition_mode = "chronological"
    elif composition_mode in {"heuristic_routed_bec_v2", "heuristic_routed_bec_v3"}:
        route_label, _route_reason = heuristic_route_v2(sample)
        if route_label == "knowledge-update":
            effective_composition_mode = "personal_fact_evidence_table"
        elif route_label == "single-session-preference":
            effective_composition_mode = "preference_profile_composition"
        elif route_label == "multi-session":
            effective_composition_mode = "multi_session_evidence_chain"
        elif route_label == "temporal-reasoning":
            effective_composition_mode = "temporal_fact_snippet_table"
        else:
            effective_composition_mode = "chronological"
    elif composition_mode == "heuristic_routed_bec_v8":
        if method in {"trace_rate_distortion", "trace_rate_distortion_code"}:
            route_label, _route_reason = contract_route_v9(sample)
        else:
            route_label, _route_reason = heuristic_route_v8(sample)
        if route_label == "assistant-recall":
            effective_composition_mode = "assistant_recall_evidence_table"
        elif route_label == "knowledge-update":
            effective_composition_mode = "personal_fact_evidence_table"
        elif route_label == "single-session-preference":
            effective_composition_mode = "preference_profile_composition"
        elif route_label == "multi-session":
            effective_composition_mode = "multi_session_evidence_chain"
        elif route_label == "temporal-reasoning":
            effective_composition_mode = "temporal_fact_snippet_table"
        else:
            effective_composition_mode = "chronological"
    elif composition_mode == "external_routed_bec":
        route_label, _route_reason = external_route(sample, route_predictions)
        if route_label == "assistant-recall":
            effective_composition_mode = "assistant_recall_evidence_table"
        elif route_label == "knowledge-update":
            effective_composition_mode = "personal_fact_evidence_table"
        elif route_label == "single-session-preference":
            effective_composition_mode = "preference_profile_composition"
        elif route_label == "multi-session":
            effective_composition_mode = "multi_session_evidence_chain"
        elif route_label == "temporal-reasoning":
            effective_composition_mode = "temporal_fact_snippet_table"
        else:
            effective_composition_mode = "chronological"
    effective_prompt_mode = prompt_mode
    if composition_mode in {"heuristic_routed_bec_v2", "heuristic_routed_bec_v3"}:
        route_label_for_prompt, _route_reason_for_prompt = heuristic_route_v2(sample)
        if route_label_for_prompt == "single-session-preference":
            effective_prompt_mode = "preference_recommendation_answer"
    elif composition_mode == "heuristic_routed_bec_v8":
        if method in {"trace_rate_distortion", "trace_rate_distortion_code"}:
            route_label_for_prompt, _route_reason_for_prompt = contract_route_v9(sample)
        else:
            route_label_for_prompt, _route_reason_for_prompt = heuristic_route_v8(sample)
        if route_label_for_prompt == "single-session-preference":
            effective_prompt_mode = "preference_recommendation_answer"
    elif composition_mode == "external_routed_bec":
        route_label_for_prompt, _route_reason_for_prompt = external_route(sample, route_predictions)
        if route_label_for_prompt == "single-session-preference":
            effective_prompt_mode = "preference_recommendation_answer"
    composed = compose_memories(selected, sample.question, mode=effective_composition_mode)
    rendered_memories = format_composed_memories(selected, sample.question, mode=effective_composition_mode)
    prompt = build_prompt(selected, sample.question, mode=effective_prompt_mode, composition_mode=effective_composition_mode)
    if use_mock:
        # Small deterministic pseudo-latency for nicer aggregate values.
        pred = mock_answer(sample)
        latency_ms = 1.0 + (abs(hash(sample.qid)) % 7)
    else:
        if client is None:
            raise RuntimeError("DeepSeek client is required unless --mock is used.")
        if method == "query_compaction":
            raw_memories = format_composed_memories(selected, sample.question, mode="chronological")
            compaction_prompt = COMPACTION_PROMPT.format(question=sample.question, memories=raw_memories)
            summary_resp = client.chat(compaction_prompt, temperature=0.0, max_tokens=700)
            rendered_memories = summary_resp.answer.strip() or "(empty summary)"
            prompt = COMPACTION_ANSWER_PROMPT.format(summary=rendered_memories, question=sample.question)
            resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
            pred = resp.answer
            latency_ms = summary_resp.latency_ms + resp.latency_ms
        elif method == "structured_evidence_compiler":
            raw_memories = format_composed_memories(selected, sample.question, mode="chronological")
            prompt = STRUCTURED_EVIDENCE_COMPILER_PROMPT.format(question=sample.question, memories=raw_memories)
            resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
            rendered_memories = resp.answer.strip() or "(empty structured evidence)"
            pred = parse_final_answer(rendered_memories)
            latency_ms = resp.latency_ms
        elif method == "operation_aware_llm_compiler":
            raw_memories = format_composed_memories(selected, sample.question, mode="chronological")
            prompt = OPERATION_AWARE_LLM_COMPILER_PROMPT.format(question=sample.question, memories=raw_memories)
            resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
            rendered_memories = resp.answer.strip() or "(empty operation-aware structured evidence)"
            pred = parse_final_answer(rendered_memories)
            llm_compiler_operation = parse_operation_section(rendered_memories)
            latency_ms = resp.latency_ms
        else:
            resp = client.chat(prompt, max_tokens=max_output_tokens)
            pred = resp.answer
            latency_ms = reranker_latency_ms + resp.latency_ms

    em = exact_match(pred, sample.answer)
    f1 = simple_f1(pred, sample.answer)
    est_tokens = estimate_input_tokens(prompt)
    rendered_memory_tokens = estimate_rendered_memory_tokens(rendered_memories)
    raw_selected_memory_tokens = estimate_memory_tokens(selected)

    route_label = ""
    route_reason = ""
    if method in {
        "heuristic_routed_bec",
        "heuristic_routed_bec_v2",
        "heuristic_routed_bec_v3",
        "heuristic_routed_bec_v8",
        "trace_rate_distortion",
        "trace_rate_distortion_code",
        "external_routed_bec",
    } or composition_mode in {
        "heuristic_routed_bec",
        "heuristic_routed_bec_v2",
        "heuristic_routed_bec_v3",
        "heuristic_routed_bec_v8",
        "external_routed_bec",
        "query_compaction",
        "structured_evidence_compiler",
    }:
        if method == "external_routed_bec" or composition_mode == "external_routed_bec":
            route_label, route_reason = external_route(sample, route_predictions)
        elif method in {"trace_rate_distortion", "trace_rate_distortion_code"}:
            route_label, route_reason = contract_route_v9(sample)
        else:
            route_label, route_reason = route_for_method(sample, method, composition_mode)

    return {
        "qid": sample.qid,
        "method": method,
        "budget": budget,
        "budget_mode": budget_mode,
        "question": sample.question,
        "gold": sample.answer,
        "prediction": pred,
        "selected_memory_ids": [m.id for m in selected],
        "composed_memory_ids": [m.id for m in composed],
        "num_selected": len(selected),
        "num_composed": len(composed),
        "selected_memory_tokens": raw_selected_memory_tokens,
        "raw_selected_memory_tokens": raw_selected_memory_tokens,
        "rendered_memory_tokens": rendered_memory_tokens,
        "estimated_input_tokens": est_tokens,
        "latency_ms": round(latency_ms, 3),
        "exact_match": em,
        "f1": round(f1, 4),
        "error_type": classify_error(sample.answer, pred),
        "model": model,
        "composition_mode": composition_mode,
        "effective_composition_mode": effective_composition_mode,
        "effective_prompt_mode": effective_prompt_mode,
        "heuristic_route_label": route_label,
        "heuristic_route_reason": route_reason,
        "reranker_candidate_ids": reranker_candidate_ids,
        "reranker_raw_response": reranker_raw_response,
        "llm_compiler_operation": llm_compiler_operation,
    }


def run_method(
    samples: List[Sample],
    method: str,
    budget: str,
    budget_mode: str,
    output_path: Path,
    use_mock: bool,
    client: DeepSeekClient | None,
    max_workers: int,
    show_progress: bool,
    fail_fast: bool,
    prompt_mode: str,
    ours_alpha: float,
    ours_beta: float,
    ours_gamma: float,
    adaptive_threshold: float,
    max_output_tokens: int,
    model: str,
    composition_mode: str,
    route_predictions: RoutePredictions | None = None,
) -> Dict[str, float]:
    existing_rows = load_successful_existing(output_path)
    pending_samples = [s for s in samples if s.qid not in existing_rows]
    sample_indices = {s.qid: idx for idx, s in enumerate(samples)}
    rows = []
    em_scores = []
    f1_scores = []
    latencies = []
    input_tokens = []
    raw_memory_tokens = []
    rendered_memory_tokens = []
    selected_counts = []
    error_count = 0
    total = len(pending_samples)
    prefix = f"{method}:{budget}"
    started = time.perf_counter()
    indexed_rows: List[Tuple[int, Dict]] = [
        (sample_indices[qid], row) for qid, row in existing_rows.items() if qid in sample_indices
    ]

    if pending_samples:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
            futures = {
                ex.submit(
                    infer_one,
                    s,
                    method,
                    budget,
                    budget_mode,
                    use_mock,
                    client,
                    prompt_mode,
                    ours_alpha,
                    ours_beta,
                    ours_gamma,
                    adaptive_threshold,
                    max_output_tokens,
                    model,
                    composition_mode,
                    route_predictions,
                ): sample_indices[s.qid]
                for s in pending_samples
            }
            done = 0
            if show_progress:
                print(
                    f"{render_progress(0, total, prefix)} elapsed=0.0s pending={total} reused={len(existing_rows)}",
                    flush=True,
                )
            pending = set(futures)
            last_report = started
            while pending:
                completed, pending = wait(pending, timeout=5.0, return_when=FIRST_COMPLETED)
                if not completed:
                    if show_progress:
                        elapsed = time.perf_counter() - started
                        print(f"{render_progress(done, total, prefix)} elapsed={elapsed:.1f}s pending={len(pending)}", flush=True)
                    continue
                for fut in completed:
                    idx = futures[fut]
                    try:
                        row = fut.result()
                    except Exception as e:
                        if fail_fast:
                            raise
                        s = samples[idx]
                        try:
                            error_prompt_tokens = estimate_input_tokens(
                                build_prompt([], s.question, mode=prompt_mode, composition_mode=composition_mode)
                            )
                        except Exception:
                            error_prompt_tokens = estimate_input_tokens(
                                build_prompt([], s.question, mode=prompt_mode, composition_mode="chronological")
                            )
                        row = {
                            "qid": s.qid,
                            "method": method,
                            "budget": budget,
                            "budget_mode": budget_mode,
                            "question": s.question,
                            "gold": s.answer,
                            "prediction": "__ERROR__",
                            "selected_memory_ids": [],
                            "composed_memory_ids": [],
                            "num_selected": 0,
                            "num_composed": 0,
                            "selected_memory_tokens": 0,
                            "raw_selected_memory_tokens": 0,
                            "rendered_memory_tokens": 0,
                            "estimated_input_tokens": error_prompt_tokens,
                            "latency_ms": 0.0,
                            "exact_match": 0.0,
                            "f1": 0.0,
                            "error_type": "request_error",
                            "request_error": str(e),
                            "prompt_mode": prompt_mode,
                            "model": model,
                            "composition_mode": composition_mode,
                            "effective_composition_mode": composition_mode,
                        }
                    indexed_rows.append((idx, row))
                    done += 1
                if show_progress:
                    now = time.perf_counter()
                    if done == total or now - last_report >= 1.0:
                        elapsed = now - started
                        print(f"{render_progress(done, total, prefix)} elapsed={elapsed:.1f}s pending={len(pending)}", flush=True)
                        last_report = now
            if show_progress:
                elapsed = time.perf_counter() - started
                print(f"{render_progress(total, total, prefix)} elapsed={elapsed:.1f}s")
    else:
        if show_progress:
            print(f"{prefix}: reused {len(existing_rows)} existing successful rows; no pending API calls", flush=True)

    rows = [r for _, r in sorted(indexed_rows, key=lambda x: x[0])]
    for row in rows:
        row["prompt_mode"] = prompt_mode
        row["model"] = model
        row["composition_mode"] = composition_mode
        row["effective_composition_mode"] = row.get("effective_composition_mode", composition_mode)
        row["budget_mode"] = budget_mode
        if row.get("request_error") or row.get("prediction") == "__ERROR__":
            error_count += 1
        em_scores.append(float(row["exact_match"]))
        f1_scores.append(float(row["f1"]))
        latencies.append(float(row["latency_ms"]))
        input_tokens.append(float(row["estimated_input_tokens"]))
        raw_memory_tokens.append(float(row.get("raw_selected_memory_tokens", row.get("selected_memory_tokens", 0.0))))
        rendered_memory_tokens.append(float(row.get("rendered_memory_tokens", 0.0)))
        selected_counts.append(float(row["num_selected"]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "method": method,
        "budget": budget,
        "budget_mode": budget_mode,
        "n": len(samples),
        "accuracy_em": round(mean(em_scores), 4),
        "f1": round(mean(f1_scores), 4),
        "avg_input_tokens": round(mean(input_tokens), 2),
        "avg_rendered_memory_tokens": round(mean(rendered_memory_tokens), 2),
        "avg_raw_selected_memory_tokens": round(mean(raw_memory_tokens), 2),
        "avg_selected_memory_tokens": round(mean(raw_memory_tokens), 2),
        "avg_selected": round(mean(selected_counts), 2),
        "avg_latency_ms": round(mean(latencies), 2),
        "request_errors": error_count,
        "predictions_file": str(output_path),
        "prompt_mode": prompt_mode,
        "model": model,
        "composition_mode": composition_mode,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to jsonl dataset")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["full_context", "recency_topk"],
        choices=[
            "full_context",
            "oracle_answer_sources",
            "recency_topk",
            "relevance_topk",
            "stale_filtered_relevance",
            "adaptive_stale_filtered_relevance",
            "stale_filtered_coverage",
            "ours_min",
            "ours_score",
            "ours_sqrt_cost",
            "ours_coverage",
            "ours_adaptive",
            "ours_temporal",
            "ours_temporal_adaptive",
            "ours_temporal_suppress",
            "ours_temporal_suppress_adaptive",
            "ours_memory_temporal",
            "ours_memory_temporal_adaptive",
            "ours_query_temporal",
            "ours_query_temporal_adaptive",
            "ours_versioned",
            "ours_versioned_adaptive",
            "ours_versioned_strict",
            "ours_routed_versioned",
            "ours_routed_versioned_strict",
            "ours_routed_versioned_strict_plus",
            "ours_routed_versioned_adaptive",
            "routed_versioned_latest_evidence",
            "routed_versioned_compact_evidence",
            "preference_evidence",
            "preference_session_evidence",
            "preference_session_evidence_adaptive",
            "personal_fact_evidence",
            "multi_session_evidence",
            "multi_session_chain_evidence",
            "multi_source_coverage",
            "temporal_slot_evidence",
            "routed_bec",
            "heuristic_routed_bec",
            "heuristic_routed_bec_v2",
            "heuristic_routed_bec_v3",
            "heuristic_routed_bec_v8",
            "trace_rate_distortion",
            "trace_rate_distortion_code",
            "external_routed_bec",
            "query_compaction",
            "structured_evidence_compiler",
            "operation_aware_llm_compiler",
            "llm_reranker",
        ],
    )
    parser.add_argument("--budgets", nargs="+", default=["4", "8", "16", "32"])
    parser.add_argument(
        "--budget_mode",
        default="count",
        choices=["count", "token"],
        help="Interpret --budgets as memory counts or estimated memory-token budgets.",
    )
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--summary_csv", default="summary.csv")
    parser.add_argument("--mock", action="store_true", help="Skip API calls and use mock outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_workers", type=int, default=4, help="Concurrent API workers")
    parser.add_argument("--no_progress", action="store_true", help="Disable progress bar")
    parser.add_argument("--request_retries", type=int, default=4, help="Retries per API request")
    parser.add_argument("--request_retry_base", type=float, default=0.8, help="Retry base backoff seconds")
    parser.add_argument(
        "--model",
        default="deepseek-v4-flash",
        help="DeepSeek model name, e.g. deepseek-v4-flash or deepseek-v4-pro",
    )
    parser.add_argument(
        "--thinking",
        default="disabled",
        choices=["disabled", "enabled"],
        help="DeepSeek V4 thinking mode. Disabled is cheaper and better for short-answer baselines.",
    )
    parser.add_argument(
        "--reasoning_effort",
        default="",
        choices=["", "low", "medium", "high", "max"],
        help="Optional reasoning effort when thinking is enabled.",
    )
    parser.add_argument("--max_output_tokens", type=int, default=32)
    parser.add_argument(
        "--fail_fast",
        action="store_true",
        help="Stop whole run on first request error (default: continue and mark __ERROR__)",
    )
    parser.add_argument(
        "--prompt_mode",
        default="strict_answer",
        choices=["baseline", "strict_answer", "preference_answer", "preference_recommendation_answer"],
        help="Prompt variant for A/B testing",
    )
    parser.add_argument("--ours_alpha", type=float, default=1.0)
    parser.add_argument("--ours_beta", type=float, default=0.2)
    parser.add_argument("--ours_gamma", type=float, default=0.8)
    parser.add_argument("--adaptive_threshold", type=float, default=0.05)
    parser.add_argument(
        "--route_predictions",
        default="",
        help="Optional JSONL with qid and route_label/predicted_route for external_routed_bec.",
    )
    parser.add_argument(
        "--composition_mode",
        default="chronological",
        choices=[
            "chronological",
            "reader_aware",
            "reader_aware_drop_stale",
            "evidence_last",
            "temporal_table",
            "temporal_table_hints",
            "temporal_event_table",
            "temporal_event_source_table",
            "temporal_pair_completion_table",
            "temporal_fact_table_topk",
            "temporal_fact_snippet_table",
            "temporal_reasoner",
            "versioned_evidence_table",
            "preference_evidence_table",
            "preference_profile_composition",
            "personal_fact_evidence_table",
            "assistant_recall_evidence_table",
            "multi_session_aggregate_table",
            "multi_session_evidence_chain",
            "multi_session_operator_table",
            "routed_versioned_evidence_table",
            "routed_temporal_table",
            "routed_temporal_table_hints",
            "routed_temporal_event_table",
            "routed_temporal_event_source_table",
            "routed_temporal_fact_table_topk",
            "routed_temporal_fact_snippet_table",
            "routed_temporal_reasoner",
            "routed_bec",
            "heuristic_routed_bec",
            "heuristic_routed_bec_v2",
            "heuristic_routed_bec_v3",
            "heuristic_routed_bec_v8",
            "external_routed_bec",
        ],
        help="How selected memories are arranged before prompting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    samples = load_dataset(args.data)
    route_predictions = load_route_predictions(args.route_predictions)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = (
        None
        if args.mock
        else DeepSeekClient(
            model=args.model,
            max_retries=args.request_retries,
            retry_base_delay=args.request_retry_base,
            thinking=args.thinking,
            reasoning_effort=args.reasoning_effort or None,
        )
    )
    summaries: List[Dict[str, float]] = []

    for method in args.methods:
        budgets = ["all"] if method == "full_context" else args.budgets
        for budget in budgets:
            pred_file = output_dir / f"predictions_{method}_k{budget}.jsonl"
            summary = run_method(
                samples=samples,
                method=method,
                budget=budget,
                budget_mode=args.budget_mode,
                output_path=pred_file,
                use_mock=args.mock,
                client=client,
                max_workers=args.max_workers,
                show_progress=not args.no_progress,
                fail_fast=args.fail_fast,
                prompt_mode=args.prompt_mode,
                ours_alpha=args.ours_alpha,
                ours_beta=args.ours_beta,
                ours_gamma=args.ours_gamma,
                adaptive_threshold=args.adaptive_threshold,
                max_output_tokens=args.max_output_tokens,
                model=args.model,
                composition_mode=args.composition_mode,
                route_predictions=route_predictions,
            )
            summaries.append(summary)
            print(
                f"[done] method={summary['method']} budget={summary['budget']} "
                f"acc={summary['accuracy_em']:.4f} f1={summary['f1']:.4f}"
            )

    summary_arg = Path(args.summary_csv)
    summary_path = summary_arg if summary_arg.is_absolute() or summary_arg.parent != Path(".") else output_dir / summary_arg
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "budget",
                "budget_mode",
                "n",
                "accuracy_em",
                "f1",
                "avg_input_tokens",
                "avg_rendered_memory_tokens",
                "avg_raw_selected_memory_tokens",
                "avg_selected_memory_tokens",
                "avg_selected",
                "avg_latency_ms",
                "request_errors",
                "predictions_file",
                "prompt_mode",
                "model",
                "composition_mode",
            ],
        )
        writer.writeheader()
        writer.writerows(summaries)

    print(f"[saved] summary={summary_path}")


if __name__ == "__main__":
    main()
