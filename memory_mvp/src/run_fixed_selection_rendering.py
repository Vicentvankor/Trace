from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.deepseek_client import DeepSeekClient
from eval.metrics import classify_error, exact_match, simple_f1
from prompt.template import build_prompt, format_composed_memories
from src.dataset_loader import MemoryItem, Sample, load_dataset
from src.run_baselines import (
    estimate_input_tokens,
    estimate_memory_tokens,
    estimate_rendered_memory_tokens,
    heuristic_route_v8,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a controlled rendering ablation: reuse selected_memory_ids from an existing "
            "prediction file, but render the same memories with a specified composition mode."
        )
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--source_predictions", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--summary_json", default="")
    parser.add_argument("--render_composition_mode", default="chronological")
    parser.add_argument("--method_name", default="same_selection_raw")
    parser.add_argument("--prompt_mode", default="strict_answer")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--thinking", default="disabled", choices=["disabled", "enabled"])
    parser.add_argument("--reasoning_effort", default="", choices=["", "low", "medium", "high", "max"])
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--max_output_tokens", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail_fast", action="store_true")
    return parser.parse_args()


def render_progress(done: int, total: int, prefix: str, width: int = 28) -> str:
    ratio = done / max(1, total)
    filled = int(ratio * width)
    return f"{prefix} [{'#' * filled}{'-' * (width - filled)}] {done}/{total} ({ratio*100:5.1f}%)"


def load_source_rows(path: Path) -> Dict[str, Dict]:
    rows: Dict[str, Dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("qid", ""))
            if qid:
                rows[qid] = row
    return rows


def load_completed(path: Path) -> Dict[str, Dict]:
    if not path.exists():
        return {}
    rows: Dict[str, Dict] = {}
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


def selected_from_source(sample: Sample, source_row: Dict) -> List[MemoryItem]:
    by_id = {str(memory.id): memory for memory in sample.memory_bank}
    selected: List[MemoryItem] = []
    missing: list[str] = []
    for mid in source_row.get("selected_memory_ids", []):
        key = str(mid)
        memory = by_id.get(key)
        if memory is None:
            missing.append(key)
            continue
        selected.append(memory)
    if missing:
        # Keep the row runnable but make the mismatch visible in the output.
        source_row["_missing_selected_memory_ids"] = missing
    return selected


def resolve_trace_rendering(
    sample: Sample,
    composition_mode: str,
    prompt_mode: str,
) -> tuple[str, str, str, str]:
    """Resolve a TRACE contract policy while keeping selected IDs fixed."""
    if composition_mode != "heuristic_routed_bec_v8":
        return composition_mode, prompt_mode, "", ""

    route_label, route_reason = heuristic_route_v8(sample)
    if route_label == "assistant-recall":
        effective_mode = "assistant_recall_evidence_table"
    elif route_label == "knowledge-update":
        effective_mode = "personal_fact_evidence_table"
    elif route_label == "single-session-preference":
        effective_mode = "preference_profile_composition"
    elif route_label == "multi-session":
        effective_mode = "multi_session_evidence_chain"
    elif route_label == "temporal-reasoning":
        effective_mode = "temporal_fact_snippet_table"
    else:
        effective_mode = "chronological"

    effective_prompt = prompt_mode
    if route_label == "single-session-preference":
        effective_prompt = "preference_recommendation_answer"
    return effective_mode, effective_prompt, route_label, route_reason


def mock_answer(sample: Sample) -> str:
    if sample.answer == "INSUFFICIENT":
        return "INSUFFICIENT"
    if abs(hash((sample.qid, "fixed_selection_rendering"))) % 10 < 7:
        return sample.answer
    return "INSUFFICIENT"


def infer_one(
    sample: Sample,
    source_row: Dict,
    client: DeepSeekClient | None,
    args: argparse.Namespace,
) -> Dict:
    selected = selected_from_source(sample, source_row)
    effective_mode, effective_prompt, route_label, route_reason = resolve_trace_rendering(
        sample,
        args.render_composition_mode,
        args.prompt_mode,
    )
    rendered_memories = format_composed_memories(selected, sample.question, mode=effective_mode)
    prompt = build_prompt(selected, sample.question, mode=effective_prompt, composition_mode=effective_mode)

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
        "method": args.method_name,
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
        "rendered_memory_tokens": estimate_rendered_memory_tokens(rendered_memories),
        "estimated_input_tokens": estimate_input_tokens(prompt),
        "latency_ms": round(latency_ms, 3),
        "exact_match": em,
        "f1": round(f1, 4),
        "error_type": classify_error(sample.answer, pred),
        "model": args.model,
        "prompt_mode": args.prompt_mode,
        "effective_prompt_mode": effective_prompt,
        "composition_mode": args.render_composition_mode,
        "effective_composition_mode": effective_mode,
        "heuristic_route_label": route_label,
        "heuristic_route_reason": route_reason,
        "source_method": source_row.get("method", ""),
        "source_composition_mode": source_row.get("composition_mode", ""),
        "source_effective_composition_mode": source_row.get("effective_composition_mode", ""),
        "source_prediction": source_row.get("prediction", ""),
        "source_judge_correct": source_row.get("judge_correct", None),
        "missing_selected_memory_ids": source_row.get("_missing_selected_memory_ids", []),
    }


def error_row(sample: Sample, source_row: Dict, args: argparse.Namespace, error: Exception) -> Dict:
    return {
        "qid": sample.qid,
        "method": args.method_name,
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
        "prompt_mode": args.prompt_mode,
        "composition_mode": args.render_composition_mode,
        "effective_composition_mode": args.render_composition_mode,
        "source_method": source_row.get("method", ""),
        "source_composition_mode": source_row.get("composition_mode", ""),
        "source_effective_composition_mode": source_row.get("effective_composition_mode", ""),
        "source_prediction": source_row.get("prediction", ""),
        "source_judge_correct": source_row.get("judge_correct", None),
        "missing_selected_memory_ids": [],
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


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
    pending: List[Tuple[int, Sample]] = [
        (idx, sample) for idx, sample in enumerate(samples) if sample.qid not in completed
    ]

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

    prefix = f"{args.method_name}:{args.render_composition_mode}"
    total = len(samples)
    done = len(completed)
    started = time.perf_counter()
    if completed:
        print(f"[resume] loaded={len(completed)} pending={len(pending)} output={out_path}")
    print(render_progress(done, total, prefix), end="\r", flush=True)

    new_rows: Dict[str, Dict] = {}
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
                print(render_progress(done, total, prefix), end="\r", flush=True)

    print(f"{render_progress(total, total, prefix)} elapsed={time.perf_counter() - started:.1f}s")

    all_rows = dict(completed)
    all_rows.update(new_rows)
    ordered = [all_rows[sample.qid] for sample in samples if sample.qid in all_rows]
    summary = {
        "method": args.method_name,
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
        "render_composition_mode": args.render_composition_mode,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
