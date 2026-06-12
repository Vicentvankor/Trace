from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.deepseek_client import DeepSeekClient
from eval.metrics import mean


CONSERVATIVE_ANSWER_PROMPT = """You answer LongMemEval-style personal memory questions using only the retrieved memory context.

Instructions:
- Use the retrieved memories as evidence. Do not use outside knowledge.
- If memories conflict, prefer the most recent directly relevant memory unless the question asks for an earlier value.
- If the question asks for a count, list, comparison, or time relation, compute it from the retrieved evidence.
- If the retrieved context is insufficient, answer exactly: INSUFFICIENT.
- Return only the final answer. Do not explain.

Retrieved memory context:
{context}

Question:
{question}

Final answer:"""


NON_CONSERVATIVE_ANSWER_PROMPT = """You answer personal memory questions using only the retrieved memory context.

Instructions:
- Use the retrieved memories as evidence. Do not use outside knowledge.
- Only answer INSUFFICIENT when there is truly no evidence in the retrieved memories.
- If there is partial or indirect evidence, provide the best supported short answer.
- If memories conflict, prefer the most recent directly relevant memory unless the question asks for an earlier value.
- If the question asks for a count, list, comparison, recommendation, preference, or time relation, compute the best supported answer from the retrieved evidence.
- Do not be conservative when evidence exists.
- Return only the final answer. Do not explain.

Retrieved memory context:
{context}

Question:
{question}

Final answer:"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Answer retrieval-baseline contexts with the shared LongMemEval reader protocol."
    )
    parser.add_argument("--retrieval_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--summary_csv", default="")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--thinking", default="disabled", choices=["disabled", "enabled"])
    parser.add_argument("--reasoning_effort", default="", choices=["", "low", "medium", "high", "max"])
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--max_output_tokens", type=int, default=96)
    parser.add_argument(
        "--prompt_mode",
        choices=["conservative", "non_conservative"],
        default="conservative",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_rows(path: Path, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(
                    f"{path}:{line_no}: {exc.msg}",
                    exc.doc,
                    exc.pos,
                ) from exc
    if limit > 0:
        rows = rows[:limit]
    return rows


def load_existing(path: Path) -> dict[str, dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return existing
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            qid = str(row.get("qid", ""))
            prediction = str(row.get("prediction", ""))
            if qid and prediction and prediction != "__ERROR__":
                existing[qid] = row
    return existing


def render_progress(done: int, total: int, width: int = 28) -> str:
    ratio = done / max(1, total)
    filled = int(ratio * width)
    return f"answer [{'#' * filled}{'-' * (width - filled)}] {done}/{total} ({ratio*100:5.1f}%)"


def answer_one(row: dict[str, Any], client: DeepSeekClient | None, args: argparse.Namespace) -> dict[str, Any]:
    out = dict(row)
    if args.mock:
        out["prediction"] = "INSUFFICIENT"
        out["reader_latency_ms"] = 0.0
        return out
    if client is None:
        raise RuntimeError("DeepSeek client required unless --mock is used")
    context = str(row.get("retrieved_context") or row.get("rendered_memories") or row.get("context") or "")
    template = CONSERVATIVE_ANSWER_PROMPT if args.prompt_mode == "conservative" else NON_CONSERVATIVE_ANSWER_PROMPT
    prompt = template.format(context=context, question=str(row.get("question", "")))
    response = client.chat(prompt, temperature=0.0, max_tokens=args.max_output_tokens)
    out["prediction"] = response.answer.strip() or "INSUFFICIENT"
    out["reader_model"] = args.model
    out["reader_prompt_mode"] = args.prompt_mode
    out["reader_latency_ms"] = round(response.latency_ms, 3)
    out["reader_prompt_tokens_est"] = len(prompt.split())
    return out


def error_row(row: dict[str, Any], error: Exception) -> dict[str, Any]:
    out = dict(row)
    out["prediction"] = "__ERROR__"
    out["reader_error"] = str(error)
    return out


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    by_type: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_type.setdefault(str(row.get("question_type", "unknown")), []).append(row)
    fieldnames = ["group", "n", "avg_context_tokens", "avg_prompt_tokens_est", "errors"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        groups = {"overall": rows}
        groups.update(by_type)
        for name, vals in groups.items():
            writer.writerow(
                {
                    "group": name,
                    "n": len(vals),
                    "avg_context_tokens": round(mean(float(r.get("rendered_memory_tokens", 0)) for r in vals), 2),
                    "avg_prompt_tokens_est": round(mean(float(r.get("reader_prompt_tokens_est", 0)) for r in vals), 2),
                    "errors": sum(1 for r in vals if r.get("prediction") == "__ERROR__"),
                }
            )


def main() -> None:
    args = parse_args()
    rows = load_rows(Path(args.retrieval_jsonl), args.limit)
    out_path = Path(args.output_jsonl)
    existing = {} if args.overwrite else load_existing(out_path)
    if args.overwrite and out_path.exists():
        out_path.unlink()
    pending = [row for row in rows if str(row.get("qid", "")) not in existing]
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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = len(existing)
    total = len(rows)
    started = time.perf_counter()
    if existing:
        print(f"[resume] loaded={len(existing)} pending={len(pending)} output={out_path}")
    print(render_progress(done, total), end="\r", flush=True)
    new_by_qid: dict[str, dict[str, Any]] = {}
    with out_path.open("a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as executor:
            futures = {executor.submit(answer_one, row, client, args): row for row in pending}
            for future in as_completed(futures):
                row = futures[future]
                try:
                    answered = future.result()
                except Exception as exc:
                    answered = error_row(row, exc)
                qid = str(answered.get("qid", ""))
                if qid:
                    new_by_qid[qid] = answered
                out_f.write(json.dumps(answered, ensure_ascii=False) + "\n")
                out_f.flush()
                done += 1
                print(render_progress(done, total), end="\r", flush=True)

    all_by_qid = dict(existing)
    all_by_qid.update(new_by_qid)
    ordered = [all_by_qid[str(row.get("qid", ""))] for row in rows if str(row.get("qid", "")) in all_by_qid]
    errors = sum(1 for row in ordered if row.get("prediction") == "__ERROR__")
    print(f"{render_progress(total, total)} elapsed={time.perf_counter()-started:.1f}s")
    print(f"[saved] {out_path} n={len(ordered)} errors={errors} missing={len(rows)-len(ordered)}")
    if args.summary_csv:
        write_summary(Path(args.summary_csv), ordered)
        print(f"[saved] {args.summary_csv}")


if __name__ == "__main__":
    main()
