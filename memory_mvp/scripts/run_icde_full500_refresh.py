#!/usr/bin/env python3
"""Resume the ICDE full-500 baseline refresh.

This script is intentionally conservative: it first checks the DeepSeek API,
then resumes prediction files, judges only complete non-error prediction files,
and finally builds a paper-table artifact. It exits before spending requests if
the API returns an account/balance error.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
DATA = ROOT / "data/processed/longmemeval_s_500.jsonl"
OUT = ROOT / "results/icde_full500_baseline_refresh_20260604/s500_full500"
TRACE = (
    ROOT
    / "results/trace_rd_physical_clean_full500_20260603/"
    "s500_full500_fresh_codebook_v12_ku_ms_temp/"
    "judged_trace_rd_physical_codebook_v12_ku_ms_temp.jsonl"
)


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def api_smoke(model: str) -> None:
    code = (
        "from memory_mvp.api.deepseek_client import DeepSeekClient\n"
        "import sys\n"
        "try:\n"
        "    c=DeepSeekClient(model=%r,max_retries=0,request_timeout=20)\n"
        "    r=c.chat('Return exactly OK.',temperature=0,max_tokens=4)\n"
        "    print(r.answer)\n"
        "except Exception as e:\n"
        "    print(str(e))\n"
        "    sys.exit(2)\n"
    ) % model
    print("[api] checking DeepSeek availability", flush=True)
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, text=True, capture_output=True)
    if proc.returncode != 0:
        print("[api] DeepSeek check failed; not starting expensive jobs.", file=sys.stderr)
        if proc.stdout.strip():
            print(proc.stdout.strip(), file=sys.stderr)
        if proc.stderr.strip():
            print(proc.stderr.strip(), file=sys.stderr)
        raise SystemExit(2)
    print(proc.stdout.strip(), flush=True)


def jsonl_status(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    n = 0
    errors = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n += 1
            row = json.loads(line)
            if row.get("request_error") or row.get("prediction") == "__ERROR__":
                errors += 1
    return n, errors


def ensure_complete_prediction(path: Path, expected_n: int = 500) -> bool:
    n, errors = jsonl_status(path)
    ok = n == expected_n and errors == 0
    status = "ok" if ok else "not-ready"
    print(f"[prediction {status}] {path} n={n} errors={errors}", flush=True)
    return ok


def judge_prediction(pred: Path, judged: Path, model: str, workers: int) -> bool:
    if not ensure_complete_prediction(pred):
        return False
    run(
        [
            sys.executable,
            "memory_mvp/src/judge_predictions.py",
            "--data",
            str(DATA),
            "--predictions",
            str(pred),
            "--output_jsonl",
            str(judged),
            "--summary_csv",
            str(judged.with_suffix("").as_posix() + "_summary.csv"),
            "--model",
            model,
            "--max_workers",
            str(workers),
            "--request_retries",
            "5",
            "--request_retry_base",
            "0.8",
        ]
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--skip_api_smoke", action="store_true")
    parser.add_argument("--skip_predictions", action="store_true")
    parser.add_argument("--skip_judge", action="store_true")
    args = parser.parse_args()

    if not args.skip_api_smoke:
        api_smoke(args.model)

    OUT.mkdir(parents=True, exist_ok=True)

    if not args.skip_predictions:
        run(
            [
                sys.executable,
                "memory_mvp/src/run_baselines.py",
                "--data",
                str(DATA),
                "--methods",
                "full_context",
                "relevance_topk",
                "adaptive_stale_filtered_relevance",
                "llm_reranker",
                "--budgets",
                "4096",
                "8192",
                "--budget_mode",
                "token",
                "--output_dir",
                str(OUT / "raw_retrieval"),
                "--summary_csv",
                "summary.csv",
                "--model",
                args.model,
                "--max_workers",
                str(args.workers),
                "--max_output_tokens",
                "64",
                "--prompt_mode",
                "strict_answer",
                "--request_retries",
                "5",
                "--request_retry_base",
                "0.8",
            ]
        )
        run(
            [
                sys.executable,
                "memory_mvp/src/run_baselines.py",
                "--data",
                str(DATA),
                "--methods",
                "query_compaction",
                "structured_evidence_compiler",
                "operation_aware_llm_compiler",
                "--budgets",
                "8192",
                "--budget_mode",
                "token",
                "--output_dir",
                str(OUT / "llm_rewriting"),
                "--summary_csv",
                "summary.csv",
                "--model",
                args.model,
                "--max_workers",
                str(args.workers),
                "--max_output_tokens",
                "192",
                "--prompt_mode",
                "strict_answer",
                "--request_retries",
                "5",
                "--request_retry_base",
                "0.8",
            ]
        )
        run(
            [
                sys.executable,
                "memory_mvp/src/run_external_memory_baselines.py",
                "--data",
                str(DATA),
                "--methods",
                "mem0_style",
                "mem0g_style",
                "magma_style",
                "--budget",
                "8192",
                "--output_dir",
                str(OUT / "memory_systems"),
                "--model",
                args.model,
                "--max_workers",
                str(args.workers),
                "--max_output_tokens",
                "96",
                "--request_retries",
                "5",
                "--request_retry_base",
                "0.8",
            ]
        )

    entries: list[tuple[str, Path]] = [
        ("full context", OUT / "raw_retrieval/predictions_full_context_kall.jsonl"),
        ("relevance top-k", OUT / "raw_retrieval/predictions_relevance_topk_k4096.jsonl"),
        ("adaptive stale raw", OUT / "raw_retrieval/predictions_adaptive_stale_filtered_relevance_k8192.jsonl"),
        ("LLM reranker", OUT / "raw_retrieval/predictions_llm_reranker_k8192.jsonl"),
        ("query compaction", OUT / "llm_rewriting/predictions_query_compaction_k8192.jsonl"),
        ("LLM evidence compiler", OUT / "llm_rewriting/predictions_structured_evidence_compiler_k8192.jsonl"),
        (
            "contract-aware LLM compiler",
            OUT / "llm_rewriting/predictions_operation_aware_llm_compiler_k8192.jsonl",
        ),
        ("Mem0", OUT / "memory_systems/predictions_mem0_style_k8192.jsonl"),
        ("Mem0g", OUT / "memory_systems/predictions_mem0g_style_k8192.jsonl"),
        ("MAGMA", OUT / "memory_systems/predictions_magma_style_k8192.jsonl"),
    ]

    judged_entries: list[tuple[str, Path]] = []
    judge_dir = OUT / "judged"
    judge_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_judge:
        for name, pred in entries:
            safe = (
                name.lower()
                .replace(" ", "_")
                .replace("-", "_")
                .replace("/", "_")
                .replace("(", "")
                .replace(")", "")
            )
            judged = judge_dir / f"judged_{safe}.jsonl"
            if judge_prediction(pred, judged, args.model, args.workers):
                judged_entries.append((name, judged))
    else:
        for name, _pred in entries:
            safe = name.lower().replace(" ", "_").replace("-", "_").replace("/", "_")
            judged = judge_dir / f"judged_{safe}.jsonl"
            if judged.exists():
                judged_entries.append((name, judged))

    if TRACE.exists():
        judged_entries.append(("TRACE RD-codebook", TRACE))

    table_cmd = [
        sys.executable,
        "memory_mvp/src/build_main_results_table.py",
        "--data",
        str(DATA),
        "--output_csv",
        str(OUT / "fresh_main_table.csv"),
        "--output_md",
        str(OUT / "fresh_main_table.md"),
    ]
    for name, path in judged_entries:
        table_cmd += ["--entry", f"{name}={path}"]
    run(table_cmd)


if __name__ == "__main__":
    main()
