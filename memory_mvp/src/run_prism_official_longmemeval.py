from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_loader import MemoryItem, Sample, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run official PRISM/mmem retrieval over LongMemEval memory banks."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--prism_root", default="/home/trace_memory/PRISM_official")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--embedding_model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--rerank_top_n", type=int, default=5)
    parser.add_argument("--display_mode", choices=["summary", "detail"], default="detail")
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--request_retries", type=int, default=6)
    parser.add_argument("--request_timeout", type=float, default=120.0)
    parser.add_argument("--disable_causal_consolidation", action="store_true")
    parser.add_argument("--no_rerank", action="store_true")
    parser.add_argument("--force_reingest", action="store_true")
    return parser.parse_args()


def add_prism_to_path(prism_root: str) -> None:
    root = Path(prism_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"PRISM root does not exist: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def safe_qid(qid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", qid)[:120] or "sample"


def estimate_text_tokens(text: str) -> int:
    return max(1, len(str(text).split()))


def format_chunk(memory: MemoryItem) -> str:
    return f"[Memory id={memory.id} | time={memory.time}]\n{memory.text}"


def memory_id_from_chunk(raw: str) -> str:
    match = re.search(r"\[Memory id=([^|\]]+)", raw)
    return match.group(1).strip() if match else ""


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
            if qid and not row.get("error"):
                existing[qid] = row
    return existing


def build_config(args: argparse.Namespace):
    from mmem.config import MMemConfig

    cfg = MMemConfig()
    cfg.llm.api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
    cfg.llm.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
    cfg.llm.extraction_model = args.model
    cfg.llm.causal_model = args.model
    cfg.llm.qa_model = args.model
    cfg.llm.judge_model = args.model
    cfg.llm.max_retries = args.request_retries
    cfg.llm.timeout = args.request_timeout
    cfg.embedding.model_name = args.embedding_model
    cfg.embedding.device = args.device
    cfg.retrieval.enable_reranking = not args.no_rerank
    cfg.retrieval.rerank_top_n = args.rerank_top_n
    cfg.retrieval.top_k = args.top_k
    cfg.retrieval.display_mode = args.display_mode
    if args.disable_causal_consolidation:
        cfg.write.enable_causal_consolidation = False
    return cfg


def load_or_build_pipeline(
    sample: Sample,
    checkpoint_root: Path,
    cfg: Any,
    embedder: Any,
    llm_client: Any,
    force_reingest: bool,
):
    from mmem.ingestion.pipeline import IngestionPipeline

    checkpoint_dir = checkpoint_root / safe_qid(sample.qid)
    checkpoint_exists = (
        (checkpoint_dir / "graph.json").exists()
        and (checkpoint_dir / "faiss").exists()
        and (checkpoint_dir / "pipeline_state.json").exists()
    )
    if checkpoint_exists and not force_reingest:
        pipeline = IngestionPipeline.load_checkpoint(
            checkpoint_dir,
            config=cfg,
            embedder=embedder,
            llm_client=llm_client,
        )
        return pipeline, {"loaded_from_checkpoint": True, "checkpoint_dir": str(checkpoint_dir)}

    pipeline = IngestionPipeline(config=cfg, embedder=embedder, llm_client=llm_client)
    memories = sorted(sample.memory_bank, key=lambda m: (m.time, m.id))
    t0 = time.perf_counter()
    for memory in memories:
        pipeline.ingest(format_chunk(memory))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    pipeline.save_checkpoint(checkpoint_dir)
    return pipeline, {
        "loaded_from_checkpoint": False,
        "checkpoint_dir": str(checkpoint_dir),
        "ingest_sec": round(time.perf_counter() - t0, 3),
        "ingested_memories": len(memories),
    }


def selected_memory_ids(retrieval: Any, pipeline: Any) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for bundle in retrieval.bundles:
        episode = pipeline.graph.get_node(bundle.episode_id)
        source_chunk_ids = getattr(episode, "source_chunk_ids", []) if episode is not None else []
        for chunk_id in source_chunk_ids:
            raw = pipeline.chunk_store.get(chunk_id)
            if not raw:
                continue
            memory_id = memory_id_from_chunk(raw)
            if memory_id and memory_id not in seen:
                seen.add(memory_id)
                ids.append(memory_id)
    return ids


def run_one(args: argparse.Namespace, sample: Sample, cfg: Any, embedder: Any, llm_client: Any) -> dict[str, Any]:
    from mmem.retrieval.search import bundle_search

    t0 = time.perf_counter()
    pipeline, ingest_meta = load_or_build_pipeline(
        sample=sample,
        checkpoint_root=Path(args.checkpoint_dir),
        cfg=cfg,
        embedder=embedder,
        llm_client=llm_client,
        force_reingest=args.force_reingest,
    )
    t1 = time.perf_counter()
    retrieval = bundle_search(
        sample.question,
        pipeline.graph,
        pipeline.vector_store,
        embedder,
        config=cfg,
        top_k=args.top_k,
        display_mode=args.display_mode,
        chunk_store=pipeline.chunk_store,
        llm_client=llm_client,
    )
    selected_ids = selected_memory_ids(retrieval, pipeline)
    context = retrieval.context_text
    return {
        "qid": sample.qid,
        "method": "prism_official_mmem",
        "budget": args.budget,
        "question": sample.question,
        "gold": sample.answer,
        "prediction": "__PENDING__",
        "retrieved_context": context,
        "selected_memory_ids": selected_ids,
        "composed_memory_ids": selected_ids,
        "num_selected": len(selected_ids),
        "raw_selected_memory_tokens": "",
        "rendered_memory_tokens": estimate_text_tokens(context),
        "estimated_input_tokens": estimate_text_tokens(context) + estimate_text_tokens(sample.question) + 48,
        "question_type": sample.meta.get("question_type", ""),
        "official_style_note": "Official PRISM/mmem code path: IngestionPipeline graph construction + bundle_search + optional N3 LLM reranker; LongMemEval same-protocol reader/judge.",
        "prism_root": str(Path(args.prism_root).resolve()),
        "prism_display_mode": args.display_mode,
        "prism_top_k": args.top_k,
        "prism_rerank_top_n": args.rerank_top_n,
        "prism_reranking": not args.no_rerank,
        "bundles_count": len(retrieval.bundles),
        "best_bundle_score": retrieval.bundles[0].score if retrieval.bundles else None,
        "best_bundle_path": retrieval.bundles[0].best_path if retrieval.bundles else None,
        "retrieval_debug": retrieval.debug_info,
        "ingest_meta": ingest_meta,
        "ingest_or_load_sec": round(t1 - t0, 3),
        "retrieval_total_sec": round(time.perf_counter() - t1, 3),
    }


def error_row(args: argparse.Namespace, sample: Sample, exc: Exception) -> dict[str, Any]:
    return {
        "qid": sample.qid,
        "method": "prism_official_mmem",
        "budget": args.budget,
        "question": sample.question,
        "gold": sample.answer,
        "prediction": "__ERROR__",
        "retrieved_context": "",
        "selected_memory_ids": [],
        "composed_memory_ids": [],
        "num_selected": 0,
        "rendered_memory_tokens": 0,
        "estimated_input_tokens": 0,
        "question_type": sample.meta.get("question_type", ""),
        "error": f"{type(exc).__name__}: {exc}",
    }


def render_progress(done: int, total: int, width: int = 28) -> str:
    ratio = done / max(1, total)
    filled = int(ratio * width)
    return f"prism_official [{'#' * filled}{'-' * (width - filled)}] {done}/{total} ({ratio*100:5.1f}%)"


def main() -> None:
    args = parse_args()
    add_prism_to_path(args.prism_root)

    from mmem.utils.embedding import EmbeddingModel
    from mmem.utils.llm import LLMClient

    cfg = build_config(args)
    embedder = EmbeddingModel(config=cfg.embedding)
    llm_client = LLMClient(config=cfg.llm)

    samples = load_dataset(args.data)
    if args.limit > 0:
        samples = samples[: args.limit]

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    existing = load_existing(out_path)

    done = len([s for s in samples if s.qid in existing])
    print(render_progress(done, len(samples)), flush=True)
    with out_path.open("a", encoding="utf-8") as out_f:
        for sample in samples:
            if sample.qid in existing:
                continue
            try:
                row = run_one(args, sample, cfg, embedder, llm_client)
            except Exception as exc:
                row = error_row(args, sample, exc)
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()
            done += 1
            print(render_progress(done, len(samples)), flush=True)

    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
