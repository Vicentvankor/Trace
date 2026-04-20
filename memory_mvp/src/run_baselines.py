from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.deepseek_client import DeepSeekClient
from eval.metrics import classify_error, exact_match, mean, simple_f1
from prompt.template import build_prompt
from retrieval.selectors import select_full_context, select_recency_topk
from src.dataset_loader import Sample, load_dataset


def estimate_input_tokens(sample: Sample, selected_count: int) -> int:
    base = 40 + len(sample.question.split())
    if selected_count <= 0:
        return base
    avg = sum(m.tokens for m in sample.memory_bank) / max(1, len(sample.memory_bank))
    return int(base + selected_count * avg)


def mock_answer(sample: Sample) -> str:
    # Deterministic-ish fallback for local smoke tests.
    if sample.answer == "INSUFFICIENT":
        return "INSUFFICIENT"
    if random.random() < 0.8:
        return sample.answer
    return "INSUFFICIENT"


def run_method(
    samples: List[Sample],
    method: str,
    budget: str,
    output_path: Path,
    use_mock: bool,
    client: DeepSeekClient | None,
) -> Dict[str, float]:
    rows = []
    em_scores = []
    f1_scores = []
    latencies = []
    input_tokens = []

    k = None
    if budget != "all":
        k = int(budget)

    for s in samples:
        if method == "full_context":
            selected = select_full_context(s.memory_bank)
        elif method == "recency_topk":
            if k is None:
                raise ValueError("recency_topk requires integer budget")
            selected = select_recency_topk(s.memory_bank, k)
        else:
            raise ValueError(f"Unsupported method: {method}")

        prompt = build_prompt(selected, s.question)
        if use_mock:
            pred = mock_answer(s)
            latency_ms = 1.0
        else:
            if client is None:
                raise RuntimeError("DeepSeek client is required unless --mock is used.")
            resp = client.chat(prompt)
            pred = resp.answer
            latency_ms = resp.latency_ms

        em = exact_match(pred, s.answer)
        f1 = simple_f1(pred, s.answer)
        est_tokens = estimate_input_tokens(s, len(selected))

        rows.append(
            {
                "qid": s.qid,
                "method": method,
                "budget": budget,
                "question": s.question,
                "gold": s.answer,
                "prediction": pred,
                "selected_memory_ids": [m.id for m in selected],
                "num_selected": len(selected),
                "estimated_input_tokens": est_tokens,
                "latency_ms": round(latency_ms, 3),
                "exact_match": em,
                "f1": round(f1, 4),
                "error_type": classify_error(s.answer, pred),
            }
        )
        em_scores.append(em)
        f1_scores.append(f1)
        latencies.append(latency_ms)
        input_tokens.append(est_tokens)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "method": method,
        "budget": budget,
        "n": len(samples),
        "accuracy_em": round(mean(em_scores), 4),
        "f1": round(mean(f1_scores), 4),
        "avg_input_tokens": round(mean(input_tokens), 2),
        "avg_latency_ms": round(mean(latencies), 2),
        "predictions_file": str(output_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to jsonl dataset")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["full_context", "recency_topk"],
        choices=["full_context", "recency_topk"],
    )
    parser.add_argument("--budgets", nargs="+", default=["4", "8", "16", "32"])
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--summary_csv", default="summary.csv")
    parser.add_argument("--mock", action="store_true", help="Skip API calls and use mock outputs")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    samples = load_dataset(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = None if args.mock else DeepSeekClient()
    summaries: List[Dict[str, float]] = []

    for method in args.methods:
        budgets = ["all"] if method == "full_context" else args.budgets
        for budget in budgets:
            pred_file = output_dir / f"predictions_{method}_k{budget}.jsonl"
            summary = run_method(
                samples=samples,
                method=method,
                budget=budget,
                output_path=pred_file,
                use_mock=args.mock,
                client=client,
            )
            summaries.append(summary)
            print(
                f"[done] method={summary['method']} budget={summary['budget']} "
                f"acc={summary['accuracy_em']:.4f} f1={summary['f1']:.4f}"
            )

    summary_path = output_dir / args.summary_csv
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "budget",
                "n",
                "accuracy_em",
                "f1",
                "avg_input_tokens",
                "avg_latency_ms",
                "predictions_file",
            ],
        )
        writer.writeheader()
        writer.writerows(summaries)

    print(f"[saved] summary={summary_path}")


if __name__ == "__main__":
    main()
