from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.selectors import (
    select_ours_coverage,
    select_ours_min,
    select_ours_score,
    select_ours_sqrt_cost,
    select_relevance_topk,
)
from src.dataset_loader import MemoryItem, load_dataset


def parse_float_list(values: List[str]) -> List[float]:
    return [float(v) for v in values]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--budgets", nargs="+", default=["8", "16"])
    parser.add_argument("--alphas", nargs="+", default=["1.0"])
    parser.add_argument("--betas", nargs="+", default=["0.0", "0.1", "0.2", "0.5"])
    parser.add_argument("--gammas", nargs="+", default=["0.0", "0.2", "0.5", "0.8"])
    parser.add_argument("--cost_modes", nargs="+", default=["none", "sqrt", "ratio"])
    parser.add_argument("--include_coverage", action="store_true", help="Also sweep ours_coverage")
    parser.add_argument("--no_conflict", action="store_true", help="Fast sweep without pairwise conflict term")
    parser.add_argument("--resume", action="store_true", help="Reuse rows already present in output_csv")
    parser.add_argument("--output_csv", required=True)
    return parser.parse_args()


def load_answer_sessions(path: Path) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ids = row.get("meta", {}).get("answer_session_ids", [])
            out[str(row["qid"])] = {str(x) for x in ids}
    return out


def select_by_mode(
    memories: List[MemoryItem],
    question: str,
    budget: int,
    alpha: float,
    beta: float,
    gamma: float,
    cost_mode: str,
) -> List[MemoryItem]:
    if cost_mode == "none":
        return select_ours_score(memories, question, budget, alpha=alpha, beta=beta, gamma=gamma)
    if cost_mode == "sqrt":
        return select_ours_sqrt_cost(memories, question, budget, alpha=alpha, beta=beta, gamma=gamma)
    if cost_mode == "ratio":
        return select_ours_min(memories, question, budget, alpha=alpha, beta=beta, gamma=gamma)
    raise ValueError(f"Unsupported cost_mode: {cost_mode}")


def compute_recall(
    selected_ids: Iterable[str],
    gold_ids: Set[str],
) -> Dict[str, float]:
    selected = {str(x) for x in selected_ids}
    overlap = selected & gold_ids
    return {
        "hit_any": 1.0 if overlap else 0.0,
        "full_cover": 1.0 if gold_ids and gold_ids <= selected else 0.0,
        "session_recall": (len(overlap) / len(gold_ids)) if gold_ids else 0.0,
        "covered": float(len(overlap)),
        "gold": float(len(gold_ids)),
    }


def relevance_score(question: str, memory_text: str) -> float:
    import re

    q = set(re.findall(r"[a-z0-9]+", question.lower()))
    m = set(re.findall(r"[a-z0-9]+", memory_text.lower()))
    if not q or not m:
        return 0.0
    return len(q & m) / max(1, len(q | m))


def fast_select_no_conflict(
    memories: List[MemoryItem],
    question: str,
    budget: int,
    alpha: float,
    beta: float,
    cost_mode: str,
) -> List[MemoryItem]:
    if not memories or budget <= 0:
        return []
    min_t = min(m.time for m in memories)
    max_t = max(m.time for m in memories)
    denom_t = max(1, max_t - min_t)
    ranked = []
    for m in memories:
        rel = relevance_score(question, m.text)
        rec = (m.time - min_t) / denom_t
        score = alpha * rel + beta * rec
        if cost_mode == "none":
            value = score
        elif cost_mode == "sqrt":
            value = score / math.sqrt(max(1, m.tokens))
        elif cost_mode == "ratio":
            value = score / max(1, m.tokens)
        else:
            raise ValueError(f"Unsupported cost_mode: {cost_mode}")
        ranked.append((value, m.time, m))
    ranked.sort(reverse=True, key=lambda x: (x[0], x[1]))
    return sorted([m for _, _, m in ranked[:budget]], key=lambda m: m.time)


def summarize(rows: List[Dict[str, float]]) -> Dict[str, float]:
    n = max(1, len(rows))
    gold_total = sum(r["gold"] for r in rows)
    return {
        "hit_any_rate": sum(r["hit_any"] for r in rows) / n,
        "full_cover_rate": sum(r["full_cover"] for r in rows) / n,
        "mean_session_recall": sum(r["session_recall"] for r in rows) / n,
        "micro_session_recall": (sum(r["covered"] for r in rows) / gold_total) if gold_total else 0.0,
    }


def row_key(row: Dict[str, object]) -> Tuple[str, str, str, str, str, str]:
    return (
        str(row["method"]),
        str(row["budget"]),
        str(row.get("alpha", "")),
        str(row.get("beta", "")),
        str(row.get("gamma", "")),
        str(row.get("cost_mode", "")),
    )


def load_existing_rows(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    rows.sort(key=lambda r: (int(r["budget"]), -float(r["hit_any_rate"]), -float(r["mean_session_recall"])))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data)
    answer_sessions = load_answer_sessions(Path(args.data))
    budgets = [int(x) for x in args.budgets]
    alphas = parse_float_list(args.alphas)
    betas = parse_float_list(args.betas)
    gammas = parse_float_list(args.gammas)
    if args.no_conflict:
        gammas = [0.0]

    out = Path(args.output_csv)
    out_rows: List[Dict[str, object]] = load_existing_rows(out) if args.resume else []
    done = {row_key(r) for r in out_rows}
    if out_rows:
        print(f"[resume] loaded {len(out_rows)} existing rows from {out}")

    for budget in budgets:
        rel_out = {
                "method": "relevance_topk",
                "budget": budget,
                "alpha": "",
                "beta": "",
                "gamma": "",
                "cost_mode": "",
            }
        if row_key(rel_out) not in done:
            rel_rows = []
            for sample in samples:
                selected = select_relevance_topk(sample.memory_bank, sample.question, budget)
                rel_rows.append(compute_recall([m.id for m in selected], answer_sessions.get(sample.qid, set())))
            rel_summary = summarize(rel_rows)
            rel_out.update({k: round(v, 4) for k, v in rel_summary.items()})
            out_rows.append(rel_out)
            done.add(row_key(rel_out))
            write_rows(out, out_rows)
            print(f"[done] relevance_topk budget={budget} hit_any={rel_out['hit_any_rate']} recall={rel_out['mean_session_recall']}")
        else:
            print(f"[skip] relevance_topk budget={budget}")

        for alpha in alphas:
            for beta in betas:
                for gamma in gammas:
                    if args.include_coverage:
                        cfg = {
                            "method": "ours_coverage",
                            "budget": budget,
                            "alpha": alpha,
                            "beta": beta,
                            "gamma": gamma,
                            "cost_mode": "coverage",
                        }
                        if row_key(cfg) in done:
                            print(f"[skip] coverage budget={budget} alpha={alpha} beta={beta} gamma={gamma}")
                        else:
                            rows = []
                            for sample in samples:
                                selected = select_ours_coverage(
                                    sample.memory_bank,
                                    sample.question,
                                    budget,
                                    alpha=alpha,
                                    beta=beta,
                                    gamma=gamma,
                                )
                                rows.append(
                                    compute_recall(
                                        [m.id for m in selected],
                                        answer_sessions.get(sample.qid, set()),
                                    )
                                )
                            summary = summarize(rows)
                            cfg.update({k: round(v, 4) for k, v in summary.items()})
                            out_rows.append(cfg)
                            done.add(row_key(cfg))
                            write_rows(out, out_rows)
                            print(
                                f"[done] coverage budget={budget} alpha={alpha} beta={beta} gamma={gamma} "
                                f"hit_any={cfg['hit_any_rate']} recall={cfg['mean_session_recall']}"
                            )

                    for cost_mode in args.cost_modes:
                        cfg = {
                            "method": "ours",
                            "budget": budget,
                            "alpha": alpha,
                            "beta": beta,
                            "gamma": gamma,
                            "cost_mode": cost_mode,
                        }
                        if row_key(cfg) in done:
                            print(f"[skip] budget={budget} alpha={alpha} beta={beta} gamma={gamma} cost={cost_mode}")
                            continue

                        rows = []
                        for sample in samples:
                            if args.no_conflict:
                                selected = fast_select_no_conflict(
                                    sample.memory_bank,
                                    sample.question,
                                    budget,
                                    alpha,
                                    beta,
                                    cost_mode,
                                )
                            else:
                                selected = select_by_mode(
                                    sample.memory_bank,
                                    sample.question,
                                    budget,
                                    alpha,
                                    beta,
                                    gamma,
                                    cost_mode,
                                )
                            rows.append(
                                compute_recall(
                                    [m.id for m in selected],
                                    answer_sessions.get(sample.qid, set()),
                                )
                            )
                        summary = summarize(rows)
                        cfg.update({k: round(v, 4) for k, v in summary.items()})
                        out_rows.append(cfg)
                        done.add(row_key(cfg))
                        write_rows(out, out_rows)
                        print(
                            f"[done] budget={budget} alpha={alpha} beta={beta} gamma={gamma} "
                            f"cost={cost_mode} hit_any={cfg['hit_any_rate']} recall={cfg['mean_session_recall']}"
                        )

    write_rows(out, out_rows)
    print(f"[saved] {out} rows={len(out_rows)}")
    print("Top rows:")
    for row in out_rows[:10]:
        print(row)


if __name__ == "__main__":
    main()
