from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_loader import Sample, load_dataset
from src.run_baselines import normalize_external_route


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


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", str(text).lower())


def ngrams(tokens: list[str], max_n: int) -> Counter[str]:
    feats: Counter[str] = Counter(tokens)
    if max_n >= 2:
        for n in range(2, max_n + 1):
            for idx in range(0, max(0, len(tokens) - n + 1)):
                feats[" ".join(tokens[idx : idx + n])] += 1
    return feats


class MultinomialNBRouter:
    def __init__(self, alpha: float = 1.0, ngram_max: int = 2) -> None:
        self.alpha = float(alpha)
        self.ngram_max = int(ngram_max)
        self.class_counts: Counter[str] = Counter()
        self.feature_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.feature_totals: Counter[str] = Counter()
        self.vocab: set[str] = set()

    def fit(self, samples: list[Sample]) -> None:
        for sample in samples:
            label = route_from_question_type(str(sample.meta.get("question_type", "")))
            if label == "default":
                continue
            feats = ngrams(tokenize(sample.question), self.ngram_max)
            self.class_counts[label] += 1
            for feat, count in feats.items():
                self.feature_counts[label][feat] += count
                self.feature_totals[label] += count
                self.vocab.add(feat)
        if not self.class_counts:
            raise ValueError("No trainable route labels found in --train.")

    def predict(self, question: str) -> tuple[str, str, dict[str, float]]:
        feats = ngrams(tokenize(question), self.ngram_max)
        labels = sorted(self.class_counts)
        total_docs = sum(self.class_counts.values())
        vocab_size = max(1, len(self.vocab))
        scores: dict[str, float] = {}
        for label in labels:
            logp = math.log(self.class_counts[label] / total_docs)
            denom = self.feature_totals[label] + self.alpha * vocab_size
            for feat, count in feats.items():
                feat_count = self.feature_counts[label][feat]
                logp += count * math.log((feat_count + self.alpha) / denom)
            scores[label] = logp
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_label = normalize_external_route(ranked[0][0])
        margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else 0.0
        reason = f"calibration-trained multinomial NB question router; margin={margin:.3f}"
        return best_label, reason, scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="Calibration JSONL with question_type labels.")
    parser.add_argument("--data", required=True, help="JSONL to route.")
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--ngram_max", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_samples = load_dataset(args.train)
    eval_samples = load_dataset(args.data)
    router = MultinomialNBRouter(alpha=args.alpha, ngram_max=args.ngram_max)
    router.fit(train_samples)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for sample in eval_samples:
            route_label, route_reason, scores = router.predict(sample.question)
            row: dict[str, Any] = {
                "qid": sample.qid,
                "question": sample.question,
                "route_label": route_label,
                "route_reason": route_reason,
                "router": "calibration_multinomial_nb",
                "scores": {k: round(v, 4) for k, v in scores.items()},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] {len(eval_samples)} routes -> {out_path}")


if __name__ == "__main__":
    main()
