from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError as e:
    raise SystemExit(
        "matplotlib is required for plotting. Install with: pip install -r requirements.txt"
    ) from e


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument("--output_png", required=True)
    return parser.parse_args()


def load_summary(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def key_sort(method_budget: Tuple[str, str]) -> Tuple[str, int]:
    method, budget = method_budget
    if budget == "all":
        return method, 10**9
    return method, int(budget)


def main() -> None:
    args = parse_args()
    rows = load_summary(Path(args.summary_csv))
    grouped: Dict[str, List[Tuple[str, float]]] = {}
    for row in rows:
        method = row["method"]
        budget = row["budget"]
        acc = float(row["accuracy_em"])
        grouped.setdefault(method, []).append((budget, acc))

    plt.figure(figsize=(7, 4.5))
    for method, pairs in grouped.items():
        sorted_pairs = sorted(pairs, key=key_sort)
        x = []
        y = []
        for budget, acc in sorted_pairs:
            if budget == "all":
                continue
            x.append(int(budget))
            y.append(acc)
        if x:
            plt.plot(x, y, marker="o", label=method)

    plt.xlabel("Memory Budget (count)")
    plt.ylabel("Accuracy (Exact Match)")
    plt.title("Accuracy vs Memory Budget")
    plt.grid(True, alpha=0.2)
    plt.legend()
    out = Path(args.output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
