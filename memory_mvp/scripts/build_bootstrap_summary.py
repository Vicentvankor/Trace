from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper_freeze_20260521"


FILES = [
    ("LongMemEval-S500", OUT / "bootstrap_s500_tcmc_v4_vs_routed_bec.csv"),
    ("LongMemEval-Mixed-Stress", OUT / "bootstrap_mixed_tcmc_v4_vs_routed_bec.csv"),
    ("LoCoMo-QA500 Temporal", OUT / "bootstrap_locomo_temporal_tcmc_vs_routed_bec.csv"),
]


def read_one(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def main() -> None:
    rows = []
    for dataset, path in FILES:
        row = read_one(path)
        row["dataset"] = dataset
        rows.append(row)

    csv_path = OUT / "bootstrap_ci_summary.csv"
    fields = [
        "dataset",
        "filter_group",
        "n",
        "a_name",
        "a_acc",
        "a_ci_low",
        "a_ci_high",
        "b_name",
        "b_acc",
        "b_ci_low",
        "b_ci_high",
        "diff_a_minus_b",
        "diff_ci_low",
        "diff_ci_high",
        "a_wins",
        "b_wins",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})

    md_path = OUT / "bootstrap_ci_summary.md"
    lines = [
        "# Bootstrap CI Summary",
        "",
        "| Dataset | Slice | n | Method A | Acc A [95% CI] | Method B | Acc B [95% CI] | Diff A-B [95% CI] | A Wins | B Wins |",
        "| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    row["filter_group"],
                    row["n"],
                    row["a_name"],
                    f"{float(row['a_acc']):.4f} [{float(row['a_ci_low']):.4f}, {float(row['a_ci_high']):.4f}]",
                    row["b_name"],
                    f"{float(row['b_acc']):.4f} [{float(row['b_ci_low']):.4f}, {float(row['b_ci_high']):.4f}]",
                    f"{float(row['diff_a_minus_b']):+.4f} [{float(row['diff_ci_low']):+.4f}, {float(row['diff_ci_high']):+.4f}]",
                    row["a_wins"],
                    row["b_wins"],
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- LongMemEval-S500 and Mixed-Stress show positive paired bootstrap CIs for TCMC-v4 over routed_bec.",
            "- LoCoMo temporal has a positive point estimate but the paired CI crosses zero; use it as a generalization trend, not a main significance claim.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {csv_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    main()
