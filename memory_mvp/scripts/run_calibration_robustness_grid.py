from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibrate_reader_policy import (
    accuracy,
    group_rows,
    load_data,
    load_judged,
    parse_variants,
    question_type,
    stratified_split,
    write_csv,
)


def parse_ints(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run repeated reader-policy calibration splits.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--variant", action="append", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seeds", default="13,21,42,87,101")
    parser.add_argument("--calibration_sizes", default="10,25,50,100")
    parser.add_argument("--select_group", default="overall")
    parser.add_argument("--tolerance", type=float, default=0.0)
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1))


def write_md(path: Path, rows: list[dict[str, Any]], variant_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_size[int(row["calibration_size"])].append(row)

    lines = ["# Calibration Robustness Grid", ""]
    lines.append(
        "Repeated stratified calibration splits select among fixed judged variants and report "
        "held-out accuracy of the selected policy."
    )
    lines.append("")
    lines.append("| Calibration size | Runs | Selected variants | Heldout mean | Heldout std |")
    lines.append("| ---: | ---: | --- | ---: | ---: |")
    for size in sorted(by_size):
        size_rows = by_size[size]
        counts = Counter(str(row["selected_variant"]) for row in size_rows)
        selected = ", ".join(f"{name}:{count}" for name, count in sorted(counts.items()))
        heldout = [float(row["selected_heldout_overall"]) for row in size_rows]
        lines.append(f"| {size} | {len(size_rows)} | {selected} | {mean(heldout):.4f} | {stdev(heldout):.4f} |")

    lines.extend(["", "## Per-Run Decisions", ""])
    fields = ["seed", "calibration_size", "selected_variant", "selected_calibration_accuracy", "selected_heldout_overall"]
    lines.append("| " + " | ".join(fields) + " |")
    lines.append("| " + " | ".join(["---:"] * 2 + ["---", "---:", "---:"]) + " |")
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["seed"]),
                    str(row["calibration_size"]),
                    str(row["selected_variant"]),
                    f"{float(row['selected_calibration_accuracy']):.4f}",
                    f"{float(row['selected_heldout_overall']):.4f}",
                ]
            )
            + " |"
        )

    lines.extend(["", "## Variants", ""])
    for name in variant_names:
        lines.append(f"- `{name}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    data = load_data(Path(args.data))
    variants = parse_variants(args.variant)
    judged_by_variant = {name: load_judged(path) for name, path in variants}
    variant_names = [name for name, _ in variants]
    seeds = parse_ints(args.seeds)
    sizes = parse_ints(args.calibration_sizes)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    grid_rows: list[dict[str, Any]] = []
    for seed in seeds:
        for size in sizes:
            calibration_qids, heldout_qids = stratified_split(data, size, seed)
            run_dir = output_dir / f"seed{seed}_size{size}"
            run_dir.mkdir(parents=True, exist_ok=True)

            split_rows = []
            for split_name, qids in [("calibration", calibration_qids), ("heldout", heldout_qids)]:
                split_rows.extend(
                    group_rows(
                        split_name=split_name,
                        qids=qids,
                        data=data,
                        judged_by_variant=judged_by_variant,
                        variant_names=variant_names,
                    )
                )
            write_csv(
                run_dir / "variant_split_metrics.csv",
                split_rows,
                ["split", "variant", "group", "n", "accuracy", "missing"],
            )

            calibration_scores = []
            for variant in variant_names:
                acc, n, missing = accuracy(judged_by_variant[variant], calibration_qids, data, args.select_group)
                calibration_scores.append((acc, variant, n, missing))
            calibration_scores.sort(reverse=True)
            best_acc, best_variant, _, _ = calibration_scores[0]

            first_variant = variant_names[0]
            first_acc, _, _ = accuracy(judged_by_variant[first_variant], calibration_qids, data, args.select_group)
            if best_variant != first_variant and best_acc <= first_acc + args.tolerance:
                selected_variant = first_variant
                selected_acc = first_acc
            else:
                selected_variant = best_variant
                selected_acc = best_acc

            selected_rows = []
            groups = ["overall"] + sorted({question_type(data[qid]) for qid in heldout_qids})
            selected_heldout_overall = 0.0
            group_acc: dict[str, float] = {}
            for group in groups:
                acc, n, missing = accuracy(judged_by_variant[selected_variant], heldout_qids, data, group)
                group_acc[group] = acc
                if group == "overall":
                    selected_heldout_overall = acc
                selected_rows.append(
                    {
                        "selected_variant": selected_variant,
                        "group": group,
                        "n": n,
                        "heldout_accuracy": round(acc, 4),
                        "missing": missing,
                    }
                )
            write_csv(
                run_dir / "selected_heldout_metrics.csv",
                selected_rows,
                ["selected_variant", "group", "n", "heldout_accuracy", "missing"],
            )

            split_meta_rows = []
            for split_name, qids in [("calibration", calibration_qids), ("heldout", heldout_qids)]:
                counts = Counter(question_type(data[qid]) for qid in qids)
                for group, n in sorted(counts.items()):
                    split_meta_rows.append({"split": split_name, "group": group, "n": n})
            write_csv(run_dir / "split_qids_summary.csv", split_meta_rows, ["split", "group", "n"])
            (run_dir / "calibration_qids.txt").write_text("\n".join(calibration_qids) + "\n", encoding="utf-8")
            (run_dir / "heldout_qids.txt").write_text("\n".join(heldout_qids) + "\n", encoding="utf-8")

            row: dict[str, Any] = {
                "seed": seed,
                "calibration_size": size,
                "selected_variant": selected_variant,
                "selected_calibration_accuracy": round(selected_acc, 4),
                "selected_heldout_overall": round(selected_heldout_overall, 4),
            }
            for variant in variant_names:
                cal_acc, _, _ = accuracy(judged_by_variant[variant], calibration_qids, data, args.select_group)
                held_acc, _, _ = accuracy(judged_by_variant[variant], heldout_qids, data, "overall")
                row[f"{variant}_calibration_{args.select_group}"] = round(cal_acc, 4)
                row[f"{variant}_heldout_overall"] = round(held_acc, 4)
            for group, acc in sorted(group_acc.items()):
                row[f"selected_heldout_{group}"] = round(acc, 4)
            grid_rows.append(row)

    fieldnames = list(grid_rows[0].keys()) if grid_rows else []
    summary_csv = output_dir / "grid_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(grid_rows)
    summary_md = output_dir / "grid_summary.md"
    write_md(summary_md, grid_rows, variant_names)
    print(f"[saved] {summary_csv}")
    print(f"[saved] {summary_md}")


if __name__ == "__main__":
    main()
