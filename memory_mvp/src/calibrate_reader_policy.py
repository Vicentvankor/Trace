from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate a reader-specific policy from judged variants on a small "
            "stratified calibration split, then evaluate the selected policy on "
            "held-out examples."
        )
    )
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--variant",
        action="append",
        required=True,
        help="Variant as name:path_to_judged_jsonl. May be repeated.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--calibration_size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--select_group",
        default="overall",
        help=(
            "Group used for selecting the best variant. Use overall or a "
            "question_type such as knowledge-update."
        ),
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help=(
            "If the best variant is within tolerance of the first variant, keep "
            "the first variant. This supports conservative operator enabling."
        ),
    )
    return parser.parse_args()


def load_data(path: Path) -> Dict[str, Dict]:
    rows: Dict[str, Dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[row["qid"]] = row
    return rows


def question_type(row: Dict) -> str:
    return row.get("question_type") or row.get("meta", {}).get("question_type") or "unknown"


def load_judged(path: Path) -> Dict[str, Dict]:
    rows: Dict[str, Dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[row["qid"]] = row
    return rows


def parse_variants(raw_variants: Iterable[str]) -> List[Tuple[str, Path]]:
    variants: List[Tuple[str, Path]] = []
    for raw in raw_variants:
        if ":" not in raw:
            raise ValueError(f"--variant must be name:path, got: {raw}")
        name, path = raw.split(":", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Empty variant name in: {raw}")
        variants.append((name, Path(path)))
    return variants


def stratified_split(data: Dict[str, Dict], calibration_size: int, seed: int) -> Tuple[List[str], List[str]]:
    by_type: Dict[str, List[str]] = defaultdict(list)
    for qid, row in data.items():
        by_type[question_type(row)].append(qid)

    rng = random.Random(seed)
    for qids in by_type.values():
        qids.sort()
        rng.shuffle(qids)

    total = len(data)
    raw_alloc = {
        qt: calibration_size * (len(qids) / total)
        for qt, qids in by_type.items()
    }
    alloc = {qt: int(v) for qt, v in raw_alloc.items()}
    remaining = calibration_size - sum(alloc.values())
    remainders = sorted(
        ((raw_alloc[qt] - alloc[qt], qt) for qt in by_type),
        reverse=True,
    )
    for _, qt in remainders[:remaining]:
        alloc[qt] += 1

    calibration: List[str] = []
    for qt, qids in by_type.items():
        take = min(alloc[qt], len(qids))
        calibration.extend(qids[:take])
    calibration_set = set(calibration)
    heldout = [qid for qid in sorted(data) if qid not in calibration_set]
    calibration.sort()
    return calibration, heldout


def accuracy(rows: Dict[str, Dict], qids: Iterable[str], data: Dict[str, Dict], group: str) -> Tuple[float, int, int]:
    selected = []
    missing = 0
    for qid in qids:
        if group != "overall" and question_type(data[qid]) != group:
            continue
        row = rows.get(qid)
        if row is None:
            missing += 1
            continue
        selected.append(float(row.get("judge_correct", 0.0)))
    if not selected:
        return 0.0, 0, missing
    return sum(selected) / len(selected), len(selected), missing


def group_rows(
    *,
    split_name: str,
    qids: List[str],
    data: Dict[str, Dict],
    judged_by_variant: Dict[str, Dict[str, Dict]],
    variant_names: List[str],
) -> List[Dict]:
    groups = ["overall"] + sorted({question_type(data[qid]) for qid in qids})
    out: List[Dict] = []
    for variant in variant_names:
        judged = judged_by_variant[variant]
        for group in groups:
            acc, n, missing = accuracy(judged, qids, data, group)
            out.append(
                {
                    "split": split_name,
                    "variant": variant,
                    "group": group,
                    "n": n,
                    "accuracy": round(acc, 4),
                    "missing": missing,
                }
            )
    return out


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    data = load_data(Path(args.data))
    variants = parse_variants(args.variant)
    judged_by_variant = {name: load_judged(path) for name, path in variants}
    variant_names = [name for name, _ in variants]

    calibration_qids, heldout_qids = stratified_split(data, args.calibration_size, args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_rows = []
    for split, qids in [("calibration", calibration_qids), ("heldout", heldout_qids)]:
        split_rows.extend(
            group_rows(
                split_name=split,
                qids=qids,
                data=data,
                judged_by_variant=judged_by_variant,
                variant_names=variant_names,
            )
        )
    write_csv(
        output_dir / "variant_split_metrics.csv",
        split_rows,
        ["split", "variant", "group", "n", "accuracy", "missing"],
    )

    calibration_scores = []
    for variant in variant_names:
        acc, n, missing = accuracy(judged_by_variant[variant], calibration_qids, data, args.select_group)
        calibration_scores.append((acc, variant, n, missing))
    calibration_scores.sort(reverse=True)
    best_acc, best_variant, best_n, best_missing = calibration_scores[0]

    first_variant = variant_names[0]
    first_acc, first_n, first_missing = accuracy(
        judged_by_variant[first_variant], calibration_qids, data, args.select_group
    )
    if best_variant != first_variant and best_acc <= first_acc + args.tolerance:
        selected_variant = first_variant
        selected_acc = first_acc
        selected_n = first_n
        selected_missing = first_missing
    else:
        selected_variant = best_variant
        selected_acc = best_acc
        selected_n = best_n
        selected_missing = best_missing

    selected_heldout_rows = []
    groups = ["overall"] + sorted({question_type(data[qid]) for qid in heldout_qids})
    for group in groups:
        acc, n, missing = accuracy(judged_by_variant[selected_variant], heldout_qids, data, group)
        selected_heldout_rows.append(
            {
                "selected_variant": selected_variant,
                "group": group,
                "n": n,
                "heldout_accuracy": round(acc, 4),
                "missing": missing,
            }
        )
    write_csv(
        output_dir / "selected_heldout_metrics.csv",
        selected_heldout_rows,
        ["selected_variant", "group", "n", "heldout_accuracy", "missing"],
    )

    split_meta_rows = []
    for split, qids in [("calibration", calibration_qids), ("heldout", heldout_qids)]:
        counts = Counter(question_type(data[qid]) for qid in qids)
        for group, n in sorted(counts.items()):
            split_meta_rows.append({"split": split, "group": group, "n": n})
    write_csv(output_dir / "split_qids_summary.csv", split_meta_rows, ["split", "group", "n"])
    (output_dir / "calibration_qids.txt").write_text("\n".join(calibration_qids) + "\n", encoding="utf-8")
    (output_dir / "heldout_qids.txt").write_text("\n".join(heldout_qids) + "\n", encoding="utf-8")

    md = output_dir / "calibration_report.md"
    with md.open("w", encoding="utf-8") as f:
        f.write("# Reader Policy Calibration Report\n\n")
        f.write(f"- data: `{args.data}`\n")
        f.write(f"- calibration_size: `{len(calibration_qids)}`\n")
        f.write(f"- heldout_size: `{len(heldout_qids)}`\n")
        f.write(f"- select_group: `{args.select_group}`\n")
        f.write(f"- tolerance: `{args.tolerance}`\n\n")
        f.write("## Calibration Decision\n\n")
        f.write(
            f"Selected variant: `{selected_variant}` "
            f"(calibration {args.select_group} accuracy = {selected_acc:.4f}, "
            f"n = {selected_n}, missing = {selected_missing}).\n\n"
        )
        f.write("## Calibration Scores\n\n")
        f.write("| Variant | Accuracy | n | missing |\n")
        f.write("| --- | ---: | ---: | ---: |\n")
        for acc, variant, n, missing in calibration_scores:
            f.write(f"| {variant} | {acc:.4f} | {n} | {missing} |\n")
        f.write("\n## Selected Heldout Metrics\n\n")
        f.write("| Group | n | Accuracy | missing |\n")
        f.write("| --- | ---: | ---: | ---: |\n")
        for row in selected_heldout_rows:
            f.write(
                f"| {row['group']} | {row['n']} | "
                f"{row['heldout_accuracy']:.4f} | {row['missing']} |\n"
            )

    print(f"[selected] {selected_variant} using group={args.select_group} acc={selected_acc:.4f} n={selected_n}")
    print(f"[saved] {md}")


if __name__ == "__main__":
    main()
