from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "overnight_20260522_reader_calibrated"
BUDGETS = ["1024", "2048", "4096", "8192"]
GROUPS = [
    "overall",
    "knowledge-update",
    "multi-session",
    "single-session-assistant",
    "single-session-preference",
    "single-session-user",
    "temporal-reasoning",
]


def read_summary(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as f:
        return {row["group"]: row for row in csv.DictReader(f)}


def summary_path(model: str, method: str, budget: str) -> Path:
    if budget == "4096":
        if model == "qwen3.5-flash":
            if method == "relevance_topk":
                return ROOT / "results/reader_calibration/s500_qwen35_flash_heldout450/judge/judged_relevance_topk_k4096_summary.csv"
            return ROOT / "results/reader_calibration/s500_qwen35_flash_heldout450/judge/judged_tcmc_model_aware_k4096_summary.csv"
        if model == "deepseek-chat":
            if method == "relevance_topk":
                return ROOT / "results/reader_calibration/s500_deepseek_chat_heldout450/judge/judged_relevance_topk_k4096_summary.csv"
            return ROOT / "results/reader_calibration/s500_deepseek_chat_heldout450/judge/judged_tcmc_no_versioned_k4096_summary.csv"

    model_dir = "qwen_heldout450" if model == "qwen3.5-flash" else "deepseek_heldout450"
    name = f"judged_{model_dir}_{method}_k{budget}_summary.csv"
    return OUT / model_dir / "judge" / name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for model in ["qwen3.5-flash", "deepseek-chat"]:
        for budget in BUDGETS:
            for method in ["relevance_topk", "tcmc"]:
                path = summary_path(model, method, budget)
                summary = read_summary(path)
                if not summary:
                    rows.append(
                        {
                            "model": model,
                            "budget": budget,
                            "method": method,
                            "status": "missing",
                            "summary_file": str(path.relative_to(ROOT)),
                        }
                    )
                    continue
                row = {
                    "model": model,
                    "budget": budget,
                    "method": method,
                    "status": "done",
                    "summary_file": str(path.relative_to(ROOT)),
                }
                for group in GROUPS:
                    row[group] = summary.get(group, {}).get("judge_accuracy", "")
                    row[f"{group}_n"] = summary.get(group, {}).get("n", "")
                rows.append(row)

    fields = [
        "model",
        "budget",
        "method",
        "status",
        "overall",
        "knowledge-update",
        "multi-session",
        "single-session-assistant",
        "single-session-preference",
        "single-session-user",
        "temporal-reasoning",
        "summary_file",
    ]
    csv_path = OUT / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})

    md_lines = [
        "# Overnight Reader-Calibrated Summary",
        "",
        "| Model | Budget | Method | Status | Overall | KU | MS | Assistant | Preference | User | Temporal |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        md_lines.append(
            "| "
            + " | ".join(
                [
                    row.get("model", ""),
                    row.get("budget", ""),
                    row.get("method", ""),
                    row.get("status", ""),
                    row.get("overall", ""),
                    row.get("knowledge-update", ""),
                    row.get("multi-session", ""),
                    row.get("single-session-assistant", ""),
                    row.get("single-session-preference", ""),
                    row.get("single-session-user", ""),
                    row.get("temporal-reasoning", ""),
                ]
            )
            + " |"
        )
    md_path = OUT / "summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[saved] {csv_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    main()
