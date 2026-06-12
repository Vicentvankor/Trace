from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract case table for gated count-claim operator.")
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--gated", required=True, type=Path)
    parser.add_argument("--output_md", required=True, type=Path)
    parser.add_argument("--max_cases", type=int, default=20)
    return parser.parse_args()


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    return rows


def is_correct(row: dict[str, Any]) -> float:
    return 1.0 if float(row.get("judge_correct") or 0.0) >= 0.5 else 0.0


def item_names(row: dict[str, Any]) -> str:
    info = row.get("count_claim_operator_info") or {}
    items = info.get("items") if isinstance(info, dict) else []
    if not isinstance(items, list):
        return ""
    names = []
    for item in items:
        if isinstance(item, dict):
            name = str(item.get("canonical") or "").strip()
        else:
            name = str(item).strip()
        if name:
            names.append(name)
    return "; ".join(names[:8])


def truncate(text: Any, limit: int = 160) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def main() -> None:
    args = parse_args()
    base = load_jsonl_map(args.base)
    gated = load_jsonl_map(args.gated)

    wins: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    losses: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    used_same: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    abstained: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    for qid, row in gated.items():
        base_row = base.get(qid)
        if not base_row:
            continue
        used = bool(row.get("count_claim_policy_used"))
        bc = is_correct(base_row)
        gc = is_correct(row)
        if used and gc > bc:
            wins.append((qid, base_row, row))
        elif used and gc < bc:
            losses.append((qid, base_row, row))
        elif used:
            used_same.append((qid, base_row, row))
        elif (row.get("count_claim_operator_info") or {}).get("items"):
            abstained.append((qid, base_row, row))

    lines = [
        "# Count Claim Gated Cases",
        "",
        "Summary:",
        "",
        f"- wins: {len(wins)}",
        f"- losses: {len(losses)}",
        f"- used_same: {len(used_same)}",
        f"- abstained_with_extracted_items: {len(abstained)}",
        "",
        "## Wins",
        "",
        "| qid | Question | Gold | Base | Gated | Extracted Items |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for qid, base_row, row in wins[: args.max_cases]:
        lines.append(
            f"| {qid} | {truncate(row.get('question'))} | {truncate(row.get('gold'), 80)} | "
            f"{truncate(base_row.get('prediction'), 80)} | {truncate(row.get('prediction'), 80)} | "
            f"{truncate(item_names(row), 220)} |"
        )

    lines.extend(
        [
            "",
            "## Losses",
            "",
            "| qid | Question | Gold | Base | Gated | Extracted Items |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    if losses:
        for qid, base_row, row in losses[: args.max_cases]:
            lines.append(
                f"| {qid} | {truncate(row.get('question'))} | {truncate(row.get('gold'), 80)} | "
                f"{truncate(base_row.get('prediction'), 80)} | {truncate(row.get('prediction'), 80)} | "
                f"{truncate(item_names(row), 220)} |"
            )
    else:
        lines.append("| none |  |  |  |  |  |")

    lines.extend(
        [
            "",
            "## Abstained Examples",
            "",
            "These examples had extracted items but were not allowed to override the fallback by the conservative gate.",
            "",
            "| qid | Question | Gold | Base | Extracted Count | Extracted Items |",
            "| --- | --- | --- | --- | ---: | --- |",
        ]
    )
    for qid, base_row, row in abstained[: args.max_cases]:
        info = row.get("count_claim_operator_info") or {}
        items = info.get("items") if isinstance(info, dict) else []
        count = len(items) if isinstance(items, list) else 0
        lines.append(
            f"| {qid} | {truncate(row.get('question'))} | {truncate(row.get('gold'), 80)} | "
            f"{truncate(base_row.get('prediction'), 80)} | {count} | {truncate(item_names(row), 220)} |"
        )

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {args.output_md}")


if __name__ == "__main__":
    main()
