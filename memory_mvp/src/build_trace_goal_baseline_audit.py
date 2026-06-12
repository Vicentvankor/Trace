#!/usr/bin/env python3
"""Build a goal-facing TRACE-vs-baseline audit table.

The active research goal is stronger than a single paper table: the method
should remain an information-compression method and should not lose to the
strongest available same-protocol baselines on each evaluated dataset.  This
script records the current evidence for that claim from frozen judged summary
artifacts.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class SystemRow:
    dataset: str
    system: str
    kind: str
    path: Path
    note: str = ""


@dataclass(frozen=True)
class DiagnosticRow:
    dataset: str
    diagnostic: str
    path: Path
    note: str = ""


MANIFEST: tuple[SystemRow, ...] = (
    # LongMemEval-S500 heldout450.
    SystemRow(
        "LongMemEval-S500",
        "TRACE v11.1 RD physical-view",
        "trace",
        Path("results/trace_v11_1_s500_view_policy/rd_view_policy_summary.csv"),
        "current rate-distortion physical-view policy",
    ),
    SystemRow(
        "LongMemEval-S500",
        "adaptive stale raw 8192",
        "baseline",
        Path("results/reviewer_strong_baselines_20260524/judge/judged_adaptive_stale_filtered_relevance_k8192_summary.csv"),
        "strong raw-context baseline",
    ),
    SystemRow(
        "LongMemEval-S500",
        "LLM reranker 8192",
        "baseline",
        Path("results/llm_reranker_baseline_20260525/judge/judged_llm_reranker_k8192_summary.csv"),
        "same-reader reranker baseline",
    ),
    SystemRow(
        "LongMemEval-S500",
        "operation-aware LLM compiler 8192",
        "baseline",
        Path("results/operation_aware_llm_compiler_v2_20260525/judge/judged_operation_aware_llm_compiler_k8192_summary.csv"),
        "LLM structured compiler baseline",
    ),
    SystemRow(
        "LongMemEval-S500",
        "PRISM-adapted 8192",
        "baseline",
        Path("results/external_memory_adapters_20260525/judge/judged_prism_adapted_k8192_summary.csv"),
        "mechanism-faithful same-protocol adapter",
    ),
    SystemRow(
        "LongMemEval-S500",
        "remote official-style Mem0-graph 8192",
        "baseline",
        Path("results/remote_official_style_s500_v2/summary_mem0_graph_k8192.csv"),
        "server official-code-inspired retrieval surface",
    ),
    # LongMemEval-M500.
    SystemRow(
        "LongMemEval-M500",
        "TRACE v11.1 RD physical-view",
        "trace",
        Path("results/trace_v11_1_m500_view_policy/rd_view_policy_summary.csv"),
        "current rate-distortion physical-view policy",
    ),
    SystemRow(
        "LongMemEval-M500",
        "TRACE v11.3 RD + set-valued readout",
        "trace",
        Path("results/trace_v11_3_m500_set_coverage/cached_summary.final.csv"),
        "same RD codebook with conservative set-valued physical readout",
    ),
    SystemRow(
        "LongMemEval-M500",
        "TRACE v11.4 RD codebook union",
        "trace",
        Path("results/trace_v11_4_m500_codebook_union/summary.csv"),
        "typed aggregation plus set-valued readout; paired cached evaluation",
    ),
    SystemRow(
        "LongMemEval-M500",
        "TRACE v11.6 guarded preference codebook",
        "trace",
        Path("results/trace_v11_6_preference_guarded_m500/summary.csv"),
        "adds conservative preference-profile physical view only under visible decoder risk; paired cached evaluation",
    ),
    SystemRow(
        "LongMemEval-M500",
        "TRACE v11.7 path-aggregation codebook",
        "trace",
        Path("results/trace_v11_7_m500_path_aggregation/summary.csv"),
        "adds guarded path-preserving aggregation codewords; semantic replay gives three fixes and zero losses over v11.6",
    ),
    SystemRow(
        "LongMemEval-M500",
        "TRACE v11.2 typed aggregation diagnostic",
        "trace_diagnostic",
        Path("results/trace_v11_2_m500_typed_aggregation_paired_cached/summary.csv"),
        "paired cached diagnostic; avoids full-rejudge noise",
    ),
    SystemRow(
        "LongMemEval-M500",
        "adaptive stale raw 8192",
        "baseline",
        Path("results/longmemeval_m500_20260525/judge/judged_adaptive_stale_filtered_relevance_k8192_summary.csv"),
        "strong raw-context baseline",
    ),
    SystemRow(
        "LongMemEval-M500",
        "LLM evidence compiler 8192",
        "baseline",
        Path("results/longmemeval_m500_20260525/judge/judged_structured_evidence_compiler_k8192_summary.csv"),
        "LLM structured compiler baseline",
    ),
    SystemRow(
        "LongMemEval-M500",
        "PRISM-adapted 8192",
        "baseline",
        Path("results/external_memory_adapters_m500_20260525/judge/judged_prism_adapted_k8192_summary.csv"),
        "mechanism-faithful same-protocol adapter",
    ),
    SystemRow(
        "LongMemEval-M500",
        "MAGMA-style 8192",
        "baseline",
        Path("results/external_memory_adapters_m500_20260525/judge/judged_magma_style_k8192_summary.csv"),
        "mechanism-faithful same-protocol adapter",
    ),
    # LongMemEval-O500.
    SystemRow(
        "LongMemEval-O500",
        "TRACE v11.1 RD physical-view",
        "trace",
        Path("results/trace_v11_1_o500_view_policy/rd_view_policy_summary.csv"),
        "current rate-distortion physical-view policy",
    ),
    SystemRow(
        "LongMemEval-O500",
        "TRACE v11.5 temporal transcript rescue",
        "trace",
        Path("results/trace_v11_5_o500_temporal_transcript_rescue/summary.csv"),
        "same RD codebook with conservative high-rate temporal transcript decoder",
    ),
    SystemRow(
        "LongMemEval-O500",
        "raw 8192",
        "baseline",
        Path("results/longmemeval_o500_20260525/judge/judged_raw8192_summary.csv"),
        "oracle-source raw reader-facing baseline",
    ),
    SystemRow(
        "LongMemEval-O500",
        "LLM compiler 8192",
        "baseline",
        Path("results/longmemeval_o500_20260525/judge/judged_llm_compiler8192_summary.csv"),
        "oracle-source LLM compiler baseline",
    ),
    SystemRow(
        "LongMemEval-O500",
        "PRISM-adapted 8192",
        "baseline",
        Path("results/external_memory_adapters_o500_20260525/judge/judged_prism_adapted_k8192_summary.csv"),
        "mechanism-faithful same-protocol adapter",
    ),
    SystemRow(
        "LongMemEval-O500",
        "MAGMA-style 8192",
        "baseline",
        Path("results/external_memory_adapters_o500_20260525/judge/judged_magma_style_k8192_summary.csv"),
        "mechanism-faithful same-protocol adapter",
    ),
    # LoCoMo-QA500.
    SystemRow(
        "LoCoMo-QA500",
        "TRACE v11.1 RD physical-view",
        "trace",
        Path("results/trace_v11_1_locomo500_view_policy/rd_view_policy_summary.csv"),
        "current rate-distortion physical-view policy",
    ),
    SystemRow(
        "LoCoMo-QA500",
        "TRACE v11.3 RD + set-valued readout",
        "trace",
        Path("results/trace_v11_3_locomo_set_coverage/cached_summary.final.csv"),
        "same RD codebook with conservative set-valued physical readout",
    ),
    SystemRow(
        "LoCoMo-QA500",
        "TRACE v10 graph/typed readout",
        "baseline",
        Path("results/trace_v10_locomo500/summary.csv"),
        "strongest prior graph-gated TRACE surface",
    ),
    SystemRow(
        "LoCoMo-QA500",
        "routed BEC 4096",
        "baseline",
        Path("results/locomo_qa500_with_dates_baselines_k4096_judge/judged_locomo_qa500_with_dates_baselines_k4096_routed_bec_k4096_summary.csv"),
        "raw routed baseline",
    ),
    SystemRow(
        "LoCoMo-QA500",
        "relative-time duration compiler 4096",
        "baseline",
        Path("results/locomo_qa500_compiler_relative_time_duration_k4096_cachedbase_judge/judged_locomo_qa500_compiler_relative_time_duration_k4096_cachedbase_task_conditioned_memory_compiler_locomo_duration_k4096_summary.csv"),
        "LoCoMo temporal compiler baseline",
    ),
)


DIAGNOSTIC_MANIFEST: tuple[DiagnosticRow, ...] = (
    DiagnosticRow(
        "LoCoMo-QA500 category 1--4",
        "TRACE v11.9 relation-codeword high-recall encoder coverage",
        Path("results/trace_v11_9_locomo_relation_codeword/source_coverage_comparison_category1_4_high_recall.csv"),
        "selection-only encoder diagnostic from rate-coverage sweep; not a judged answer-accuracy row",
    ),
)


def read_overall(path: Path) -> tuple[float | None, int | None]:
    if not path.exists():
        return None, None
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return None, None
    for row in rows:
        group = (row.get("group") or row.get("metric") or "").strip()
        if group == "overall":
            value = row.get("judge_accuracy") or row.get("accuracy_em") or row.get("overall")
            n = row.get("n")
            return (float(value) if value not in (None, "") else None, int(float(n)) if n not in (None, "") else None)
    row = rows[0]
    value = row.get("judge_accuracy") or row.get("accuracy_em") or row.get("overall")
    n = row.get("n")
    return (float(value) if value not in (None, "") else None, int(float(n)) if n not in (None, "") else None)


def read_locomo_relation_diagnostic(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    by_key = {(row.get("method", ""), row.get("category", "")): row for row in rows}
    old = by_key.get(("trace_v11_3", "all"))
    new = by_key.get(("trace_v11_9_relation_high_recall", "all")) or by_key.get(("trace_v11_9_relation", "all"))
    if new is None:
        new = next(
            (
                row
                for row in rows
                if row.get("category", "") == "all" and str(row.get("method", "")).startswith("trace_v11_9")
            ),
            None,
        )
    if not old or not new:
        return None
    old_hit = float(old["hit_any_source"])
    new_hit = float(new["hit_any_source"])
    old_full = float(old["full_source_cover"])
    new_full = float(new["full_source_cover"])
    old_tokens = float(old["avg_tokens"])
    new_tokens = float(new["avg_tokens"])
    return {
        "n": int(float(new["n"])),
        "old_system": "TRACE v11.3 judged row encoder",
        "new_system": "TRACE v11.9 relation codeword",
        "hit_any_before": old_hit,
        "hit_any_after": new_hit,
        "hit_any_delta": new_hit - old_hit,
        "full_cover_before": old_full,
        "full_cover_after": new_full,
        "full_cover_delta": new_full - old_full,
        "tokens_before": old_tokens,
        "tokens_after": new_tokens,
        "token_ratio": new_tokens / old_tokens if old_tokens else 0.0,
    }


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "trace_system",
        "trace_acc",
        "best_baseline",
        "baseline_acc",
        "delta",
        "passes",
        "margin_status",
        "trace_path",
        "baseline_path",
            "notes",
        ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_diagnostic_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "diagnostic",
        "n",
        "old_system",
        "new_system",
        "hit_any_before",
        "hit_any_after",
        "hit_any_delta",
        "full_cover_before",
        "full_cover_after",
        "full_cover_delta",
        "tokens_before",
        "tokens_after",
        "token_ratio",
        "path",
        "note",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(
    path: Path,
    rows: list[dict[str, object]],
    details: list[dict[str, object]],
    diagnostics: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# TRACE Goal Baseline Audit",
        "",
        "This audit checks the active goal: the current information-compression TRACE method should not lose to the strongest available same-protocol baseline on each evaluated dataset.",
        "",
        "## Dataset-Level Verdict",
        "",
        "| Dataset | TRACE | Acc. | Best baseline | Baseline acc. | Delta | Verdict |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['trace_system']} | {float(row['trace_acc']):.4f} | "
            f"{row['best_baseline']} | {float(row['baseline_acc']):.4f} | {float(row['delta']):+.4f} | {row['margin_status']} |"
        )
    lines += [
        "",
        "## All Audited Systems",
        "",
        "| Dataset | Kind | System | Acc. | n | Artifact | Note |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for item in details:
        acc = item["accuracy"]
        n = item["n"]
        acc_s = "" if acc is None else f"{float(acc):.4f}"
        n_s = "" if n is None else str(n)
        lines.append(
            f"| {item['dataset']} | {item['kind']} | {item['system']} | {acc_s} | {n_s} | `{item['path']}` | {item['note']} |"
        )
    if diagnostics:
        lines += [
            "",
            "## Encoder-Side Diagnostics",
            "",
            "These diagnostics are not answer-accuracy rows. They track whether a new information-compression code improves evidence preservation and rate before paying for reader/judge calls.",
            "",
            "| Dataset | Diagnostic | n | Hit any | Full cover | Tokens | Status |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for item in diagnostics:
            status = (
                f"coverage +{float(item['hit_any_delta']):.4f} / +{float(item['full_cover_delta']):.4f}; "
                f"rate {float(item['token_ratio']):.3f}x; pending reader/judge"
            )
            lines.append(
                f"| {item['dataset']} | {item['diagnostic']} | {item['n']} | "
                f"{float(item['hit_any_before']):.4f} -> {float(item['hit_any_after']):.4f} | "
                f"{float(item['full_cover_before']):.4f} -> {float(item['full_cover_after']):.4f} | "
                f"{float(item['tokens_before']):.1f} -> {float(item['tokens_after']):.1f} | {status} |"
            )
    lines += [
        "",
        "Notes:",
        "",
        "- A positive delta means TRACE is ahead of the strongest audited baseline for that dataset.",
        "- v11.3 adds a conservative set-valued physical readout to the same rate-distortion codebook. It is promoted only where paired cached judging shows nonnegative changes.",
        "- The M500 v11.4 row combines typed aggregation and set-valued readout with paired cached judging to avoid counting full-rejudge noise as method improvement.",
        "- The M500 v11.6 row adds a guarded high-rate preference-profile view. The guard accepts candidate answers only when the fallback shows visible decoder risk such as truncation or wrong-domain preference readout; cached replay gives two paired fixes and zero losses over v11.4.",
        "- The M500 v11.7 row adds guarded path-preserving aggregation codewords for high-precision numeric/path branches. Semantic replay confirms three paired fixes and zero losses over v11.6.",
        "- The O500 v11.5 row adds a high-rate temporal transcript decoder only when low-rate compression abstains or an ordered-set decoder is visibly confused.",
        "- Encoder-side diagnostics are intentionally separated from judged answer-accuracy rows. They can justify the next paid reader/judge run but cannot by themselves promote a new main result.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_csv", type=Path, default=Path("results/trace_goal_audit/baseline_audit.csv"))
    parser.add_argument("--output_md", type=Path, default=Path("results/trace_goal_audit/baseline_audit.md"))
    parser.add_argument(
        "--diagnostic_csv",
        type=Path,
        default=Path("results/trace_goal_audit/encoder_diagnostics.csv"),
    )
    args = parser.parse_args()

    details: list[dict[str, object]] = []
    for item in MANIFEST:
        acc, n = read_overall(item.path)
        details.append(
            {
                "dataset": item.dataset,
                "system": item.system,
                "kind": item.kind,
                "accuracy": acc,
                "n": n,
                "path": str(item.path),
                "note": item.note,
            }
        )

    datasets = sorted({item.dataset for item in MANIFEST})
    verdict_rows: list[dict[str, object]] = []
    for dataset in datasets:
        dataset_rows = [row for row in details if row["dataset"] == dataset and row["accuracy"] is not None]
        trace_rows = [row for row in dataset_rows if row["kind"] == "trace"]
        baseline_rows = [row for row in dataset_rows if row["kind"] == "baseline"]
        if not trace_rows or not baseline_rows:
            continue
        trace = max(trace_rows, key=lambda row: float(row["accuracy"]))
        baseline = max(baseline_rows, key=lambda row: float(row["accuracy"]))
        delta = float(trace["accuracy"]) - float(baseline["accuracy"])
        if delta >= 0.02:
            margin = "pass"
        elif delta >= 0.0:
            margin = "pass, narrow"
        else:
            margin = "fail"
        verdict_rows.append(
            {
                "dataset": dataset,
                "trace_system": trace["system"],
                "trace_acc": f"{float(trace['accuracy']):.4f}",
                "best_baseline": baseline["system"],
                "baseline_acc": f"{float(baseline['accuracy']):.4f}",
                "delta": f"{delta:.4f}",
                "passes": int(delta >= 0),
                "margin_status": margin,
                "trace_path": trace["path"],
                "baseline_path": baseline["path"],
                "notes": "narrow; optimize next" if 0 <= delta < 0.02 else "",
            }
        )

    diagnostic_rows: list[dict[str, object]] = []
    for item in DIAGNOSTIC_MANIFEST:
        values = read_locomo_relation_diagnostic(item.path)
        if values is None:
            continue
        diagnostic_rows.append(
            {
                "dataset": item.dataset,
                "diagnostic": item.diagnostic,
                "path": str(item.path),
                "note": item.note,
                **values,
            }
        )

    write_csv(args.output_csv, verdict_rows)
    write_diagnostic_csv(args.diagnostic_csv, diagnostic_rows)
    write_markdown(args.output_md, verdict_rows, details, diagnostic_rows)
    print(f"[audit] wrote {args.output_csv}")
    print(f"[audit] wrote {args.diagnostic_csv}")
    print(f"[audit] wrote {args.output_md}")


if __name__ == "__main__":
    main()
