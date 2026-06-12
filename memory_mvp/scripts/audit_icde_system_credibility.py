#!/usr/bin/env python3
"""Audit TRACE ICDE system-credibility artifacts.

The goal is not to rerun expensive reader/judge experiments.  This script
checks that the current paper is backed by auditable artifacts for the four
ICDE credibility closures: deployed-method reproducibility, systems scaling,
evaluation reliability, and baseline fairness.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Check:
    area: str
    item: str
    status: str
    evidence: str
    detail: str = ""


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def pass_check(area: str, item: str, evidence: str, detail: str = "") -> Check:
    return Check(area, item, "PASS", evidence, detail)


def warn_check(area: str, item: str, evidence: str, detail: str = "") -> Check:
    return Check(area, item, "WARN", evidence, detail)


def fail_check(area: str, item: str, evidence: str, detail: str = "") -> Check:
    return Check(area, item, "FAIL", evidence, detail)


def check_method(root: Path) -> list[Check]:
    checks: list[Check] = []
    spec_md = root / "docs/trace_deployed_algorithm_spec_20260604.md"
    spec_json = root / "results/trace_rd_physical_clean_full500_20260603/trace_deployed_algorithm_spec_20260604.json"
    boundary_doc = root / "docs/trace_method_boundary_and_rd_closure_20260604.md"
    paper = root / "paper/main.tex"
    paper_text = read_text(paper)
    boundary_text = read_text(boundary_doc)
    if spec_md.exists() and spec_json.exists():
        checks.append(pass_check("method", "deployed algorithm spec exists", str(spec_json)))
    else:
        checks.append(fail_check("method", "deployed algorithm spec exists", f"{spec_md}, {spec_json}"))
        return checks

    try:
        obj = json.loads(spec_json.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - report path
        checks.append(fail_check("method", "spec JSON parses", str(spec_json), repr(exc)))
        return checks
    checks.append(pass_check("method", "spec JSON parses", str(spec_json)))

    required = {
        "no_label_inference",
        "code_entry_points",
        "contract_policy_guard_order",
        "candidate_access_path",
        "rd_score",
        "route_constants",
        "contract_facets",
        "typed_operator_flags",
        "view_policy",
    }
    missing = sorted(required - set(obj))
    if missing:
        checks.append(fail_check("method", "spec has required sections", str(spec_json), f"missing={missing}"))
    else:
        checks.append(pass_check("method", "spec has required sections", str(spec_json), f"sections={len(required)}"))

    no_label = obj.get("no_label_inference", {})
    if no_label and all(value is False for value in no_label.values()):
        checks.append(pass_check("method", "no-label inference flags are false", str(spec_json), json.dumps(no_label)))
    else:
        checks.append(fail_check("method", "no-label inference flags are false", str(spec_json), json.dumps(no_label)))

    rd_score = obj.get("rd_score", {})
    constants = [
        rd_score.get("rate_exponent"),
        rd_score.get("min_utility"),
        rd_score.get("expected_distortion_reduction"),
    ]
    if all(x is not None for x in constants):
        checks.append(pass_check("method", "RD scoring constants exposed", str(spec_json)))
    else:
        checks.append(fail_check("method", "RD scoring constants exposed", str(spec_json), f"rd_score={rd_score}"))

    sensitivity = root / "results/trace_rd_sensitivity_20260604/trace_rd_sensitivity_summary.csv"
    sensitivity_doc = root / "docs/trace_rd_optimizer_sensitivity_20260604.md"
    sensitivity_rows = read_csv(sensitivity)
    datasets = {row.get("dataset") for row in sensitivity_rows}
    variants = {row.get("variant") for row in sensitivity_rows}
    if (
        {"S500", "M500", "O500"}.issubset(datasets)
        and len(variants) >= 10
        and "RD optimizer sensitivity" in paper_text
        and sensitivity_doc.exists()
    ):
        checks.append(
            pass_check(
                "method",
                "RD optimizer sensitivity documented",
                f"{sensitivity}, {sensitivity_doc}, {paper}",
                f"datasets={sorted(datasets)}, variants={len(variants)}",
            )
        )
    else:
        checks.append(
            fail_check(
                "method",
                "RD optimizer sensitivity documented",
                f"{sensitivity}, {sensitivity_doc}, {paper}",
                f"datasets={sorted(datasets)}, variants={len(variants)}",
            )
        )

    boundary_phrases = [
        "method-level contribution",
        "audited instantiation",
        "physical evidence-view operators rather than a LongMemEval label classifier",
        "one audited physical plan",
        "Learned and LLM policies",
        "external-selector diagnostic",
        "typed-operator controls",
    ]
    boundary_missing = [
        phrase
        for phrase in boundary_phrases
        if phrase not in paper_text and phrase not in boundary_text
    ]
    if boundary_doc.exists() and not boundary_missing:
        checks.append(
            pass_check(
                "method",
                "method-vs-instantiation boundary documented",
                f"{boundary_doc}, {paper}",
            )
        )
    else:
        checks.append(
            fail_check(
                "method",
                "method-vs-instantiation boundary documented",
                f"{boundary_doc}, {paper}",
                f"missing={boundary_missing}",
            )
        )

    rd_calibration_phrases = [
        "unit-scale physical-cost priors",
        "normalizing each component to $[0,1]$",
        "support floor",
        "one optimizer constant at a time",
        "no reader or judge calls",
        "physical cost-model parameters",
    ]
    rd_missing = [
        phrase
        for phrase in rd_calibration_phrases
        if phrase not in paper_text and phrase not in boundary_text and phrase not in read_text(sensitivity_doc)
    ]
    if boundary_doc.exists() and sensitivity_doc.exists() and not rd_missing:
        checks.append(
            pass_check(
                "method",
                "RD cost-model calibration and sensitivity explained",
                f"{boundary_doc}, {sensitivity_doc}, {paper}",
            )
        )
    else:
        checks.append(
            fail_check(
                "method",
                "RD cost-model calibration and sensitivity explained",
                f"{boundary_doc}, {sensitivity_doc}, {paper}",
                f"missing={rd_missing}",
            )
        )

    return checks


def check_system(root: Path) -> list[Check]:
    checks: list[Check] = []
    scaling = root / "results/trace_rd_physical_clean_full500_20260603/icde_system_scaling/s500_repro30_trace_system_scaling_by_size.csv"
    stress = root / "results/trace_rd_physical_clean_full500_20260603/icde_system_scaling/s500_stress10_trace_system_scaling_by_size.csv"
    index_summary = root / "results/trace_rd_physical_clean_full500_20260603/icde_index_interaction/s500_index30_trace_index_interaction_summary.csv"
    scaling_doc = root / "docs/trace_icde_system_scaling_20260604.md"
    paper = root / "paper/main.tex"
    scaling_rows = read_csv(scaling)
    stress_rows = read_csv(stress)
    index_rows = read_csv(index_summary)

    if scaling_rows:
        sizes = {int(float(row["memory_size"])) for row in scaling_rows}
        if {50, 100, 250, 500, 1000, 2500}.issubset(sizes):
            checks.append(pass_check("system", "memory-size scaling to 2500 records", str(scaling), f"sizes={sorted(sizes)}"))
        else:
            checks.append(fail_check("system", "memory-size scaling to 2500 records", str(scaling), f"sizes={sorted(sizes)}"))
    else:
        checks.append(fail_check("system", "memory-size scaling to 2500 records", str(scaling)))

    if stress_rows and any(int(float(row["memory_size"])) >= 10000 for row in stress_rows):
        checks.append(pass_check("system", "10K no-index stress run exists", str(stress)))
    else:
        checks.append(fail_check("system", "10K no-index stress run exists", str(stress)))

    cap32 = [row for row in scaling_rows if int(float(row.get("candidate_cap", 0))) == 32]
    if cap32:
        max_render = max(float(row.get("avg_render_ms", 9999)) for row in cap32)
        max_update = max(float(row.get("avg_append_update_ms", 9999)) for row in cap32)
        if max_render < 50 and max_update < 0.01:
            checks.append(pass_check("system", "render/update costs bounded in scaling run", str(scaling), f"max_render_ms={max_render:.2f}, max_update_ms={max_update:.4f}"))
        else:
            checks.append(warn_check("system", "render/update costs bounded in scaling run", str(scaling), f"max_render_ms={max_render:.2f}, max_update_ms={max_update:.4f}"))

    if index_rows:
        by = {(int(float(r["memory_size"])), r["access_path"]): r for r in index_rows}
        noidx = by.get((10000, "no_index_scan"))
        inv = by.get((10000, "inverted_index"))
        if noidx and inv:
            noidx_total = float(noidx["avg_total_compile_ms_excluding_build"])
            inv_total = float(inv["avg_total_compile_ms_excluding_build"])
            inv_build = float(inv["avg_index_build_ms"])
            inv_update = float(inv["avg_append_update_ms"])
            if inv_total < noidx_total:
                checks.append(
                    pass_check(
                        "system",
                        "indexed access path lowers 10K query-time cost",
                        str(index_summary),
                        f"no_index={noidx_total:.2f}ms, inverted={inv_total:.2f}ms, build={inv_build:.2f}ms, update={inv_update:.4f}ms",
                    )
                )
            else:
                checks.append(warn_check("system", "indexed access path lowers 10K query-time cost", str(index_summary), f"no_index={noidx_total:.2f}, inverted={inv_total:.2f}"))
        else:
            checks.append(fail_check("system", "indexed access path has 10K rows", str(index_summary)))
    else:
        checks.append(fail_check("system", "index interaction run exists", str(index_summary)))

    storage_text = read_text(scaling_doc) + "\n" + read_text(paper)
    required_storage_phrases = [
        "no persistent per-record embedding",
        "vector index",
        "graph",
        "query-time",
    ]
    missing_storage = [phrase for phrase in required_storage_phrases if phrase not in storage_text]
    if missing_storage:
        checks.append(
            fail_check(
                "system",
                "persistent storage overhead boundary documented",
                f"{scaling_doc}, {paper}",
                f"missing={missing_storage}",
            )
        )
    else:
        checks.append(
            pass_check(
                "system",
                "persistent storage overhead boundary documented",
                f"{scaling_doc}, {paper}",
            )
        )

    throughput_text = read_text(scaling_doc) + "\n" + read_text(paper)
    if "throughput" in throughput_text and "queries/s" in throughput_text:
        checks.append(pass_check("system", "throughput accounting documented", f"{scaling_doc}, {paper}"))
    else:
        checks.append(fail_check("system", "throughput accounting documented", f"{scaling_doc}, {paper}"))

    contract_log = root / "results/trace_rd_physical_clean_full500_20260603/s500_full500_trace_rd_codebook/judged_trace_rd_codebook.jsonl"
    paper_text = read_text(paper)
    contract_rows = []
    if contract_log.exists():
        with contract_log.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    contract_rows.append(json.loads(line))
    routes = {row.get("trace_contract_route") for row in contract_rows if row.get("trace_contract_route")}
    typed_keys = [
        "multi_session_operator_policy_used",
        "duration_slot_policy_used",
        "count_slot_policy_used",
        "numeric_table_policy_used",
        "arithmetic_slot_policy_used",
        "abstention_slot_policy_used",
        "assistant_span_operator_used",
    ]
    typed_count = sum(1 for row in contract_rows if any(row.get(key) for key in typed_keys))
    if (
        len(contract_rows) >= 500
        and len(routes) >= 5
        and typed_count > 0
        and "Per-contract execution on full S500" in paper_text
        and "typed branches firing" in paper_text
    ):
        checks.append(
            pass_check(
                "system",
                "per-contract mechanism analysis backed by full-S500 logs",
                f"{contract_log}, {paper}",
                f"rows={len(contract_rows)}, contracts={len(routes)}, typed_examples={typed_count}",
            )
        )
    else:
        checks.append(
            fail_check(
                "system",
                "per-contract mechanism analysis backed by full-S500 logs",
                f"{contract_log}, {paper}",
                f"rows={len(contract_rows)}, contracts={len(routes)}, typed_examples={typed_count}",
            )
        )
    return checks


def check_evaluation(root: Path) -> list[Check]:
    checks: list[Check] = []
    audit_summary = root / "results/evaluation_trust_20260524/heldout450_routed_bec_vs_adaptive_stale8192_model_assisted_audit_250_summary.md"
    readiness = root / "results/evaluation_trust_20260526/double_blind/readiness_audit.md"
    aggregate_summary = root / "results/evaluation_trust_20260526/double_blind/all_double_blind_annotation_summary.csv"
    aggregate_script = root / "scripts/summarize_all_double_blind_annotations.py"
    text = read_text(audit_summary)
    if "n = 250" in text and "245/250" in text and "completed human-verified" in text.lower():
        checks.append(pass_check("evaluation", "completed 250 human-verified audit", str(audit_summary)))
    else:
        checks.append(fail_check("evaluation", "completed 250 human-verified audit", str(audit_summary)))

    readiness_text = read_text(readiness)
    if "Packet set ready for independent annotation: yes" in readiness_text and "Leak examples" in readiness_text:
        checks.append(pass_check("evaluation", "double-blind packet readiness", str(readiness)))
    else:
        checks.append(fail_check("evaluation", "double-blind packet readiness", str(readiness)))

    aggregate_rows = read_csv(aggregate_summary)
    if aggregate_script.exists() and aggregate_rows and len(aggregate_rows) == 3:
        checks.append(pass_check("evaluation", "double-blind aggregate summarizer ready", str(aggregate_summary), f"comparisons={len(aggregate_rows)}"))
    else:
        checks.append(fail_check("evaluation", "double-blind aggregate summarizer ready", f"{aggregate_script}, {aggregate_summary}"))

    completed = sum(int(float(row.get("paired_examples", 0) or 0)) for row in aggregate_rows)
    if completed > 0:
        checks.append(pass_check("evaluation", "completed double-blind paired annotations", str(aggregate_summary), f"completed={completed}"))
    else:
        checks.append(warn_check("evaluation", "completed double-blind paired annotations", str(aggregate_summary), "open requirement: independent labels still pending"))
    return checks


def check_baselines(root: Path) -> list[Check]:
    checks: list[Check] = []
    protocol = root / "docs/external_adapter_protocol_20260525.md"
    row_map = root / "docs/trace_s500_row_protocol_sources_20260604.md"
    paper = root / "paper/main.tex"
    protocol_text = read_text(protocol)
    row_map_text = read_text(row_map)
    paper_text = read_text(paper)
    if "not official" in protocol_text.lower() and "same-protocol" in protocol_text.lower():
        checks.append(pass_check("baseline", "adapter fairness boundary documented", str(protocol)))
    else:
        checks.append(fail_check("baseline", "adapter fairness boundary documented", str(protocol)))

    if "best-effort same-protocol reimplementations" in paper_text and "not official author-provided runs" in paper_text:
        checks.append(pass_check("baseline", "paper labels memory-system rows as reimplementations", str(paper)))
    else:
        checks.append(fail_check("baseline", "paper labels memory-system rows as reimplementations", str(paper)))

    controls = [
        "Separable operator controls",
        "Mem0 IDs + TRACE view",
        "MAGMA IDs + TRACE view",
        "temporal op.",
    ]
    missing = [phrase for phrase in controls if phrase not in paper_text]
    if missing:
        checks.append(fail_check("baseline", "external-selector and typed-operator controls in paper", str(paper), f"missing={missing}"))
    else:
        checks.append(pass_check("baseline", "external-selector and typed-operator controls in paper", str(paper)))

    expected_artifacts = [
        "S500-FULLCTX-450",
        "S500-RELEVANCE-450",
        "S500-STALE-RAW-450",
        "S500-RERANK-450",
        "S500-COMPACT-450",
        "S500-LLM-EVID-450",
        "S500-CONTRACT-LLM-450",
        "S500-MEM0-450",
        "S500-MEM0G-450",
        "S500-MAGMA-450",
        "S500-TRACE-READER-450",
        "S500-TRACE-SINGLE-450",
        "S500-TRACE-RD-500",
    ]
    missing_ids = [artifact for artifact in expected_artifacts if artifact not in row_map_text]
    if row_map.exists() and not missing_ids and "not official author-provided runs" in row_map_text:
        checks.append(pass_check("baseline", "Table II row-source map complete", str(row_map)))
    else:
        checks.append(fail_check("baseline", "Table II row-source map complete", str(row_map), f"missing={missing_ids}"))

    row_sources = {
        "full context": "results/full_context_s500_20260525/judge/judged_full_context_kall_summary.csv",
        "relevance top-k": "results/step1_non_oracle/relevance_topk/judged_relevance_topk_k4096_summary.csv",
        "adaptive stale raw": "results/reviewer_strong_baselines_20260524/judge/judged_adaptive_stale_filtered_relevance_k8192_summary.csv",
        "LLM reranker": "results/llm_reranker_baseline_20260525/judge/judged_llm_reranker_k8192_summary.csv",
        "query compaction": "results/compaction_baseline_20260524/query_compaction_judge/judged_query_compaction_k8192_summary.csv",
        "LLM evidence compiler": "results/structured_evidence_baseline_20260525/judge/judged_structured_evidence_compiler_k8192_summary.csv",
        "contract-aware LLM compiler": "results/operation_aware_llm_compiler_v2_20260525/judge/judged_operation_aware_llm_compiler_k8192_summary.csv",
        "Mem0": "results/external_memory_adapters_20260525/judge/judged_mem0_style_k8192_summary.csv",
        "Mem0g": "results/external_memory_adapters_20260525/judge/judged_mem0g_style_k8192_summary.csv",
        "MAGMA": "results/external_memory_adapters_20260525/judge/judged_magma_style_k8192_summary.csv",
        "TRACE reader-only": "results/trace_nonrule_20260525/compose_heuristic_v4/summary.csv",
        "TRACE single-view": "results/trace_v10_s500/summary.csv",
        "TRACE RD-codebook": "results/trace_rd_physical_clean_full500_20260603/s500_full500_trace_rd_codebook/judged_trace_rd_codebook_summary.csv",
    }
    def overall_accuracy(rows: list[dict[str, str]]) -> float | None:
        overall = next((row for row in rows if row.get("group") == "overall"), None)
        if overall and overall.get("judge_accuracy"):
            return float(overall["judge_accuracy"])
        all_row = next((row for row in rows if row.get("question_type") == "all"), None)
        if all_row and all_row.get("accuracy"):
            return float(all_row["accuracy"])
        return None

    mismatches: list[str] = []
    for row_name, rel_path in row_sources.items():
        rows = read_csv(root / rel_path)
        accuracy = overall_accuracy(rows)
        if accuracy is None:
            mismatches.append(f"{row_name}: missing overall/all accuracy in {rel_path}")
            continue
        expected = f"{accuracy:.4f}"
        candidate_lines = [line for line in paper_text.splitlines() if row_name in line and "&" in line]
        if not any(expected in line for line in candidate_lines):
            preview = " / ".join(line[:100] for line in candidate_lines[:3])
            mismatches.append(f"{row_name}: expected {expected}, lines={preview}")
    if mismatches:
        checks.append(
            fail_check(
                "baseline",
                "Table II overall numbers match source summaries",
                str(paper),
                "; ".join(mismatches),
            )
        )
    else:
        checks.append(
            pass_check(
                "baseline",
                "Table II overall numbers match source summaries",
                str(paper),
                f"rows={len(row_sources)}",
            )
        )
    return checks


def write_report(path: Path, checks: list[Check]) -> None:
    counts = {status: sum(1 for check in checks if check.status == status) for status in ("PASS", "WARN", "FAIL")}
    lines = [
        "# ICDE System-Credibility Artifact Audit",
        "",
        f"PASS: {counts['PASS']}  WARN: {counts['WARN']}  FAIL: {counts['FAIL']}",
        "",
        "| Area | Item | Status | Evidence | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for check in checks:
        detail = check.detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {check.area} | {check.item} | {check.status} | `{check.evidence}` | {detail} |")
    lines.extend(
        [
            "",
            "Interpretation:",
            "- PASS means the current artifact directly supports the ICDE credibility claim.",
            "- WARN means the artifact is useful but does not fully satisfy the stated goal.",
            "- FAIL means the artifact is missing or contradicts the claim and should be fixed before submission.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("memory_mvp"))
    parser.add_argument("--output_md", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    checks = []
    checks.extend(check_method(root))
    checks.extend(check_system(root))
    checks.extend(check_evaluation(root))
    checks.extend(check_baselines(root))
    write_report(args.output_md, checks)
    for check in checks:
        print(f"[{check.status}] {check.area}: {check.item}")
    if any(check.status == "FAIL" for check in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
