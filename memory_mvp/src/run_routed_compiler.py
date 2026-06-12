from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the task-conditioned routed compiler pipeline.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--budget", default="4096")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--base_predictions", default="")
    parser.add_argument("--skip_base", action="store_true")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--judge_output_dir", default="")
    parser.add_argument("--max_workers", type=int, default=32)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument(
        "--temporal_facts_jsonl",
        default="",
        help="Optional precomputed temporal facts JSONL for the temporal event operator.",
    )
    parser.add_argument(
        "--temporal_fact_summary_csv",
        default="",
        help="Optional summary CSV path paired with --temporal_facts_jsonl.",
    )
    parser.add_argument(
        "--temporal_fact_cases_md",
        default="",
        help="Optional case report path paired with --temporal_facts_jsonl.",
    )
    parser.add_argument(
        "--temporal_fact_scope",
        default="all_memory",
        choices=["all_memory", "selected", "gold_sources"],
        help="Memory scope used when temporal facts are not precomputed.",
    )
    parser.add_argument(
        "--disable_preference_compiler",
        action="store_true",
        help="Disable the preference compiler v2 override.",
    )
    parser.add_argument(
        "--preference_predictions",
        default="",
        help="Optional precomputed preference compiler prediction jsonl.",
    )
    parser.add_argument("--preference_max_output_tokens", type=int, default=96)
    parser.add_argument(
        "--preference_prompt_mode",
        default="preference_answer",
        choices=["preference_answer", "preference_recommendation_answer"],
        help=(
            "Readout prompt for single-session preference questions. "
            "preference_answer produces compact preference points; "
            "preference_recommendation_answer answers recommendation-style questions directly."
        ),
    )
    parser.add_argument(
        "--disable_count_claim_operator",
        action="store_true",
        help="Disable the gated count-claim override for multi-session count questions.",
    )
    parser.add_argument(
        "--count_claim_predictions",
        default="",
        help="Optional precomputed gated count-claim prediction jsonl.",
    )
    parser.add_argument("--count_claim_max_output_tokens", type=int, default=384)
    parser.add_argument(
        "--disable_multi_session_operator",
        action="store_true",
        help="Disable the gated deterministic multi-session aggregation operator.",
    )
    parser.add_argument(
        "--multi_session_predictions",
        default="",
        help="Optional precomputed gated multi-session aggregation prediction jsonl.",
    )
    parser.add_argument(
        "--disable_duration_operator",
        action="store_true",
        help="Disable the gated multi-session duration arithmetic operator.",
    )
    parser.add_argument(
        "--duration_predictions",
        default="",
        help="Optional precomputed duration policy override jsonl. It should contain only used override rows.",
    )
    parser.add_argument("--duration_max_output_tokens", type=int, default=256)
    parser.add_argument(
        "--enable_slot_operators",
        action="store_true",
        help=(
            "Apply the frozen deterministic slot/table readout layer after the routed "
            "compiler. This is the current task-conditioned memory compiler layer."
        ),
    )
    parser.add_argument(
        "--enable_versioned_update_route",
        action="store_true",
        help=(
            "Route knowledge-update questions with explicit old-version records "
            "through compact versioned evidence selection/composition."
        ),
    )
    parser.add_argument(
        "--versioned_update_policy",
        default="auto",
        choices=["auto", "enabled", "disabled"],
        help=(
            "Policy for --enable_versioned_update_route. auto uses the conservative "
            "calibration-backed default and skips the current versioned evidence route; "
            "use enabled only after validating it on a reader-specific calibration split."
        ),
    )
    parser.add_argument(
        "--versioned_update_predictions",
        default="",
        help="Optional precomputed knowledge-update versioned-route prediction jsonl.",
    )
    parser.add_argument(
        "--enable_relative_time_normalization",
        action="store_true",
        help=(
            "Apply a deterministic temporal readout stage that anchors relative "
            "time expressions to session dates."
        ),
    )
    parser.add_argument(
        "--relative_time_predictions",
        default="",
        help="Optional precomputed relative-time normalization prediction jsonl.",
    )
    parser.add_argument("--relative_time_min_score", type=float, default=5.0)
    parser.add_argument(
        "--enable_locomo_temporal_duration",
        action="store_true",
        help="Apply deterministic LoCoMo temporal duration readout after relative-time normalization.",
    )
    parser.add_argument(
        "--locomo_duration_predictions",
        default="",
        help="Optional precomputed LoCoMo temporal duration prediction jsonl.",
    )
    parser.add_argument("--locomo_duration_scope", default="all_memory", choices=["selected", "all_memory"])
    parser.add_argument("--locomo_duration_min_score", type=float, default=4.0)
    return parser.parse_args()


def should_run_versioned_update_route(args: argparse.Namespace) -> bool:
    if not args.enable_versioned_update_route:
        return False
    if args.versioned_update_policy == "enabled":
        return True
    if args.versioned_update_policy == "disabled":
        return False

    print(
        "[route-policy] skipping versioned_update_route under conservative auto policy "
        f"for model {args.model}; use --versioned_update_policy enabled only after "
        "reader-specific calibration.",
        flush=True,
    )
    return False


def run(cmd: list[str]) -> None:
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def apply_fallback_operator(
    *,
    script: str,
    data: str,
    fallback_predictions: Path,
    output_jsonl: Path,
    extra_args: list[str] | None = None,
) -> Path:
    cmd = [
        sys.executable,
        script,
        "--data",
        data,
        "--fallback_predictions",
        str(fallback_predictions),
        "--output_jsonl",
        str(output_jsonl),
    ]
    if extra_args:
        cmd.extend(extra_args)
    run(cmd)
    return output_jsonl


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_predictions = Path(args.base_predictions) if args.base_predictions else out_dir / f"base_routed_bec/predictions_routed_bec_k{args.budget}.jsonl"
    if not args.skip_base and not args.base_predictions:
        run(
            [
                sys.executable,
                "src/run_baselines.py",
                "--data",
                args.data,
                "--methods",
                "routed_bec",
                "--budgets",
                args.budget,
                "--budget_mode",
                "token",
                "--composition_mode",
                "routed_bec",
                "--prompt_mode",
                "strict_answer",
                "--output_dir",
                str(base_predictions.parent),
                "--max_workers",
                str(args.max_workers),
                "--request_retries",
                str(args.request_retries),
                "--request_retry_base",
                str(args.request_retry_base),
                "--model",
                args.model,
            ]
        )

    temporal_dir = out_dir / "temporal_event_operator"
    run(
        [
            sys.executable,
            "src/run_temporal_event_operator.py",
            "--data",
            args.data,
            "--fallback_predictions",
            str(base_predictions),
            "--output_dir",
            str(temporal_dir),
            "--topk",
            str(args.topk),
        ]
        + (["--facts_jsonl", args.temporal_facts_jsonl] if args.temporal_facts_jsonl else [])
        + (["--summary_csv", args.temporal_fact_summary_csv] if args.temporal_fact_summary_csv else [])
        + (["--cases_md", args.temporal_fact_cases_md] if args.temporal_fact_cases_md else [])
        + (["--fact_scope", args.temporal_fact_scope] if not args.temporal_facts_jsonl else [])
    )

    temporal_merged_predictions = out_dir / f"predictions_routed_compiler_temporal_k{args.budget}.jsonl"
    run(
        [
            sys.executable,
            "src/merge_predictions_by_qid.py",
            "--base",
            str(base_predictions),
            "--override",
            str(temporal_dir / f"predictions_temporal_event_operator_top{args.topk}.jsonl"),
            "--output_jsonl",
            str(temporal_merged_predictions),
            "--method",
            "routed_compiler",
        ]
    )

    compiler_predictions = out_dir / f"predictions_routed_compiler_k{args.budget}.jsonl"
    if args.disable_preference_compiler:
        compiler_predictions = temporal_merged_predictions
    else:
        preference_predictions = Path(args.preference_predictions) if args.preference_predictions else out_dir / "preference_compiler_v2" / f"predictions_preference_session_evidence_adaptive_k{args.budget}.jsonl"
        if not args.preference_predictions:
            preference_data = out_dir / "preference_compiler_v2" / "preference_subset.jsonl"
            run(
                [
                    sys.executable,
                    "src/filter_dataset.py",
                    "--input_jsonl",
                    args.data,
                    "--output_jsonl",
                    str(preference_data),
                    "--meta_key",
                    "question_type",
                    "--meta_value",
                    "single-session-preference",
                ]
            )
            run(
                [
                    sys.executable,
                    "src/run_baselines.py",
                    "--data",
                    str(preference_data),
                    "--methods",
                    "preference_session_evidence_adaptive",
                    "--budgets",
                    args.budget,
                    "--budget_mode",
                    "token",
                    "--composition_mode",
                    "preference_profile_composition",
                    "--prompt_mode",
                    args.preference_prompt_mode,
                    "--max_output_tokens",
                    str(args.preference_max_output_tokens),
                    "--output_dir",
                    str(preference_predictions.parent),
                    "--max_workers",
                    str(args.max_workers),
                    "--request_retries",
                    str(args.request_retries),
                    "--request_retry_base",
                    str(args.request_retry_base),
                    "--model",
                    args.model,
                ]
            )
        run(
            [
                sys.executable,
                "src/merge_predictions_by_qid.py",
                "--base",
                str(temporal_merged_predictions),
                "--override",
                str(preference_predictions),
                "--output_jsonl",
                str(compiler_predictions),
                "--method",
                "routed_compiler_pref_v2",
            ]
        )

    if not args.disable_count_claim_operator:
        count_claim_predictions = (
            Path(args.count_claim_predictions)
            if args.count_claim_predictions
            else out_dir / "count_claim_operator" / f"predictions_count_claim_operator_gated_k{args.budget}.jsonl"
        )
        if not args.count_claim_predictions:
            raw_count_claim_predictions = (
                out_dir / "count_claim_operator" / f"predictions_count_claim_operator_raw_k{args.budget}.jsonl"
            )
            run(
                [
                    sys.executable,
                    "src/run_count_claim_operator.py",
                    "--data",
                    args.data,
                    "--fallback_predictions",
                    str(compiler_predictions),
                    "--output_jsonl",
                    str(raw_count_claim_predictions),
                    "--budget",
                    str(args.budget),
                    "--max_output_tokens",
                    str(args.count_claim_max_output_tokens),
                    "--max_workers",
                    str(args.max_workers),
                    "--request_retries",
                    str(args.request_retries),
                    "--request_retry_base",
                    str(args.request_retry_base),
                    "--model",
                    args.model,
                ]
            )
            run(
                [
                    sys.executable,
                    "src/apply_count_claim_policy.py",
                    "--operator_predictions",
                    str(raw_count_claim_predictions),
                    "--fallback_predictions",
                    str(compiler_predictions),
                    "--output_jsonl",
                    str(count_claim_predictions),
                ]
            )
        count_claim_merged_predictions = out_dir / f"predictions_routed_compiler_count_claim_k{args.budget}.jsonl"
        run(
            [
                sys.executable,
                "src/merge_predictions_by_qid.py",
                "--base",
                str(compiler_predictions),
                "--override",
                str(count_claim_predictions),
                "--output_jsonl",
                str(count_claim_merged_predictions),
                "--method",
                "routed_compiler_count_claim",
            ]
        )
        compiler_predictions = count_claim_merged_predictions

    if not args.disable_multi_session_operator:
        multi_session_predictions = (
            Path(args.multi_session_predictions)
            if args.multi_session_predictions
            else out_dir
            / "multi_session_operator"
            / f"predictions_multi_session_operator_gated_k{args.budget}.jsonl"
        )
        if not args.multi_session_predictions:
            raw_multi_session_predictions = (
                out_dir
                / "multi_session_operator"
                / f"predictions_multi_session_operator_raw_k{args.budget}.jsonl"
            )
            run(
                [
                    sys.executable,
                    "src/run_multi_session_aggregation_operator.py",
                    "--data",
                    args.data,
                    "--fallback_predictions",
                    str(compiler_predictions),
                    "--output_jsonl",
                    str(raw_multi_session_predictions),
                    "--budget",
                    str(args.budget),
                ]
            )
            run(
                [
                    sys.executable,
                    "src/apply_multi_session_operator_policy.py",
                    "--operator_predictions",
                    str(raw_multi_session_predictions),
                    "--fallback_predictions",
                    str(compiler_predictions),
                    "--output_jsonl",
                    str(multi_session_predictions),
                ]
            )
        multi_session_merged_predictions = (
            out_dir / f"predictions_routed_compiler_multi_session_k{args.budget}.jsonl"
        )
        run(
            [
                sys.executable,
                "src/merge_predictions_by_qid.py",
                "--base",
                str(compiler_predictions),
                "--override",
                str(multi_session_predictions),
                "--output_jsonl",
                str(multi_session_merged_predictions),
                "--method",
                "routed_compiler_multi_session",
            ]
        )
        compiler_predictions = multi_session_merged_predictions

    if not args.disable_duration_operator:
        duration_predictions = (
            Path(args.duration_predictions)
            if args.duration_predictions
            else out_dir / "duration_operator" / f"predictions_duration_policy_used_k{args.budget}.jsonl"
        )
        if not args.duration_predictions:
            raw_duration_predictions = (
                out_dir / "duration_operator" / f"predictions_duration_operator_raw_k{args.budget}.jsonl"
            )
            full_duration_predictions = (
                out_dir / "duration_operator" / f"predictions_duration_policy_full_k{args.budget}.jsonl"
            )
            run(
                [
                    sys.executable,
                    "src/run_multi_session_duration_operator.py",
                    "--data",
                    args.data,
                    "--fallback_predictions",
                    str(compiler_predictions),
                    "--output_jsonl",
                    str(raw_duration_predictions),
                    "--budget",
                    str(args.budget),
                    "--max_output_tokens",
                    str(args.duration_max_output_tokens),
                    "--max_workers",
                    str(args.max_workers),
                    "--request_retries",
                    str(args.request_retries),
                    "--request_retry_base",
                    str(args.request_retry_base),
                    "--model",
                    args.model,
                ]
            )
            run(
                [
                    sys.executable,
                    "src/apply_multi_session_duration_policy.py",
                    "--operator_predictions",
                    str(raw_duration_predictions),
                    "--fallback_predictions",
                    str(compiler_predictions),
                    "--output_jsonl",
                    str(full_duration_predictions),
                    "--policy",
                    "high_confidence",
                ]
            )
            run(
                [
                    sys.executable,
                    "src/apply_multi_session_duration_policy.py",
                    "--operator_predictions",
                    str(raw_duration_predictions),
                    "--fallback_predictions",
                    str(compiler_predictions),
                    "--output_jsonl",
                    str(duration_predictions),
                    "--policy",
                    "high_confidence",
                    "--only_used",
                ]
            )
        duration_merged_predictions = out_dir / f"predictions_routed_compiler_duration_k{args.budget}.jsonl"
        run(
            [
                sys.executable,
                "src/merge_predictions_by_qid.py",
                "--base",
                str(compiler_predictions),
                "--override",
                str(duration_predictions),
                "--output_jsonl",
                str(duration_merged_predictions),
                "--method",
                "routed_compiler_duration",
            ]
        )
        compiler_predictions = duration_merged_predictions

    if args.enable_slot_operators:
        slot_dir = out_dir / "slot_operators"
        slot_dir.mkdir(parents=True, exist_ok=True)
        slot_steps = [
            (
                "src/run_multi_session_numeric_table_operator.py",
                slot_dir / f"predictions_numeric_table_operator_k{args.budget}.jsonl",
                [],
            ),
            (
                "src/run_abstention_slot_operator.py",
                slot_dir / f"predictions_abstention_slot_operator_k{args.budget}.jsonl",
                [],
            ),
            (
                "src/run_arithmetic_slot_operator.py",
                slot_dir / f"predictions_arithmetic_slot_operator_k{args.budget}.jsonl",
                [],
            ),
            (
                "src/run_count_slot_operator.py",
                slot_dir / f"predictions_count_slot_operator_k{args.budget}.jsonl",
                [],
            ),
            (
                "src/run_duration_slot_operator.py",
                slot_dir / f"predictions_duration_slot_operator_k{args.budget}.jsonl",
                [],
            ),
        ]
        for script, output_jsonl, extra_args in slot_steps:
            compiler_predictions = apply_fallback_operator(
                script=script,
                data=args.data,
                fallback_predictions=compiler_predictions,
                output_jsonl=output_jsonl,
                extra_args=extra_args,
            )

        final_slot_predictions = out_dir / f"predictions_task_conditioned_memory_compiler_k{args.budget}.jsonl"
        run(
            [
                sys.executable,
                "src/merge_predictions_by_qid.py",
                "--base",
                str(compiler_predictions),
                "--override",
                str(compiler_predictions),
                "--output_jsonl",
                str(final_slot_predictions),
                "--method",
                "task_conditioned_memory_compiler",
            ]
        )
        compiler_predictions = final_slot_predictions

    if should_run_versioned_update_route(args):
        versioned_dir = out_dir / "versioned_update_route"
        versioned_dir.mkdir(parents=True, exist_ok=True)
        versioned_predictions = (
            Path(args.versioned_update_predictions)
            if args.versioned_update_predictions
            else versioned_dir / f"predictions_routed_versioned_compact_evidence_k{args.budget}.jsonl"
        )
        if not args.versioned_update_predictions:
            versioned_data = versioned_dir / "knowledge_update_subset.jsonl"
            run(
                [
                    sys.executable,
                    "src/filter_dataset.py",
                    "--input_jsonl",
                    args.data,
                    "--output_jsonl",
                    str(versioned_data),
                    "--meta_key",
                    "question_type",
                    "--meta_value",
                    "knowledge-update",
                ]
            )
            run(
                [
                    sys.executable,
                    "src/run_baselines.py",
                    "--data",
                    str(versioned_data),
                    "--methods",
                    "routed_versioned_compact_evidence",
                    "--budgets",
                    args.budget,
                    "--budget_mode",
                    "token",
                    "--composition_mode",
                    "versioned_evidence_table",
                    "--prompt_mode",
                    "strict_answer",
                    "--output_dir",
                    str(versioned_dir),
                    "--max_workers",
                    str(args.max_workers),
                    "--request_retries",
                    str(args.request_retries),
                    "--request_retry_base",
                    str(args.request_retry_base),
                    "--model",
                    args.model,
                ]
            )
        versioned_merged_predictions = (
            out_dir / f"predictions_task_conditioned_memory_compiler_versioned_update_k{args.budget}.jsonl"
        )
        run(
            [
                sys.executable,
                "src/merge_predictions_by_qid.py",
                "--base",
                str(compiler_predictions),
                "--override",
                str(versioned_predictions),
                "--output_jsonl",
                str(versioned_merged_predictions),
                "--method",
                "task_conditioned_memory_compiler_versioned_update",
            ]
        )
        compiler_predictions = versioned_merged_predictions

    if args.enable_relative_time_normalization:
        relative_time_dir = out_dir / "relative_time_normalization"
        relative_time_dir.mkdir(parents=True, exist_ok=True)
        relative_time_predictions = (
            Path(args.relative_time_predictions)
            if args.relative_time_predictions
            else relative_time_dir / f"predictions_relative_time_normalization_operator_k{args.budget}.jsonl"
        )
        if not args.relative_time_predictions:
            run(
                [
                    sys.executable,
                    "src/run_relative_time_normalization_operator.py",
                    "--data",
                    args.data,
                    "--fallback_predictions",
                    str(compiler_predictions),
                    "--output_jsonl",
                    str(relative_time_predictions),
                    "--scope",
                    "selected",
                    "--min_score",
                    str(args.relative_time_min_score),
                ]
            )
        relative_time_merged_predictions = (
            out_dir / f"predictions_task_conditioned_memory_compiler_relative_time_k{args.budget}.jsonl"
        )
        run(
            [
                sys.executable,
                "src/merge_predictions_by_qid.py",
                "--base",
                str(compiler_predictions),
                "--override",
                str(relative_time_predictions),
                "--output_jsonl",
                str(relative_time_merged_predictions),
                "--method",
                "task_conditioned_memory_compiler_relative_time",
            ]
        )
        compiler_predictions = relative_time_merged_predictions

    if args.enable_locomo_temporal_duration:
        locomo_duration_dir = out_dir / "locomo_temporal_duration"
        locomo_duration_dir.mkdir(parents=True, exist_ok=True)
        locomo_duration_predictions = (
            Path(args.locomo_duration_predictions)
            if args.locomo_duration_predictions
            else locomo_duration_dir / f"predictions_locomo_temporal_duration_operator_k{args.budget}.jsonl"
        )
        if not args.locomo_duration_predictions:
            run(
                [
                    sys.executable,
                    "src/run_locomo_temporal_duration_operator.py",
                    "--data",
                    args.data,
                    "--fallback_predictions",
                    str(compiler_predictions),
                    "--output_jsonl",
                    str(locomo_duration_predictions),
                    "--scope",
                    args.locomo_duration_scope,
                    "--min_score",
                    str(args.locomo_duration_min_score),
                ]
            )
        locomo_duration_merged_predictions = (
            out_dir / f"predictions_task_conditioned_memory_compiler_locomo_duration_k{args.budget}.jsonl"
        )
        run(
            [
                sys.executable,
                "src/merge_predictions_by_qid.py",
                "--base",
                str(compiler_predictions),
                "--override",
                str(locomo_duration_predictions),
                "--output_jsonl",
                str(locomo_duration_merged_predictions),
                "--method",
                "task_conditioned_memory_compiler_locomo_duration",
            ]
        )
        compiler_predictions = locomo_duration_merged_predictions

    print(f"[saved] predictions={compiler_predictions}")

    if args.judge:
        judge_dir = Path(args.judge_output_dir) if args.judge_output_dir else out_dir / "judge"
        run(
            [
                sys.executable,
                "src/judge_batch.py",
                "--data",
                args.data,
                "--predictions",
                str(compiler_predictions),
                "--output_dir",
                str(judge_dir),
                "--report_csv",
                str(judge_dir / "report.csv"),
                "--max_workers",
                str(args.max_workers),
                "--request_retries",
                str(args.request_retries),
                "--request_retry_base",
                str(args.request_retry_base),
                "--model",
                args.model,
            ]
        )


if __name__ == "__main__":
    main()
