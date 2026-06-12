from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.deepseek_client import DeepSeekClient
from eval.metrics import mean, normalize_text


JUDGE_PROMPT = """You are evaluating an answer to a LongMemEval question.

Question type: {question_type}
Question: {question}
Gold answer: {gold}
Predicted answer: {prediction}

Decide whether the predicted answer should be counted as correct.

Guidelines:
- Judge semantic correctness, not exact wording.
- Ignore articles, punctuation, capitalization, and harmless extra words.
- For numeric duration answers, accept equivalent short forms and off-by-one inclusive counting variants if the gold answer explicitly allows them.
- For knowledge-update questions, count correct if the updated/current answer is present, even if extra stale context is mentioned.
- If the prediction says INSUFFICIENT but the gold answer is not INSUFFICIENT, mark incorrect.
- If the gold answer is INSUFFICIENT, mark correct only when the prediction clearly refuses or says insufficient information.

Return JSON only:
{{"label": "correct" or "incorrect", "reason": "short reason"}}"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--summary_csv", default="")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--thinking", default="disabled", choices=["disabled", "enabled"])
    parser.add_argument("--reasoning_effort", default="", choices=["", "low", "medium", "high", "max"])
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--request_retries", type=int, default=5)
    parser.add_argument("--request_retry_base", type=float, default=1.0)
    parser.add_argument("--max_output_tokens", type=int, default=80)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore existing output_jsonl and judge all rows from scratch.",
    )
    return parser.parse_args()


def load_meta(data_path: Path) -> Dict[str, Dict]:
    meta = {}
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            meta[str(row["qid"])] = row.get("meta", {})
    return meta


def parse_judge_response(text: str) -> Tuple[str, str]:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            obj = json.loads(text[start : end + 1])
        else:
            return "incorrect", f"unparseable judge response: {text[:120]}"
    label = normalize_text(obj.get("label", "incorrect"))
    if label not in {"correct", "incorrect"}:
        label = "incorrect"
    return label, str(obj.get("reason", "")).strip()


def fallback_mock_label(gold: object, prediction: object) -> Tuple[str, str]:
    g = normalize_text(gold)
    p = normalize_text(prediction)
    if g == p or g in p or p in g:
        return "correct", "mock substring match"
    return "incorrect", "mock mismatch"


def judge_one(row: Dict, qmeta: Dict, client: DeepSeekClient | None, max_output_tokens: int, mock: bool) -> Dict:
    if row.get("prediction") == "__ERROR__":
        label, reason = "incorrect", "generation request error"
    elif mock:
        label, reason = fallback_mock_label(row.get("gold"), row.get("prediction"))
    else:
        if client is None:
            raise RuntimeError("DeepSeek client required unless --mock is used")
        prompt = JUDGE_PROMPT.format(
            question_type=qmeta.get("question_type", "unknown"),
            question=row.get("question", ""),
            gold=row.get("gold", ""),
            prediction=row.get("prediction", ""),
        )
        resp = client.chat(prompt, temperature=0.0, max_tokens=max_output_tokens)
        label, reason = parse_judge_response(resp.answer)

    out = dict(row)
    out["question_type"] = qmeta.get("question_type", "unknown")
    out["judge_label"] = label
    out["judge_correct"] = 1.0 if label == "correct" else 0.0
    out["judge_reason"] = reason
    return out


def judge_error_row(row: Dict, qmeta: Dict, error: Exception) -> Dict:
    out = dict(row)
    out["question_type"] = qmeta.get("question_type", "unknown")
    out["judge_label"] = "incorrect"
    out["judge_correct"] = 0.0
    out["judge_reason"] = "judge request error"
    out["judge_error"] = str(error)
    return out


def load_existing_judgments(path: Path) -> Tuple[Dict[str, Dict], int]:
    existing: Dict[str, Dict] = {}
    error_rows = 0
    if not path.exists():
        return existing, error_rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            qid = str(row.get("qid", ""))
            if qid and "judge_correct" in row:
                if row.get("judge_error"):
                    error_rows += 1
                    continue
                existing[qid] = row
    return existing, error_rows


def render_progress(done: int, total: int, width: int = 28) -> str:
    ratio = done / max(1, total)
    filled = int(ratio * width)
    return f"judge [{'#' * filled}{'-' * (width - filled)}] {done}/{total} ({ratio*100:5.1f}%)"


def main() -> None:
    args = parse_args()
    pred_path = Path(args.predictions)
    out_path = Path(args.output_jsonl)
    rows = []
    with pred_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(
                    f"{pred_path}:{line_no}: {exc.msg}",
                    exc.doc,
                    exc.pos,
                ) from exc
    if args.limit > 0:
        rows = rows[: args.limit]
    meta = load_meta(Path(args.data))
    existing, existing_error_rows = ({}, 0) if args.overwrite else load_existing_judgments(out_path)
    if args.overwrite and out_path.exists():
        out_path.unlink()
    pending: List[Tuple[int, Dict]] = [
        (idx, row) for idx, row in enumerate(rows) if str(row.get("qid", "")) not in existing
    ]
    client = (
        None
        if args.mock
        else DeepSeekClient(
            model=args.model,
            max_retries=args.request_retries,
            retry_base_delay=args.request_retry_base,
            thinking=args.thinking,
            reasoning_effort=args.reasoning_effort or None,
        )
    )

    started = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = len(existing)
    total = len(rows)
    if existing:
        print(f"[resume] loaded={len(existing)} pending={len(pending)} output={out_path}")
    if existing_error_rows:
        print(f"[resume] retrying_prior_errors={existing_error_rows}")
    print(render_progress(done, total), end="\r", flush=True)

    new_rows_by_qid: Dict[str, Dict] = {}
    with out_path.open("a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
            futures = {
                ex.submit(
                    judge_one,
                    row,
                    meta.get(str(row.get("qid")), {}),
                    client,
                    args.max_output_tokens,
                    args.mock,
                ): (idx, row)
                for idx, row in pending
            }
            for fut in as_completed(futures):
                idx, row = futures[fut]
                qmeta = meta.get(str(row.get("qid")), {})
                try:
                    judged_row = fut.result()
                except Exception as e:
                    judged_row = judge_error_row(row, qmeta, e)
                qid = str(judged_row.get("qid", ""))
                if qid:
                    new_rows_by_qid[qid] = judged_row
                out_f.write(json.dumps(judged_row, ensure_ascii=False) + "\n")
                out_f.flush()
                done += 1
                print(render_progress(done, total), end="\r", flush=True)
    print(f"{render_progress(total, total)} elapsed={time.perf_counter()-started:.1f}s")

    all_by_qid = dict(existing)
    all_by_qid.update(new_rows_by_qid)
    out_rows = [all_by_qid[str(row.get("qid", ""))] for row in rows if str(row.get("qid", "")) in all_by_qid]

    by_type: Dict[str, List[float]] = {}
    error_count = 0
    for row in out_rows:
        by_type.setdefault(str(row.get("question_type", "unknown")), []).append(float(row["judge_correct"]))
        if row.get("judge_error"):
            error_count += 1
    overall = mean(float(r["judge_correct"]) for r in out_rows)
    print(f"[saved] {out_path}")
    print(f"judge_accuracy={overall:.4f} n={len(out_rows)} errors={error_count} missing={len(rows)-len(out_rows)}")
    for typ in sorted(by_type):
        print(f"{typ:24s} n={len(by_type[typ]):3d} judge_acc={mean(by_type[typ]):.4f}")

    if args.summary_csv:
        summary_path = Path(args.summary_csv)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["group", "n", "judge_accuracy", "errors", "missing"])
            writer.writeheader()
            writer.writerow(
                {
                    "group": "overall",
                    "n": len(out_rows),
                    "judge_accuracy": round(overall, 4),
                    "errors": error_count,
                    "missing": len(rows) - len(out_rows),
                }
            )
            for typ in sorted(by_type):
                writer.writerow(
                    {
                        "group": typ,
                        "n": len(by_type[typ]),
                        "judge_accuracy": round(mean(by_type[typ]), 4),
                        "errors": "",
                        "missing": "",
                    }
                )
        print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
