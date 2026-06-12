from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_route(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("Route must be QUESTION_TYPE=SOURCE_NAME")
    question_type, source = [part.strip() for part in text.split("=", 1)]
    if not question_type or not source:
        raise argparse.ArgumentTypeError("Route fields cannot be empty")
    return question_type, source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--source", action="append", required=True, help="NAME=JSONL")
    parser.add_argument("--default_source", required=True)
    parser.add_argument("--route", action="append", default=[], type=parse_route)
    parser.add_argument(
        "--route_mode",
        choices=["oracle", "heuristic", "heuristic_v4", "heuristic_v5", "heuristic_v8", "external"],
        default="oracle",
    )
    parser.add_argument(
        "--external_routes",
        default="",
        type=Path,
        help="Optional JSONL with qid and route_label/predicted_route for --route_mode external.",
    )
    parser.add_argument("--method", default="adaptive_task_router")
    parser.add_argument("--budget", default="")
    parser.add_argument("--output_jsonl", required=True, type=Path)
    parser.add_argument("--summary_csv", required=True, type=Path)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["qid"]): row for row in load_jsonl(path)}


def normalize_external_route(route: object) -> str:
    route_l = str(route or "").strip().lower().replace("_", "-")
    aliases = {
        "assistant": "assistant-recall",
        "assistant-recall": "assistant-recall",
        "single-session-assistant": "assistant-recall",
        "knowledge-update": "knowledge-update",
        "update": "knowledge-update",
        "personal-fact": "knowledge-update",
        "user-fact": "knowledge-update",
        "single-session-user": "knowledge-update",
        "preference": "single-session-preference",
        "recommendation": "single-session-preference",
        "single-session-preference": "single-session-preference",
        "multi-session": "multi-session",
        "aggregation": "multi-session",
        "aggregate": "multi-session",
        "temporal": "temporal-reasoning",
        "temporal-reasoning": "temporal-reasoning",
        "default": "default",
        "other": "default",
        "unknown": "default",
    }
    return aliases.get(route_l, "default")


def load_external_routes(path: Path | None) -> dict[str, tuple[str, str]]:
    if not path:
        return {}
    routes: dict[str, tuple[str, str]] = {}
    for row in load_jsonl(path):
        qid = str(row.get("qid", ""))
        if not qid:
            continue
        route_label = normalize_external_route(
            row.get("route_label")
            or row.get("predicted_route")
            or row.get("route")
            or row.get("label")
            or row.get("prediction")
        )
        reason = str(row.get("route_reason") or row.get("reason") or row.get("raw_response") or "")
        routes[qid] = (route_label, reason)
    return routes


def load_sources(items: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    sources: dict[str, dict[str, dict[str, Any]]] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Source must be NAME=JSONL: {item}")
        name, path = [part.strip() for part in item.split("=", 1)]
        sources[name] = load_map(Path(path))
    return sources


def qtype(row: dict[str, Any]) -> str:
    meta = row.get("meta", {}) or {}
    return str(row.get("question_type") or meta.get("question_type") or "unknown")


def norm(text: object) -> str:
    return " ".join(str(text).lower().split())


def has_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def memory_text(sample: dict[str, Any], max_chars: int = 12000) -> str:
    chunks: list[str] = []
    total = 0
    for memory in sample.get("memory_bank", []):
        text = str(memory.get("text", ""))
        if not text:
            continue
        chunks.append(text)
        total += len(text)
        if total >= max_chars:
            break
    return norm("\n".join(chunks))


def classify_heuristic(sample: dict[str, Any]) -> tuple[str, str]:
    """Predict a route label without using benchmark-provided question_type/category."""
    question = norm(sample.get("question", ""))
    memories = memory_text(sample)

    temporal_patterns = [
        r"\bhow many (?:days|weeks|months|years) (?:passed|ago|since|between)\b",
        r"\bwhich .* happened (?:first|last|earlier|later)\b",
        r"\border from first to last\b",
        r"\bfrom first to last\b",
        r"\bbefore\b",
        r"\bafter\b",
        r"\bwhen\b",
        r"\bwhat date\b",
        r"\bwhat month\b",
        r"\byesterday\b",
        r"\blast (?:week|month|year|friday|monday|tuesday|wednesday|thursday|saturday|sunday)\b",
    ]
    is_temporal = has_any(question, temporal_patterns)

    strong_aggregate_patterns = [
        r"\bhow much total\b",
        r"\btotal (?:number|money|amount|cost|distance|hours|days|weeks|months|years|pieces|people|episodes|expenses|spent)\b",
        r"\bin total\b",
        r"\bcombined\b",
        r"\bdifferent (?:types|kinds|doctors|restaurants|places|items|projects|events|museums|cuisines|services|galleries)\b",
        r"\bacross\b",
        r"\bboth\b",
        r"\bincluding\b",
        r"\baverage\b",
        r"\bdifference\b",
        r"\bcompared to\b",
        r"\bpercentage\b",
        r"\bhow much more\b",
        r"\ball (?:the )?(?:items|projects|trips|events|movies|plants|recipes|expenses|charity events|workshops)\b",
        r"\b(?:two|three|four|five) .*(?:destinations|events|trips|orders|stores|films|movies|weekends|months)\b",
        r"\b(?:and|or) (?:bought|assembled|sold|fixed|downloaded|attended|completed|acquired|inherited|visited|used|earned)\b",
    ]
    weak_aggregate_patterns = [
        r"\bhow much total\b",
        r"\bhow many .* (?:last|past|recent|this year|this month|this week)\b",
        r"\bhow many .* (?:did i spend|did i attend|did i visit|did i bake|did i acquire|did i buy|did i service|did i replace|did i raise)\b",
        r"\bwhich .* (?:most|higher|larger|more|older)\b",
        r"\bhow long did it take me to (?:watch|finish|complete|drive|travel|receive)\b",
    ]
    temporal_count_patterns = [
        r"\bhow many (?:days|weeks|months|years) (?:passed|ago|since|between)\b",
        r"\bwhich .* happened\b",
        r"\border from first to last\b",
    ]
    is_strong_multi = has_any(question, strong_aggregate_patterns) and not has_any(question, temporal_count_patterns)
    is_weak_multi = has_any(question, weak_aggregate_patterns) and not has_any(question, temporal_count_patterns)

    locomo_multihop_patterns = [
        r"\bwhy\b",
        r"\bhow did\b",
        r"\bwhat did .* (?:do|say|feel|think) (?:after|before|when)\b",
        r"\brelationship between\b",
        r"\bconnect(?:ed|ion)?\b",
    ]
    is_multihop_like = has_any(question, locomo_multihop_patterns)

    update_patterns = [
        r"\bnow\b",
        r"\bcurrently\b",
        r"\bmost recent\b",
        r"\bnew(?:est)?\b",
        r"\bafter (?:her|his|my|their) recent\b",
        r"\bchanged\b",
        r"\bmoved to\b",
    ]
    memory_update_markers = [
        "updated",
        "changed",
        "now ",
        "currently",
        "no longer",
        "instead",
        "moved from",
        "moved to",
        "new ",
        "latest",
        "most recent",
    ]
    is_update = has_any(question, update_patterns) or sum(marker in memories for marker in memory_update_markers) >= 3

    progress_or_latest_patterns = [
        r"\bcurrently\b",
        r"\bcurrent\b",
        r"\bnow\b",
        r"\bso far\b",
        r"\bsince i started\b",
        r"\bsince i began\b",
        r"\bhave i completed\b",
        r"\bhave i finished\b",
        r"\bdo i currently\b",
    ]
    is_progress_or_latest = has_any(question, progress_or_latest_patterns)

    if is_strong_multi:
        return "multi-session", "aggregate question pattern"
    if is_temporal:
        return "temporal-reasoning", "temporal question pattern"
    if is_update or is_progress_or_latest:
        return "knowledge-update", "update/progress evidence pattern"
    if is_weak_multi:
        return "multi-session", "weak aggregate question pattern"
    if is_multihop_like:
        return "multi-hop", "multi-hop question pattern"
    return "default", "no specialized route pattern"


def classify_heuristic_v4(sample: dict[str, Any]) -> tuple[str, str]:
    """Higher-precision router for multi-session aggregation before update cues."""
    question = norm(sample.get("question", ""))

    high_precision_multi_patterns = [
        r"\bhow many days did i spend\b",
        r"\bhow much did i spend on\b",
        r"\bhow many .* do i attend in a typical week\b",
        r"\bhow many points do i need\b",
        r"\bhow many .* subscriptions do i currently have\b",
        r"\bhow many .* do i currently (?:have|own)\b",
        r"\bhow many .* (?:have i led|am i currently leading|have i led or am currently leading)\b",
        r"\bhow many musical instruments do i currently own\b",
        r"\bwhich .* did i gain the most\b",
        r"\bwhich .* (?:most|highest|largest|lowest|least) .* over the past\b",
    ]
    if has_any(question, high_precision_multi_patterns):
        return "multi-session", "high-precision aggregation pattern"

    return classify_heuristic(sample)


def classify_heuristic_v5(sample: dict[str, Any]) -> tuple[str, str]:
    """No-label deployable router with explicit preference and user-fact routes.

    v4 used global memory-bank update markers as a weak route signal. That helps
    update recall, but it also sends many assistant-recall and preference
    questions into the personal-fact compiler. v5 keeps routing query-driven and
    adds a dedicated preference-recommendation route.
    """
    question = norm(sample.get("question", ""))

    preference_patterns = [
        r"\bcan you (?:suggest|recommend)\b",
        r"\bany (?:suggestions|recommendations|tips|advice|ideas)\b",
        r"\bdo you have any (?:suggestions|recommendations|tips|advice|ideas)\b",
        r"\bwhat should i\b",
        r"\bwhat do you think\b",
        r"\bwhich one to choose\b",
        r"\btrying to decide\b",
        r"\bwould complement my\b",
        r"\bwhat to (?:serve|buy|choose|look for|watch|bake)\b",
        r"\bdo you think it (?:might|would|could)\b",
        r"\bcould there be a reason\b",
    ]
    if has_any(question, preference_patterns):
        return "single-session-preference", "preference/recommendation request pattern"

    assistant_recall_patterns = [
        r"\bprevious (?:conversation|chat|discussion|game)\b",
        r"\bour previous\b",
        r"\bfollow up on our previous\b",
        r"\blooking back at our previous\b",
        r"\bgoing (?:back|through) our previous\b",
        r"\bcan you remind me\b",
        r"\bi remember you (?:told|mentioned|provided|suggested|recommended)\b",
        r"\byou (?:mentioned|recommended|suggested|provided|told me|made)\b",
    ]
    if has_any(question, assistant_recall_patterns):
        return "default", "assistant-recall question pattern"

    high_precision_multi_patterns = [
        r"\bhow many days did i spend\b",
        r"\bhow much did i spend on\b",
        r"\bhow many .* do i attend in a typical week\b",
        r"\bhow many points do i need\b",
        r"\bhow many .* subscriptions do i currently have\b",
        r"\bhow many .* do i currently (?:have|own)\b",
        r"\bhow many .* (?:have i led|am i currently leading|have i led or am currently leading)\b",
        r"\bhow many musical instruments do i currently own\b",
        r"\bwhich .* did i gain the most\b",
        r"\bwhich .* (?:most|highest|largest|lowest|least) .* over the past\b",
    ]
    strong_aggregate_patterns = [
        r"\bhow much total\b",
        r"\btotal (?:number|money|amount|cost|distance|hours|days|weeks|months|years|pieces|people|episodes|expenses|spent)\b",
        r"\bin total\b",
        r"\bcombined\b",
        r"\bdifferent (?:types|kinds|doctors|restaurants|places|items|projects|events|museums|cuisines|services|galleries)\b",
        r"\bacross\b",
        r"\bboth\b",
        r"\baverage\b",
        r"\bdifference\b",
        r"\bcompared to\b",
        r"\bpercentage\b",
        r"\bhow much more\b",
        r"\ball (?:the )?(?:items|projects|trips|events|movies|plants|recipes|expenses|charity events|workshops)\b",
        r"\b(?:two|three|four|five) .*(?:destinations|events|trips|orders|stores|films|movies|weekends|months)\b",
    ]
    temporal_count_patterns = [
        r"\bhow many (?:days|weeks|months|years) (?:passed|ago|since|between)\b",
        r"\bwhich .* happened\b",
        r"\border from first to last\b",
    ]
    if (has_any(question, high_precision_multi_patterns) or has_any(question, strong_aggregate_patterns)) and not has_any(
        question, temporal_count_patterns
    ):
        return "multi-session", "aggregation question pattern"

    temporal_patterns = [
        r"\bhow many (?:days|weeks|months|years) (?:passed|ago|since|between)\b",
        r"\bhow many (?:days|weeks|months|years) (?:had passed|did it take)\b",
        r"\bwhich .* happened (?:first|last|earlier|later)\b",
        r"\bwho did i meet first\b",
        r"\bwhich .* did i .* first\b",
        r"\border of .* events\b",
        r"\border from first to last\b",
        r"\bfrom first to last\b",
        r"\bbefore\b",
        r"\bafter\b",
        r"\ba week ago\b",
        r"\btwo weeks ago\b",
        r"\bthree weeks ago\b",
        r"\bfour weeks ago\b",
        r"\ba month ago\b",
        r"\blast (?:week|month|year|friday|monday|tuesday|wednesday|thursday|saturday|sunday)\b",
    ]
    if has_any(question, temporal_patterns):
        return "temporal-reasoning", "temporal question pattern"

    personal_fact_patterns = [
        r"^(?:what|where|when|who)\b.*\b(?:i|my|me)\b",
        r"^how (?:many|much|long|often)\b.*\b(?:i|my|me)\b",
        r"\bdo i (?:have|currently|still|need|own|use|see)\b",
        r"\bdid i\b",
        r"\bhave i\b",
        r"\bam i\b",
        r"\bwhere do i\b",
        r"\bwhat type of .* did i\b",
        r"\bwhat is (?:the name of )?my\b",
        r"\bwhat was (?:the name of )?my\b",
    ]
    update_patterns = [
        r"\bnow\b",
        r"\bcurrently\b",
        r"\bcurrent\b",
        r"\bmost recent\b",
        r"\bnew(?:est)?\b",
        r"\bsince i started\b",
        r"\bsince i began\b",
        r"\bhave i completed\b",
        r"\bhave i finished\b",
        r"\bchanged\b",
        r"\bswitch(?:ed)? to\b",
        r"\bmoved to\b",
    ]
    if has_any(question, personal_fact_patterns) or has_any(question, update_patterns):
        return "knowledge-update", "personal fact/update query pattern"

    weak_aggregate_patterns = [
        r"\bhow many .* (?:last|past|recent|this year|this month|this week)\b",
        r"\bwhich .* (?:most|higher|larger|more|older)\b",
    ]
    if has_any(question, weak_aggregate_patterns):
        return "multi-session", "weak aggregate question pattern"

    return "default", "no specialized route pattern"


def classify_heuristic_v8(sample: dict[str, Any]) -> tuple[str, str]:
    """v8 keeps v5 guards but exposes assistant recall as its own contract."""
    route_label, route_reason = classify_heuristic_v5(sample)
    if route_reason == "assistant-recall question pattern":
        return "assistant-recall", route_reason
    return route_label, route_reason


def classify_contract_policy_v9(sample: dict[str, Any]) -> tuple[str, str]:
    """Select a TRACE evidence contract from query-level memory operations.

    This policy avoids LongMemEval category names internally.  It maps a query
    to general memory operations: constraint extraction, prior assistant-act
    recovery, temporal grounding, evidence aggregation, or state resolution.
    """
    question = norm(sample.get("question", ""))

    constraint_patterns = [
        r"\bcan you (?:suggest|recommend)\b",
        r"\bany (?:suggestions|recommendations|tips|advice|ideas)\b",
        r"\bdo you have any (?:suggestions|recommendations|tips|advice|ideas)\b",
        r"\bwhat should i\b",
        r"\bwhat do you think\b",
        r"\bwhich one to choose\b",
        r"\btrying to decide\b",
        r"\bwould complement my\b",
        r"\bwhat to (?:serve|buy|choose|look for|watch|bake)\b",
        r"\bdo you think it (?:might|would|could)\b",
        r"\bcould there be a reason\b",
    ]
    if has_any(question, constraint_patterns):
        return "single-session-preference", "constraint extraction contract"

    assistant_act_patterns = [
        r"\bprevious (?:conversation|chat|discussion|game)\b",
        r"\bour previous\b",
        r"\bfollow up on our previous\b",
        r"\blooking back at our previous\b",
        r"\bgoing (?:back|through) our previous\b",
        r"\bcan you remind me\b",
        r"\bi remember you (?:told|mentioned|provided|suggested|recommended)\b",
        r"\byou (?:mentioned|recommended|suggested|provided|told me|made)\b",
    ]
    if has_any(question, assistant_act_patterns):
        return "assistant-recall", "prior assistant-act recovery contract"

    elapsed_temporal_patterns = [
        r"\bhow many (?:days|weeks|months|years) (?:passed|ago|since|between)\b",
        r"\bhow many (?:days|weeks|months|years) (?:had passed|did it take)\b",
    ]
    pre_temporal_aggregation_patterns = [
        r"\bhow much total\b",
        r"\bhow much did i spend on\b",
        r"\bhow much will i save\b",
        r"\btotal (?:number|money|amount|cost|distance|hours|days|weeks|months|years|pieces|people|episodes|expenses|spent)\b",
        r"\bin total\b",
        r"\bcombined\b",
        r"\baverage\b",
        r"\bdifference\b",
        r"\bcompared to\b",
        r"\bpercentage\b",
        r"\bhow much more\b",
        r"\bwhat was the page count of\b",
        r"\bhow many years older\b",
        r"\bhow many .* (?:in|during|over|within) (?:the )?(?:last|past|recent|typical|current|this|january|february|march|april|may|june|july|august|september|october|november|december|spring|summer|fall|autumn|winter)\b",
        r"\bhow many .* (?:in|during|over|within) (?:a )?typical\b",
        r"\bhow many .* (?:did i|have i) (?:go to|attend|visit|buy|bake|raise|spend|earn|save|add|acquire|inherit|service|replace|try|watch|read|finish|complete|lead|re-watch)\b",
        r"\bhow much have i (?:made|earned|spent|raised|saved)\b",
        r"\bwhat is the total time\b",
        r"\bhow many .* (?:do i need to|left to|were born|currently have, including|or am currently)\b",
        r"\bhow many .* (?:including| and | or )\b",
        r"\bdifferent (?:types|kinds|doctors|restaurants|places|items|projects|events|museums|cuisines|services|galleries)\b",
    ]
    if has_any(question, pre_temporal_aggregation_patterns) and not has_any(question, elapsed_temporal_patterns):
        return "multi-session", "evidence aggregation contract"

    temporal_grounding_patterns = [
        r"\bhow many (?:days|weeks|months|years) (?:passed|ago|since|between)\b",
        r"\bhow many (?:days|weeks|months|years) (?:had passed|did it take)\b",
        r"\bwhich .* happened (?:first|last|earlier|later)\b",
        r"\bwho did i meet first\b",
        r"\bwhich .* did i .* first\b",
        r"\border of .* events\b",
        r"\border from first to last\b",
        r"\bfrom first to last\b",
        r"\bbefore\b",
        r"\bafter\b",
        r"\ba week ago\b",
        r"\btwo weeks ago\b",
        r"\bthree weeks ago\b",
        r"\bfour weeks ago\b",
        r"\ba month ago\b",
        r"\blast (?:week|month|year|friday|monday|tuesday|wednesday|thursday|saturday|sunday)\b",
    ]
    if has_any(question, temporal_grounding_patterns):
        return "temporal-reasoning", "temporal grounding contract"

    state_resolution_patterns = [
        r"\bnow\b",
        r"\bcurrently\b",
        r"\bcurrent\b",
        r"\bmost recent\b",
        r"\bnew(?:est)?\b",
        r"\bsince i started\b",
        r"\bsince i began\b",
        r"\bhave i completed\b",
        r"\bhave i finished\b",
        r"\bchanged\b",
        r"\bswitch(?:ed)? to\b",
        r"\bmoved to\b",
    ]
    is_state_resolution = has_any(question, state_resolution_patterns)

    aggregation_patterns = [
        r"\bhow much total\b",
        r"\btotal (?:number|money|amount|cost|distance|hours|days|weeks|months|years|pieces|people|episodes|expenses|spent)\b",
        r"\bin total\b",
        r"\bcombined\b",
        r"\bdifferent (?:types|kinds|doctors|restaurants|places|items|projects|events|museums|cuisines|services|galleries)\b",
        r"\bacross\b",
        r"\bboth\b",
        r"\baverage\b",
        r"\bdifference\b",
        r"\bcompared to\b",
        r"\bpercentage\b",
        r"\bhow much more\b",
        r"\bhow much will i save\b",
        r"\bhow many .* (?:did i|have i) (?:go to|attend|visit|buy|bake|raise|spend|earn|save|add|acquire|service|replace|try|watch|read|finish|complete)\b",
        r"\bhow many .* (?:in|during) (?:january|february|march|april|may|june|july|august|september|october|november|december|spring|summer|fall|autumn|winter)\b",
        r"\bwhich .* (?:most|highest|largest|lowest|least) .* over the past\b",
        r"\bwhich .* did i gain the most\b",
    ]
    # "since I started/began" is often a latest-state query rather than a
    # multi-source count. Keep it in state resolution unless another explicit
    # aggregate cue is present.
    since_state_query = has_any(question, [r"\bsince i started\b", r"\bsince i began\b"])
    if has_any(question, aggregation_patterns) and not since_state_query:
        return "multi-session", "evidence aggregation contract"

    if is_state_resolution:
        return "knowledge-update", "state resolution contract"

    entity_property_patterns = [
        r"^(?:what|where|when|who)\b.*\b(?:i|my|me)\b",
        r"^how (?:many|much|long|often)\b.*\b(?:i|my|me)\b",
        r"\bdo i (?:have|currently|still|need|own|use|see)\b",
        r"\bdid i\b",
        r"\bhave i\b",
        r"\bam i\b",
        r"\bwhere do i\b",
        r"\bwhat type of .* did i\b",
        r"\bwhat is (?:the name of )?my\b",
        r"\bwhat was (?:the name of )?my\b",
    ]
    if has_any(question, entity_property_patterns):
        return "knowledge-update", "entity-property lookup contract"

    return "default", "generic evidence contract"


def is_correct(row: dict[str, Any]) -> bool:
    if "judge_correct" in row:
        return float(row.get("judge_correct") or 0.0) >= 0.5
    if "exact_match" in row:
        return float(row.get("exact_match") or 0.0) >= 0.5
    return str(row.get("judge_label", "")).lower() == "correct"


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def compose(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = load_map(args.data)
    sources = load_sources(args.source)
    external_routes = load_external_routes(args.external_routes) if args.route_mode == "external" else {}
    routes = dict(args.route)
    if args.default_source not in sources:
        raise ValueError(f"default source not found: {args.default_source}")
    for source in routes.values():
        if source not in sources:
            raise ValueError(f"route source not found: {source}")

    output_rows: list[dict[str, Any]] = []
    scores_by_type: dict[str, list[float]] = defaultdict(list)
    selected_by_type: Counter[str] = Counter()
    selected_by_source: Counter[str] = Counter()

    for qid, sample in data.items():
        if args.route_mode == "heuristic_v5":
            route_label, route_reason = classify_heuristic_v5(sample)
        elif args.route_mode == "heuristic_v8":
            route_label, route_reason = classify_heuristic_v8(sample)
        elif args.route_mode == "heuristic_v4":
            route_label, route_reason = classify_heuristic_v4(sample)
        elif args.route_mode == "heuristic":
            route_label, route_reason = classify_heuristic(sample)
        elif args.route_mode == "external":
            route_label, route_reason = external_routes.get(qid, ("default", "missing external route prediction"))
        else:
            route_label, route_reason = qtype(sample), "benchmark question_type"
        source_name = routes.get(route_label, args.default_source)
        source_rows = sources[source_name]
        if qid not in source_rows:
            raise KeyError(f"qid {qid} missing from source {source_name}")
        row = dict(source_rows[qid])
        row["method"] = args.method
        row["budget"] = args.budget or row.get("budget", "")
        row["adaptive_source"] = source_name
        row["adaptive_route_mode"] = args.route_mode
        row["adaptive_route_label"] = route_label
        row["adaptive_route_reason"] = route_reason
        row["adaptive_question_type"] = qtype(sample)
        row["adaptive_routes"] = routes
        output_rows.append(row)

        score = 1.0 if is_correct(row) else 0.0
        scores_by_type["all"].append(score)
        scores_by_type[qtype(sample)].append(score)
        selected_by_type[qtype(sample)] += 1
        selected_by_source[source_name] += 1

    summary_rows: list[dict[str, Any]] = []
    for group, scores in sorted(scores_by_type.items(), key=lambda item: (item[0] != "all", item[0])):
        summary_rows.append(
            {
                "method": args.method,
                "budget": args.budget,
                "question_type": group,
                "n": len(scores),
                "accuracy": mean(scores),
                "routes": json.dumps(routes, sort_keys=True),
                "default_source": args.default_source,
                "route_mode": args.route_mode,
            }
        )
    summary_rows.append(
        {
            "method": args.method,
            "budget": args.budget,
            "question_type": "__source_counts__",
            "n": sum(selected_by_source.values()),
            "accuracy": "",
            "routes": json.dumps(dict(selected_by_source), sort_keys=True),
            "default_source": args.default_source,
            "route_mode": args.route_mode,
        }
    )
    summary_rows.append(
        {
            "method": args.method,
            "budget": args.budget,
            "question_type": "__type_counts__",
            "n": sum(selected_by_type.values()),
            "accuracy": "",
            "routes": json.dumps(dict(selected_by_type), sort_keys=True),
            "default_source": args.default_source,
            "route_mode": args.route_mode,
        }
    )
    return output_rows, summary_rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "budget", "question_type", "n", "accuracy", "routes", "default_source", "route_mode"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            if isinstance(out.get("accuracy"), float):
                out["accuracy"] = f"{out['accuracy']:.4f}"
            writer.writerow(out)


def main() -> None:
    args = parse_args()
    output_rows, summary_rows = compose(args)
    write_jsonl(output_rows, args.output_jsonl)
    write_csv(summary_rows, args.summary_csv)
    print(f"[saved] {args.output_jsonl}")
    print(f"[saved] {args.summary_csv}")
    for row in summary_rows:
        if row["question_type"] != "__type_counts__":
            print(row)


if __name__ == "__main__":
    main()
