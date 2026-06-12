from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class MemoryTask(str, Enum):
    """Task families used by the task-conditioned memory compiler."""

    KNOWLEDGE_UPDATE = "knowledge-update"
    MULTI_SESSION = "multi-session"
    SINGLE_SESSION_ASSISTANT = "single-session-assistant"
    SINGLE_SESSION_PREFERENCE = "single-session-preference"
    SINGLE_SESSION_USER = "single-session-user"
    TEMPORAL_REASONING = "temporal-reasoning"
    UNKNOWN = "unknown"


class EvidenceSchema(str, Enum):
    """Compiled evidence schemas exposed in the paper method."""

    BUDGETED_EVIDENCE = "budgeted_evidence"
    VERSIONED_VALUE = "versioned_value"
    NUMERIC_AGGREGATION = "numeric_aggregation"
    ARITHMETIC_SLOT = "arithmetic_slot"
    COUNT_SLOT = "count_slot"
    DURATION_SLOT = "duration_slot"
    ABSTENTION_SLOT = "abstention_slot"
    TEMPORAL_EVENT = "temporal_event"
    RELATIVE_TIME = "relative_time"
    ENTITY_EVENT_GRAPH = "entity_event_graph"


class ReadoutOperator(str, Enum):
    """Readout operators over compiled evidence."""

    LLM_READER = "llm_reader"
    LATEST_VALUE = "latest_value"
    SUM = "sum"
    COUNT = "count"
    DIFFERENCE = "difference"
    DURATION = "duration"
    ABSTAIN = "abstain"
    NORMALIZE_TIME = "normalize_time"
    GRAPH_CHAIN = "graph_chain"


@dataclass(frozen=True)
class CompilerStage:
    name: str
    task: MemoryTask | str
    schema: EvidenceSchema | str
    operator: ReadoutOperator | str
    implementation: str
    uses_llm: bool = False
    description: str = ""


FROZEN_V2_STAGES: tuple[CompilerStage, ...] = (
    CompilerStage(
        name="routed_bec",
        task="all",
        schema=EvidenceSchema.BUDGETED_EVIDENCE,
        operator=ReadoutOperator.LLM_READER,
        implementation="src/run_baselines.py::routed_bec",
        uses_llm=True,
        description="Budgeted evidence compiler base route.",
    ),
    CompilerStage(
        name="temporal_event",
        task=MemoryTask.TEMPORAL_REASONING,
        schema=EvidenceSchema.TEMPORAL_EVENT,
        operator=ReadoutOperator.LLM_READER,
        implementation="src/run_temporal_event_operator.py",
        uses_llm=False,
        description="Extracts temporal facts and applies deterministic temporal comparisons.",
    ),
    CompilerStage(
        name="relative_time_normalization",
        task=MemoryTask.TEMPORAL_REASONING,
        schema=EvidenceSchema.RELATIVE_TIME,
        operator=ReadoutOperator.NORMALIZE_TIME,
        implementation="src/run_relative_time_normalization_operator.py",
        uses_llm=False,
        description="Anchors relative time expressions to session dates for temporal QA.",
    ),
    CompilerStage(
        name="numeric_table",
        task=MemoryTask.MULTI_SESSION,
        schema=EvidenceSchema.NUMERIC_AGGREGATION,
        operator=ReadoutOperator.SUM,
        implementation="src/run_multi_session_numeric_table_operator.py",
        uses_llm=False,
        description="Compiles numeric multi-session evidence into aggregation tables.",
    ),
    CompilerStage(
        name="abstention_slot",
        task="all",
        schema=EvidenceSchema.ABSTENTION_SLOT,
        operator=ReadoutOperator.ABSTAIN,
        implementation="src/run_abstention_slot_operator.py",
        uses_llm=False,
        description="Rejects when required evidence slots are missing.",
    ),
    CompilerStage(
        name="arithmetic_slot",
        task=MemoryTask.MULTI_SESSION,
        schema=EvidenceSchema.ARITHMETIC_SLOT,
        operator=ReadoutOperator.DIFFERENCE,
        implementation="src/run_arithmetic_slot_operator.py",
        uses_llm=False,
        description="Executes arithmetic readouts over extracted slots.",
    ),
    CompilerStage(
        name="count_slot",
        task=MemoryTask.MULTI_SESSION,
        schema=EvidenceSchema.COUNT_SLOT,
        operator=ReadoutOperator.COUNT,
        implementation="src/run_count_slot_operator.py",
        uses_llm=False,
        description="Executes task-specific count readouts.",
    ),
    CompilerStage(
        name="duration_slot",
        task=MemoryTask.MULTI_SESSION,
        schema=EvidenceSchema.DURATION_SLOT,
        operator=ReadoutOperator.DURATION,
        implementation="src/run_duration_slot_operator.py",
        uses_llm=False,
        description="Executes duration and unit-conversion readouts.",
    ),
    CompilerStage(
        name="versioned_update",
        task=MemoryTask.KNOWLEDGE_UPDATE,
        schema=EvidenceSchema.VERSIONED_VALUE,
        operator=ReadoutOperator.LATEST_VALUE,
        implementation="src/run_baselines.py::routed_versioned_compact_evidence",
        uses_llm=True,
        description="Compiles stale/current update evidence into a versioned evidence table.",
    ),
    CompilerStage(
        name="entity_event_graph",
        task="locomo-single-hop/multi-hop",
        schema=EvidenceSchema.ENTITY_EVENT_GRAPH,
        operator=ReadoutOperator.GRAPH_CHAIN,
        implementation="src/entity_event_graph.py",
        uses_llm=False,
        description="Extracts utterance-level entity-event nodes for LoCoMo-style evidence-chain diagnostics.",
    ),
)


def stage_names(stages: Iterable[CompilerStage] = FROZEN_V2_STAGES) -> list[str]:
    return [stage.name for stage in stages]


def stage_manifest(stages: Iterable[CompilerStage] = FROZEN_V2_STAGES) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for stage in stages:
        rows.append(
            {
                "name": stage.name,
                "task": str(stage.task.value if isinstance(stage.task, Enum) else stage.task),
                "schema": str(stage.schema.value if isinstance(stage.schema, Enum) else stage.schema),
                "operator": str(stage.operator.value if isinstance(stage.operator, Enum) else stage.operator),
                "implementation": stage.implementation,
                "uses_llm": stage.uses_llm,
                "description": stage.description,
            }
        )
    return rows
