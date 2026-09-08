"""Structured LLM planning for schema-grounded analytical requests."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.retrieval.llm_text_to_sql_planner import (
    SYSTEM_PROMPT_CONTRACT,
    LLMTextToSQLPlanner,
    PlannerStatus,
    TextToSQLAttemptState,
)
from src.rag.retrieval.semantic_layer import GLOBAL_SEMANTIC_REGISTRY
from src.rag.retrieval.text_to_sql.catalog import _schema_prompt, _source_prompt
from src.rag.retrieval.text_to_sql.models import (
    SchemaColumn,
    SpreadsheetSource,
    TextToSQLPlan,
    TextToSQLValidationError,
)
from src.rag.retrieval.text_to_sql_schema_context import (
    build_text_to_sql_schema_context,
)

logger = get_logger(__name__)

_CONTROLLED_PLANNER = LLMTextToSQLPlanner()


def _enum_value(value: Any) -> Any:
    return value.value if hasattr(value, "value") else value


def _planning_messages(
    query: str,
    columns: list[SchemaColumn],
    *,
    sources: list[SpreadsheetSource] | None = None,
    previous_plan: TextToSQLPlan | None = None,
    error: str | None = None,
) -> list[Any]:
    sources = sources or []
    source_keys = {source.key for source in sources}
    relationships = [
        {
            "id": relationship.id,
            "left_source": relationship.left_source_id,
            "right_source": relationship.right_source_id,
            "left_keys": relationship.left_key_ids,
            "right_keys": relationship.right_key_ids,
            "cardinality": relationship.cardinality,
            "fanout_policy": _enum_value(relationship.fanout_policy),
        }
        for relationship in GLOBAL_SEMANTIC_REGISTRY.relationships.values()
        if _enum_value(getattr(relationship, "status", "approved")) == "approved"
        and relationship.left_source_id in source_keys
        and relationship.right_source_id in source_keys
    ]
    metrics = [
        {
            "id": metric.id,
            "label": metric.label,
            "source_id": metric.source_id,
            "column_id": metric.column_id,
            "aggregate": _enum_value(metric.aggregate),
            "unit": metric.unit,
            "allowed_dimension_ids": metric.allowed_dimension_ids,
        }
        for metric in GLOBAL_SEMANTIC_REGISTRY.metrics.values()
        if metric.source_id in source_keys
    ]

    repair = ""
    if previous_plan is not None:
        repair = (
            "\nPREVIOUS PLAN:\n"
            + previous_plan.model_dump_json(indent=2)
            + "\nERROR TO REPAIR:\n"
            + str(error or "unknown validation error")[:1500]
            + "\nPreserve intent, source_keys, and relationship IDs.\n"
        )

    system_prompt = (
        SYSTEM_PROMPT_CONTRACT
        + "\n\nA join may use only an approved relationship ID listed below."
        + "\n\nPLAN_SCHEMA:\n"
        + json.dumps(TextToSQLPlan.model_json_schema(), ensure_ascii=False)
        + "\n\nSCHEMA:\n"
        + _schema_prompt(columns, query=query)
        + "\n\nSOURCES:\n"
        + _source_prompt(sources, query=query)
        + "\n\nAPPROVED_RELATIONSHIPS:\n"
        + json.dumps(relationships, ensure_ascii=False, indent=2)
        + "\n\nAPPROVED_METRICS:\n"
        + json.dumps(metrics, ensure_ascii=False, indent=2)
        + repair
    )
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=query),
    ]


def _plan_query(
    query: str,
    columns: list[SchemaColumn],
    *,
    sources: list[SpreadsheetSource] | None = None,
    previous_plan: TextToSQLPlan | None = None,
    error: str | None = None,
    project_id: str = "",
    attempt_state: TextToSQLAttemptState | None = None,
) -> TextToSQLPlan:
    """Adapt the controlled planner to the modular Text-to-SQL facade.

    This is the only active LLM entry point.  It preserves the public function
    used by benchmarks and dependency-injected tests while applying the shared
    semaphore, timeout, attempt limits, canonical plan hashing, and sanitized
    schema context implemented by ``LLMTextToSQLPlanner``.
    """
    sources = sources or []
    state = attempt_state or TextToSQLAttemptState()
    schema_context = build_text_to_sql_schema_context(
        project_id,
        columns,
        sources,
        query,
        max_columns=int(appConfig.get("text_to_sql_prompt_schema_columns", 120)),
    )

    if previous_plan is None:
        result = _CONTROLLED_PLANNER.create_plan(
            query,
            schema_context,
            state,
            deterministic_failure=error,
        )
    else:
        result = _CONTROLLED_PLANNER.repair_plan(
            query,
            schema_context,
            previous_plan,
            validation_errors=[str(error or "Unknown validation error")],
            immutable_paths=["source_keys", "joins"],
            attempt_number=state.repair_attempts + 1,
            state=state,
        )

    if result.plan is not None and result.status in {
        PlannerStatus.SUCCESS,
        PlannerStatus.NOT_APPLICABLE,
        PlannerStatus.NEEDS_CLARIFICATION,
    }:
        return result.plan

    retryable = result.status in {
        PlannerStatus.INVALID_OUTPUT,
    }
    raise TextToSQLValidationError(
        result.error_detail or f"Planner stopped with status={result.status.value}",
        error_code=f"LLM_{result.status.value.upper()}",
        retryable=retryable,
    )
