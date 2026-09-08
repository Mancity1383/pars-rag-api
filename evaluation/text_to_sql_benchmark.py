"""Schema-neutral, capability-level evaluation for the Text-to-SQL planner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Literal

from src.rag.retrieval.semantic_layer import (
    GLOBAL_SEMANTIC_REGISTRY,
    SemanticRelationship,
)
from src.rag.retrieval.text_to_sql import (
    SchemaColumn,
    SpreadsheetSource,
    TextToSQLPlan,
    _deterministic_plan,
    _normalize,
    _plan_query,
    validate_text_to_sql_plan,
)

PlannerMode = Literal["deterministic", "llm", "hybrid"]
Planner = Callable[
    [str, list[SchemaColumn], list[SpreadsheetSource]],
    TextToSQLPlan | None,
]


def load_planner_benchmark(path: str | Path) -> list[dict[str, Any]]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Text-to-SQL benchmark must be a non-empty JSON array")
    ids: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Benchmark record {index} must be an object")
        for field in ("id", "query", "schema", "expected"):
            if not record.get(field):
                raise ValueError(f"Benchmark record {index} is missing {field}")
        if record["id"] in ids:
            raise ValueError(f"Duplicate benchmark id: {record['id']}")
        ids.add(record["id"])
    return records


def schema_from_record(record: dict[str, Any]) -> list[SchemaColumn]:
    columns = []
    for item in record["schema"]:
        value_count = int(item.get("value_count", 100))
        column_type = item.get("type", "text")
        columns.append(
            SchemaColumn(
                normalized=_normalize(item["name"]),
                name=item["name"],
                value_count=value_count,
                numeric_count=(
                    value_count if column_type in {"number", "percentage"} else 0
                ),
                date_count=value_count if column_type == "date" else 0,
                samples=[str(value) for value in item.get("samples", [])],
                percent_count=(value_count if column_type == "percentage" else 0),
                distinct_count=int(
                    round(value_count * float(item.get("uniqueness", 0.5)))
                ),
            )
        )
    return columns


def sources_from_record(
    record: dict[str, Any],
    columns: list[SchemaColumn],
) -> list[SpreadsheetSource]:
    by_name = {column.normalized: column for column in columns}
    sources = []
    for item in record.get("sources", []):
        names = {_normalize(name) for name in item["columns"]}
        profiles = {name: by_name[name] for name in names if name in by_name}
        sources.append(
            SpreadsheetSource(
                key=item["key"],
                document_id=item.get("document_id", item["key"]),
                filename=item.get("filename", f"{item['key']}.xlsx"),
                sheet_name=item.get("sheet", "Data"),
                table_id=item.get("table", "Data:1"),
                columns=set(profiles),
                profiles=profiles,
            )
        )
    return sources


def relationships_from_record(record: dict[str, Any]) -> list[SemanticRelationship]:
    return [
        SemanticRelationship(
            id=item["id"],
            left_source_id=item["left_source"],
            right_source_id=item["right_source"],
            left_key_ids=item["left_keys"],
            right_key_ids=item["right_keys"],
            cardinality=item.get("cardinality", "1:N"),
            status="approved",
            left_grain=item.get("left_grain", "one row per left key"),
            right_grain=item.get("right_grain", "many rows per right key"),
            fanout_policy=item.get("fanout_policy", "safe"),
        )
        for item in record.get("relationships", [])
    ]


def _canonical(value: Any) -> Any:
    if isinstance(value, str):
        return _normalize(value)
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    if isinstance(value, dict):
        return {key: _canonical(item) for key, item in value.items()}
    return value


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _actual_capabilities(plan: TextToSQLPlan) -> dict[str, Any]:
    return {
        "intent": plan.intent,
        "select_columns": sorted(_normalize(item) for item in plan.select_columns),
        "distinct": plan.distinct,
        "metrics": sorted(
            (
                item.ad_hoc.operation
                if item.ad_hoc
                else (item.semantic.metric_id if item.semantic else ""),
                _normalize(item.ad_hoc.column)
                if (item.ad_hoc and item.ad_hoc.column)
                else None,
            )
            for item in plan.metrics
        ),
        "group_by": sorted(_normalize(item) for item in plan.group_by),
        "filters": sorted(
            (
                _normalize(item.column),
                item.operator,
                _canonical(item.value),
                _canonical(item.second_value),
            )
            for item in plan.filters
        ),
        "having": sorted(
            (
                _normalize(item.metric_alias),
                item.operator,
                _safe_float(item.value),
                _safe_float(item.second_value),
            )
            for item in plan.having
        ),
        "order_by": [
            (_normalize(item.column), item.direction) for item in plan.order_by
        ],
        "limit": plan.limit,
        "source_keys": sorted(plan.source_keys),
        "combine_sources": plan.combine_sources,
        "joins": [
            (
                item.relationship_id,
                item.join_type,
            )
            for item in plan.joins
        ],
        "computed_fields": sorted(
            (
                _normalize(item.alias),
                item.operation,
                _normalize(item.left_column),
                _normalize(item.right_column),
            )
            for item in plan.computed_fields
        ),
    }


def score_plan(
    plan: TextToSQLPlan | None,
    expected: dict[str, Any],
) -> dict[str, Any]:
    """Score only explicitly annotated capabilities; no hidden prompt bias."""
    if plan is None:
        return {
            "score": 0.0,
            "exact": False,
            "capabilities": {key: 0.0 for key in expected},
        }
    actual = _actual_capabilities(plan)
    capability_scores = {}
    for key, expected_value in expected.items():
        if key not in actual:
            capability_scores[key] = 0.0
            continue
        expected_canonical = _canonical(expected_value)
        actual_value = actual[key]
        if key in {"select_columns", "group_by", "source_keys"}:
            expected_canonical = sorted(expected_canonical)
        if key in {
            "metrics",
            "filters",
            "having",
            "order_by",
            "joins",
            "computed_fields",
        }:
            expected_canonical = [tuple(item) for item in expected_canonical]
        if key in {"metrics", "filters", "having"}:
            expected_canonical = sorted(expected_canonical)
        capability_scores[key] = float(actual_value == expected_canonical)
    score = sum(capability_scores.values()) / max(1, len(capability_scores))
    return {
        "score": score,
        "exact": score == 1.0,
        "capabilities": capability_scores,
    }


def make_planner(mode: PlannerMode) -> Planner:
    def plan(
        query: str,
        columns: list[SchemaColumn],
        sources: list[SpreadsheetSource],
    ) -> TextToSQLPlan | None:
        deterministic = _deterministic_plan(query, columns, sources)
        if mode == "deterministic":
            return deterministic
        if mode == "hybrid" and deterministic is not None:
            return deterministic
        return _plan_query(query, columns, sources=sources)

    return plan


def run_planner_benchmark(
    records: list[dict[str, Any]],
    *,
    mode: PlannerMode = "deterministic",
    planner: Planner | None = None,
    max_consecutive_infrastructure_errors: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    planner = planner or make_planner(mode)
    results = []
    capability_totals: dict[str, list[float]] = {}
    consecutive_infrastructure_errors = 0
    aborted_reason = None
    for record in records:
        columns = schema_from_record(record)
        sources = sources_from_record(record, columns)
        relationships = relationships_from_record(record)
        previous_relationships = {
            relationship.id: GLOBAL_SEMANTIC_REGISTRY.relationships.get(relationship.id)
            for relationship in relationships
        }
        for relationship in relationships:
            GLOBAL_SEMANTIC_REGISTRY.relationships[relationship.id] = relationship
        error = None
        plan = None
        valid = False
        try:
            plan = planner(record["query"], columns, sources)
            if plan is not None:
                validate_text_to_sql_plan(plan, columns, sources)
                valid = True
        except Exception as exc:  # benchmark records failures; it does not hide them
            error = f"{type(exc).__name__}: {exc}"
            infrastructure_error = any(
                marker in error.casefold()
                for marker in (
                    "connection error",
                    "connectionerror",
                    "timed out",
                    "timeout",
                    "rate limit",
                    "authentication",
                    "api key",
                )
            )
            consecutive_infrastructure_errors = (
                consecutive_infrastructure_errors + 1 if infrastructure_error else 0
            )
        else:
            consecutive_infrastructure_errors = 0
        finally:
            for relationship in relationships:
                previous = previous_relationships[relationship.id]
                if previous is None:
                    GLOBAL_SEMANTIC_REGISTRY.relationships.pop(relationship.id, None)
                else:
                    GLOBAL_SEMANTIC_REGISTRY.relationships[relationship.id] = previous
        scored = score_plan(plan if valid else None, record["expected"])
        for capability, value in scored["capabilities"].items():
            capability_totals.setdefault(capability, []).append(value)
        results.append(
            {
                "id": record["id"],
                "language": record.get("language", "unknown"),
                "domain": record.get("domain", "unknown"),
                "score": scored["score"],
                "exact": scored["exact"],
                "valid": valid,
                "error": error,
                "plan": plan.model_dump() if plan is not None else None,
                "capabilities": scored["capabilities"],
            }
        )
        if (
            max_consecutive_infrastructure_errors > 0
            and consecutive_infrastructure_errors
            >= max_consecutive_infrastructure_errors
        ):
            aborted_reason = (
                "infrastructure_unavailable_after_"
                f"{consecutive_infrastructure_errors}_consecutive_errors"
            )
            break
    evaluated_results = [
        item
        for item in results
        if not (
            item["error"]
            and any(
                marker in item["error"].casefold()
                for marker in (
                    "connection error",
                    "connectionerror",
                    "timed out",
                    "timeout",
                    "rate limit",
                    "authentication",
                    "api key",
                )
            )
        )
    ]
    denominator = len(evaluated_results)
    aggregate = {
        "requested_records": len(records),
        "attempted_records": len(results),
        "evaluated_records": denominator,
        "status": "incomplete" if aborted_reason else "complete",
        "aborted_reason": aborted_reason,
        "exact_accuracy": (
            sum(item["exact"] for item in evaluated_results) / denominator
            if denominator
            else None
        ),
        "valid_plan_rate": (
            sum(item["valid"] for item in evaluated_results) / denominator
            if denominator
            else None
        ),
        "mean_capability_score": (
            sum(item["score"] for item in evaluated_results) / denominator
            if denominator
            else None
        ),
        "by_capability": {
            key: (
                sum(
                    item["capabilities"][key]
                    for item in evaluated_results
                    if key in item["capabilities"]
                )
                / sum(key in item["capabilities"] for item in evaluated_results)
            )
            for key in sorted(capability_totals)
            if denominator
            and any(key in item["capabilities"] for item in evaluated_results)
        },
    }
    return results, aggregate
