"""Post-execution semantic and provenance verification."""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from itertools import pairwise
from typing import Any, Callable

from src.rag.retrieval.text_to_sql.models import (
    CompiledQuery,
    SQLFilterPlan,
    SQLHavingPlan,
    TextToSQLPlan,
)
from src.rag.retrieval.text_to_sql.sql_policy import _normalize


def _row_value(row: dict[str, Any], label: str) -> tuple[bool, Any]:
    wanted = _normalize(label)
    for key, value in row.items():
        if _normalize(str(key)) == wanted:
            return True, value
    return False, None


def _optional_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return parsed if parsed.is_finite() else None


def _compare(left: Any, operator: str, right: Any, second: Any = None) -> bool:
    left_number = _optional_decimal(left)
    right_number = _optional_decimal(right)
    second_number = _optional_decimal(second)
    if left_number is not None and right_number is not None:
        lhs: Any = left_number
        rhs: Any = right_number
        upper: Any = second_number
    else:
        lhs = _normalize(str(left or ""))
        rhs = _normalize(str(right or ""))
        upper = _normalize(str(second or "")) if second is not None else None
    operations: dict[str, Callable[[], bool]] = {
        "eq": lambda: lhs == rhs,
        "neq": lambda: lhs != rhs,
        "gt": lambda: lhs > rhs,
        "gte": lambda: lhs >= rhs,
        "lt": lambda: lhs < rhs,
        "lte": lambda: lhs <= rhs,
        "between": lambda: upper is not None and rhs <= lhs <= upper,
        "contains": lambda: rhs in lhs,
        "not_contains": lambda: rhs not in lhs,
        "starts_with": lambda: lhs.startswith(rhs),
        "ends_with": lambda: lhs.endswith(rhs),
    }
    operation = operations.get(operator)
    try:
        return operation() if operation else True
    except (TypeError, ValueError):
        return False


def _filter_matches(value: Any, filter_plan: SQLFilterPlan) -> bool:
    if filter_plan.operator == "is_null":
        return value is None
    if filter_plan.operator in {"not_null", "is_not_null"}:
        return value is not None
    if filter_plan.operator in {"in", "not_in"}:
        matched = any(_compare(value, "eq", item) for item in filter_plan.values)
        return matched if filter_plan.operator == "in" else not matched
    return _compare(
        value,
        filter_plan.operator,
        filter_plan.value,
        filter_plan.second_value,
    )


def _having_matches(value: Any, having: SQLHavingPlan) -> bool:
    if _optional_decimal(value) is None:
        return False
    return _compare(value, having.operator, having.value, having.second_value)


def _verify_order(rows: list[dict[str, Any]], column: str, direction: str) -> bool:
    values = []
    for row in rows:
        found, value = _row_value(row, column)
        if not found:
            return True  # A compiler alias can hide a non-projected physical key.
        if value is not None:
            values.append(value)
    if len(values) < 2:
        return True
    for left, right in pairwise(values):
        left_number = _optional_decimal(left)
        right_number = _optional_decimal(right)
        try:
            if left_number is not None and right_number is not None:
                comparison = (left_number > right_number) - (left_number < right_number)
            else:
                normalized_left = _normalize(str(left))
                normalized_right = _normalize(str(right))
                comparison = (normalized_left > normalized_right) - (
                    normalized_left < normalized_right
                )
        except (TypeError, ValueError):
            return False
        if direction == "asc" and comparison > 0:
            return False
        if direction == "desc" and comparison < 0:
            return False
    return True


def verify_execution_results(
    plan: TextToSQLPlan,
    compiled: CompiledQuery,
    rows: list[dict[str, Any]],
    citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate result semantics that are independently observable post execution."""

    reasons: list[str] = []
    warnings: list[str] = []
    checks: dict[str, bool] = {}
    citations = citations or []

    checks["row_limit"] = len(rows) <= compiled.requested_limit
    if not checks["row_limit"]:
        reasons.append("Result row count exceeded requested limit")

    scalar_aggregate = bool(plan.metrics and not plan.group_by)
    checks["scalar_cardinality"] = not scalar_aggregate or len(rows) == 1
    if not checks["scalar_cardinality"]:
        reasons.append("Scalar aggregate must return exactly one row")

    expected_labels = set(compiled.select_aliases)
    checks["expected_outputs"] = True
    checks["consistent_row_schema"] = True
    if rows:
        first_labels = {_normalize(str(key)) for key in rows[0]}
        for expected in expected_labels:
            if _normalize(expected) not in first_labels:
                checks["expected_outputs"] = False
                reasons.append(f"Result is missing expected output: {expected}")
        if any(
            {_normalize(str(key)) for key in row} != first_labels for row in rows[1:]
        ):
            checks["consistent_row_schema"] = False
            reasons.append("Result rows do not share one consistent output schema")

    checks["distinct"] = True
    if plan.distinct:
        fingerprints = [
            tuple(sorted((str(key), repr(value)) for key, value in row.items()))
            for row in rows
        ]
        if len(fingerprints) != len(set(fingerprints)):
            checks["distinct"] = False
            reasons.append("DISTINCT plan returned duplicate output rows")

    checks["metric_types"] = True
    for metric in plan.metrics:
        operation = metric.ad_hoc.operation if metric.ad_hoc else "semantic"
        for row in rows:
            found, value = _row_value(row, metric.alias)
            if not found:
                continue
            if (
                value is None
                and operation not in {"count", "count_distinct"}
                and compiled.matched_source_rows == 0
            ):
                # Oracle correctly returns NULL for SUM/AVG/MIN/MAX over an
                # empty input set.  COUNT remains numeric zero and is checked.
                continue
            numeric = _optional_decimal(value)
            if numeric is None:
                checks["metric_types"] = False
                reasons.append(
                    f"Metric {metric.alias} returned a non-finite numeric value"
                )
                break
            if operation in {"count", "count_distinct"} and (
                numeric < 0 or numeric != numeric.to_integral_value()
            ):
                checks["metric_types"] = False
                reasons.append(
                    f"Count metric {metric.alias} must be a non-negative integer"
                )
                break

    checks["computed_field_types"] = True
    for computed in plan.computed_fields:
        for row in rows:
            found, value = _row_value(row, computed.alias)
            if found and value is not None and _optional_decimal(value) is None:
                checks["computed_field_types"] = False
                reasons.append(f"Computed field {computed.alias} is not numeric")
                break

    checks["visible_filters"] = True
    if not plan.metrics:
        for filter_plan in plan.filters:
            for row in rows:
                found, value = _row_value(row, filter_plan.column)
                if found and not _filter_matches(value, filter_plan):
                    checks["visible_filters"] = False
                    reasons.append(
                        f"Returned row violates visible filter on {filter_plan.column}"
                    )
                    break

    checks["having"] = True
    for having in plan.having:
        for row in rows:
            found, value = _row_value(row, having.metric_alias)
            if found and not _having_matches(value, having):
                checks["having"] = False
                reasons.append(
                    f"Returned aggregate violates HAVING on {having.metric_alias}"
                )
                break

    checks["ordering"] = all(
        _verify_order(rows, order.column, order.direction) for order in plan.order_by
    )
    if not checks["ordering"]:
        reasons.append("Result rows violate the requested ordering")

    checks["truncation"] = True
    if compiled.result_truncated and (
        compiled.total_result_rows is None or compiled.total_result_rows <= len(rows)
    ):
        checks["truncation"] = False
        reasons.append("Truncation metadata is inconsistent with visible rows")
    if not compiled.result_truncated and compiled.total_result_rows not in {
        None,
        len(rows),
    }:
        checks["truncation"] = False
        reasons.append("Non-truncated result has inconsistent total row metadata")

    checks["count_provenance"] = True
    if (
        scalar_aggregate
        and len(plan.metrics) == 1
        and plan.metrics[0].ad_hoc
        and plan.metrics[0].ad_hoc.operation == "count"
        and not plan.having
        and not plan.joins
        and compiled.provenance_count_sql
        and rows
    ):
        found, value = _row_value(rows[0], plan.metrics[0].alias)
        numeric = _optional_decimal(value) if found else None
        if numeric is None or numeric != Decimal(compiled.matched_source_rows):
            checks["count_provenance"] = False
            reasons.append(
                "COUNT result does not match independently counted source rows"
            )

    checks["provenance"] = True
    if rows and compiled.matched_source_rows > 0:
        valid_citations = [item for item in citations if item.get("document_id")]
        if not valid_citations:
            checks["provenance"] = False
            reasons.append(
                "Non-empty result has no valid row-level provenance citation"
            )

    if not rows:
        warnings.append("Query executed successfully but returned no rows")
    empty_scalar_aggregate = bool(
        scalar_aggregate
        and compiled.matched_source_rows == 0
        and rows
        and all(value is None for row in rows for value in row.values())
    )
    if empty_scalar_aggregate:
        warnings.append("Aggregate input set was empty")
    if any(
        isinstance(value, float) and (math.isnan(value) or math.isinf(value))
        for row in rows
        for value in row.values()
    ):
        reasons.append("Result contains a non-finite floating-point value")
        checks["finite_values"] = False
    else:
        checks["finite_values"] = True

    valid = not reasons
    return {
        "verified": valid,
        "status": (
            "verified"
            if valid and rows and not empty_scalar_aggregate
            else "empty_result"
            if valid
            else "invalid_result"
        ),
        "result_count": len(rows),
        "is_truncated": compiled.result_truncated,
        "join_cardinality": compiled.join_cardinality,
        "checks": checks,
        "reasons": reasons,
        "warnings": warnings,
    }


__all__ = ["verify_execution_results"]
