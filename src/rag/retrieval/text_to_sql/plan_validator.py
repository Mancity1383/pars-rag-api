"""Deterministic semantic and safety validation for query plans."""

from __future__ import annotations

from typing import Any

from src.config.index import appConfig
from src.rag.retrieval.semantic_layer import GLOBAL_SEMANTIC_REGISTRY
from src.rag.retrieval.text_to_sql.models import (
    SchemaColumn,
    SpreadsheetSource,
    TextToSQLClarificationError,
    TextToSQLPlan,
    TextToSQLValidationError,
)
from src.rag.retrieval.text_to_sql.sql_policy import _normalize


def _edit_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + int(left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def _canonical_sample_value(value: Any, column: SchemaColumn) -> Any:
    """Resolve a near-exact categorical value only with a complete dictionary."""

    if not isinstance(value, str) or column.is_numeric or column.is_date:
        return value
    samples = [str(sample) for sample in column.samples if str(sample).strip()]
    normalized_samples = {_normalize(sample): sample for sample in samples}
    normalized_value = _normalize(value)
    if normalized_value in normalized_samples:
        return normalized_samples[normalized_value]
    if (
        len(normalized_value) < 4
        or column.distinct_count <= 0
        or len(normalized_samples) < column.distinct_count
    ):
        return value

    maximum_distance = 1 if len(normalized_value) < 8 else 2
    candidates = [
        (distance, sample)
        for normalized_sample, sample in normalized_samples.items()
        if abs(len(normalized_sample) - len(normalized_value)) <= maximum_distance
        and (distance := _edit_distance(normalized_value, normalized_sample))
        <= maximum_distance
    ]
    candidates.sort(key=lambda item: (item[0], _normalize(item[1])))
    if not candidates:
        return value
    best_distance = candidates[0][0]
    if sum(distance == best_distance for distance, _sample in candidates) != 1:
        return value
    return candidates[0][1]


def canonicalize_plan_filter_values(
    plan: TextToSQLPlan,
    columns: list[SchemaColumn],
) -> tuple[TextToSQLPlan, list[dict[str, Any]]]:
    """Canonicalize safe categorical literals without changing user intent."""

    by_name = {column.name: column for column in columns}
    by_normalized = {column.normalized: column for column in columns}
    canonical = plan.model_copy(deep=True)
    resolutions: list[dict[str, Any]] = []
    filters = [*canonical.filters]
    for group in canonical.filter_groups:
        filters.extend(group.filters)
    for item in filters:
        if item.operator not in {"eq", "neq", "in", "not_in"}:
            continue
        column = by_name.get(item.column) or by_normalized.get(_normalize(item.column))
        if column is None:
            continue
        if item.operator in {"in", "not_in"}:
            original_values = list(item.values)
            item.values = [
                _canonical_sample_value(value, column) for value in original_values
            ]
            pairs = zip(original_values, item.values, strict=True)
        else:
            original = item.value
            item.value = _canonical_sample_value(original, column)
            pairs = [(original, item.value)]
        for original, resolved in pairs:
            if original != resolved:
                resolutions.append(
                    {
                        "column": column.normalized,
                        "original": original,
                        "resolved": resolved,
                    }
                )
    return canonical, resolutions


def _all_referenced_columns(plan: TextToSQLPlan) -> set[str]:
    referenced = set(plan.select_columns) | set(plan.group_by)
    referenced.update(item.column for item in plan.filters)
    for group in plan.filter_groups:
        referenced.update(item.column for item in group.filters)
    for computed in plan.computed_fields:
        referenced.add(computed.left_column)
        referenced.add(computed.right_column)
    for metric in plan.metrics:
        if metric.ad_hoc and metric.ad_hoc.column:
            referenced.add(metric.ad_hoc.column)
    for order in plan.order_by:
        referenced.add(order.column)
    return referenced


def validate_text_to_sql_plan(
    plan: TextToSQLPlan,
    columns: list[SchemaColumn],
    sources: list[SpreadsheetSource] | None = None,
    previous_plan: TextToSQLPlan | None = None,
) -> None:
    """Reject invalid, ambiguous, or policy-violating plans before compilation."""
    if previous_plan is not None:
        if plan.intent != previous_plan.intent:
            raise TextToSQLValidationError(
                "Repair cannot change query intent",
                error_code="IMMUTABLE_INTENT_MODIFIED",
            )
        if plan.source_keys != previous_plan.source_keys:
            raise TextToSQLValidationError(
                "Repair cannot change source scope",
                error_code="IMMUTABLE_SOURCES_MODIFIED",
            )
        if [j.relationship_id for j in plan.joins] != [
            j.relationship_id for j in previous_plan.joins
        ]:
            raise TextToSQLValidationError(
                "Repair cannot change join relationships",
                error_code="IMMUTABLE_JOINS_MODIFIED",
            )

    min_confidence = float(appConfig.get("text_to_sql_min_confidence", 0.3))
    if plan.confidence < min_confidence:
        raise TextToSQLValidationError(
            "Planner confidence is below the configured threshold",
            error_code="LOW_CONFIDENCE",
            retryable=False,
        )
    if not columns:
        raise TextToSQLValidationError(
            "Spreadsheet schema is empty",
            error_code="EMPTY_SCHEMA",
            retryable=False,
        )

    by_name = {column.name: column for column in columns}
    by_normalized = {column.normalized: column for column in columns}
    output_aliases = [metric.alias for metric in plan.metrics] + [
        computed.alias for computed in plan.computed_fields
    ]
    normalized_aliases = [_normalize(alias) for alias in output_aliases]
    if len(normalized_aliases) != len(set(normalized_aliases)):
        raise TextToSQLValidationError(
            "Metric and computed-field aliases must be unique",
            error_code="DUPLICATE_OUTPUT_ALIAS",
        )
    physical_names = set(by_normalized) | {_normalize(name) for name in by_name}
    collisions = set(normalized_aliases) & physical_names
    if collisions:
        raise TextToSQLValidationError(
            "Output aliases conflict with physical columns: "
            + ", ".join(sorted(collisions)),
            error_code="OUTPUT_ALIAS_COLUMN_CONFLICT",
        )
    aliases = set(output_aliases)

    # Resolve every referenced physical column; order-by may reference output aliases.
    norm_alias_set = set(normalized_aliases)
    for reference in _all_referenced_columns(plan):
        if reference in aliases or _normalize(reference) in norm_alias_set:
            continue
        if reference not in by_name and _normalize(reference) not in by_normalized:
            raise TextToSQLValidationError(
                f"Unknown column: {reference}",
                error_code="UNKNOWN_COLUMN",
            )

    if plan.metrics and plan.select_columns:
        raise TextToSQLValidationError(
            "Aggregate plans must use group_by instead of select_columns",
            error_code="AGGREGATE_SELECT_CONFLICT",
        )
    if plan.metrics and plan.distinct:
        raise TextToSQLValidationError(
            "distinct cannot be combined with aggregate metrics",
            error_code="INVALID_DISTINCT_COMBINATION",
        )
    if plan.distinct and not plan.select_columns:
        raise TextToSQLValidationError(
            "distinct requires select_columns",
            error_code="DISTINCT_REQUIRES_COLUMNS",
        )
    if plan.group_by and not plan.metrics:
        raise TextToSQLValidationError(
            "group_by requires metrics",
            error_code="GROUP_BY_WITHOUT_METRICS",
        )
    if plan.having and not plan.metrics:
        raise TextToSQLValidationError(
            "having requires metrics",
            error_code="HAVING_WITHOUT_METRICS",
        )

    metric_aliases = {metric.alias for metric in plan.metrics}
    normalized_metric_aliases = {_normalize(metric.alias) for metric in plan.metrics}
    for having in plan.having:
        if (
            having.metric_alias not in metric_aliases
            and _normalize(having.metric_alias) not in normalized_metric_aliases
        ):
            raise TextToSQLValidationError(
                f"Unknown HAVING metric alias: {having.metric_alias}",
                error_code="UNKNOWN_HAVING_METRIC",
            )

    for metric in plan.metrics:
        if metric.ad_hoc:
            operation = metric.ad_hoc.operation
            column_name = metric.ad_hoc.column
            if column_name and operation in {"sum", "avg", "min", "max"}:
                column = by_name.get(column_name) or by_normalized.get(
                    _normalize(column_name)
                )
                if column is None or not column.is_numeric:
                    raise TextToSQLValidationError(
                        f"{operation} requires a numeric column: {column_name}",
                        error_code="INVALID_METRIC_COLUMN",
                    )
        else:
            semantic = GLOBAL_SEMANTIC_REGISTRY.get_metric(metric.semantic.metric_id)
            if semantic is None:
                raise TextToSQLValidationError(
                    f"Unknown semantic metric: {metric.semantic.metric_id}",
                    error_code="UNKNOWN_SEMANTIC_METRIC",
                )

    for computed in plan.computed_fields:
        for column_name in (computed.left_column, computed.right_column):
            column = by_name.get(column_name) or by_normalized.get(
                _normalize(column_name)
            )
            if column is None or not column.is_numeric:
                raise TextToSQLValidationError(
                    f"Computed field requires numeric column: {column_name}",
                    error_code="COMPUTED_FIELD_NON_NUMERIC",
                )

    if len(plan.source_keys) != len(set(plan.source_keys)):
        raise TextToSQLValidationError(
            "Duplicate source keys are forbidden",
            error_code="DUPLICATE_SOURCE_KEYS",
        )
    if plan.source_keys and plan.combine_sources:
        raise TextToSQLValidationError(
            "source_keys and combine_sources are mutually exclusive",
            error_code="SOURCE_SCOPE_CONFLICT",
        )
    if plan.joins and (plan.source_keys or plan.combine_sources):
        raise TextToSQLValidationError(
            "Join relationship defines its source scopes",
            error_code="JOIN_SOURCE_CONFLICT",
        )
    if plan.joins and not plan.metrics:
        raise TextToSQLValidationError(
            "Joined queries currently require aggregate output",
            error_code="JOIN_REQUIRES_AGGREGATE",
        )

    sources = sources or []
    source_by_key = {source.key: source for source in sources}
    unknown_sources = set(plan.source_keys) - set(source_by_key)
    if unknown_sources:
        raise TextToSQLValidationError(
            "Unknown source keys: " + ", ".join(sorted(unknown_sources)),
            error_code="UNKNOWN_SOURCE_KEYS",
        )

    if plan.source_keys:
        selected = [source_by_key[key] for key in plan.source_keys]
        allowed_normalized = set().union(*(source.columns for source in selected))
        for reference in _all_referenced_columns(plan):
            if reference in aliases or _normalize(reference) in norm_alias_set:
                continue
            column = by_name.get(reference) or by_normalized.get(_normalize(reference))
            if column and column.normalized not in allowed_normalized:
                raise TextToSQLValidationError(
                    f"Column is not available in selected source scope: {reference}",
                    error_code="COLUMN_MISSING_FROM_SOURCE",
                )
    elif len(sources) > 1 and not plan.combine_sources and not plan.joins:
        raise TextToSQLClarificationError(
            "Multiple spreadsheet sources match this request. Specify one source or explicitly combine them.",
            choices=[source.key for source in sources],
            reason="ambiguous_sources",
        )

    if plan.joins:
        join = plan.joins[0]
        relationship = GLOBAL_SEMANTIC_REGISTRY.get_relationship(join.relationship_id)
        if relationship is None:
            raise TextToSQLValidationError(
                f"Unknown relationship: {join.relationship_id}",
                error_code="UNKNOWN_RELATIONSHIP",
            )
        if str(getattr(relationship, "status", "approved")) not in {
            "approved",
            "RelationshipStatus.APPROVED",
        }:
            raise TextToSQLValidationError(
                "Only approved relationships may be executed",
                error_code="UNAPPROVED_RELATIONSHIP",
                retryable=False,
            )
        if (
            relationship.left_source_id not in source_by_key
            or relationship.right_source_id not in source_by_key
        ):
            raise TextToSQLValidationError(
                "Relationship sources are not present in the current project",
                error_code="RELATIONSHIP_OUT_OF_SCOPE",
                retryable=False,
            )
        if relationship.cardinality == "N:N" or str(
            getattr(relationship, "fanout_policy", "")
        ) in {
            "FanoutPolicy.FORBIDDEN",
            "forbidden",
        }:
            raise TextToSQLClarificationError(
                "Many-to-many or forbidden-fanout joins require an explicit modeled aggregation strategy.",
                choices=[join.relationship_id],
                reason="many_to_many_join",
            )

        left = source_by_key[relationship.left_source_id]
        right = source_by_key[relationship.right_source_id]
        left_non_keys = left.columns - set(relationship.left_key_ids)
        right_non_keys = right.columns - set(relationship.right_key_ids)
        collisions = left_non_keys & right_non_keys
        referenced_normalized = {
            (
                by_name.get(reference) or by_normalized.get(_normalize(reference))
            ).normalized
            for reference in _all_referenced_columns(plan)
            if reference not in aliases
            and (by_name.get(reference) or by_normalized.get(_normalize(reference)))
            is not None
        }
        ambiguous = collisions & referenced_normalized
        if ambiguous:
            raise TextToSQLClarificationError(
                "Joined query references columns present in both sources: "
                + ", ".join(sorted(ambiguous)),
                choices=[left.key, right.key],
                reason="column_collision",
            )
