"""Composable build phases for the Oracle Text-to-SQL compiler."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import InvalidOperation
from typing import Any

from src.rag.retrieval.semantic_layer import GLOBAL_SEMANTIC_REGISTRY
from src.rag.retrieval.text_to_sql.compiler_primitives import (
    _build_pivot_cte,
    _FieldRef,
    _prefixed_refs,
    _resolve_field,
    _typed_target,
    _typed_value,
)
from src.rag.retrieval.text_to_sql.models import (
    SchemaColumn,
    SpreadsheetSource,
    TextToSQLClarificationError,
    TextToSQLCompilationError,
    TextToSQLPlan,
)
from src.rag.retrieval.text_to_sql.sql_policy import _decimal, _normalize


@dataclass(frozen=True)
class SourceBuild:
    ctes: list[str]
    base_relation: str
    field_refs: dict[str, _FieldRef]
    metadata_columns: list[str]
    join_cardinality: str | None


@dataclass(frozen=True)
class SelectionBuild:
    select_parts: list[str]
    group_by_parts: list[str]
    group_output_by_name: dict[str, str]
    metric_expression_by_alias: dict[str, str]
    order_alias_by_name: dict[str, str]
    output_labels: dict[str, str]
    select_aliases: list[str]


def build_source_relation(
    project_id: str,
    plan: TextToSQLPlan,
    schema: list[SchemaColumn],
    sources: list[SpreadsheetSource],
    binds: dict[str, Any],
) -> SourceBuild:
    """Build either the scoped single-source pivot or one modeled join."""

    ctes: list[str] = []
    source_by_key = {source.key: source for source in sources}
    metadata_columns = [
        "q.document_id",
        "q.filename",
        "q.sheet_name",
        "q.table_id",
        "q.row_number",
    ]
    join_cardinality: str | None = None

    if not plan.joins:
        # ``sources`` is already the authorized catalog universe.  An empty
        # source_keys list means all sources in that universe, not every
        # spreadsheet row in the project.
        scoped_sources = (
            [source_by_key[key] for key in plan.source_keys if key in source_by_key]
            if plan.source_keys
            else list(sources)
        )
        pivot_cte, local_refs, _ = _build_pivot_cte(
            cte_name="p",
            columns=schema,
            binds=binds,
            project_id=project_id,
            sources=scoped_sources,
            source_bind_start=0,
            column_bind_prefix="base",
        )
        return SourceBuild(
            ctes=[pivot_cte],
            base_relation="p",
            field_refs=_prefixed_refs(local_refs, "q", ""),
            metadata_columns=metadata_columns,
            join_cardinality=None,
        )

    join_plan = plan.joins[0]
    relationship = GLOBAL_SEMANTIC_REGISTRY.get_relationship(join_plan.relationship_id)
    if relationship is None:
        raise TextToSQLCompilationError(
            f"Relationship not found: {join_plan.relationship_id}",
            error_code="UNKNOWN_RELATIONSHIP",
        )
    if relationship.cardinality == "N:N":
        raise TextToSQLClarificationError(
            "Many-to-many joins require an explicit modeled strategy",
            choices=[join_plan.relationship_id],
            reason="many_to_many_join",
        )

    left_source = source_by_key.get(relationship.left_source_id)
    right_source = source_by_key.get(relationship.right_source_id)
    if left_source is None or right_source is None:
        raise TextToSQLCompilationError(
            "Relationship sources are outside the current project",
            error_code="RELATIONSHIP_OUT_OF_SCOPE",
            retryable=False,
        )

    left_columns = list(left_source.profiles.values()) or [
        column for column in schema if column.normalized in left_source.columns
    ]
    right_columns = list(right_source.profiles.values()) or [
        column for column in schema if column.normalized in right_source.columns
    ]
    left_cte, left_local_refs, source_index = _build_pivot_cte(
        cte_name="left_p",
        columns=left_columns,
        binds=binds,
        project_id=project_id,
        sources=[left_source],
        source_bind_start=0,
        column_bind_prefix="left",
    )
    right_cte, right_local_refs, _ = _build_pivot_cte(
        cte_name="right_p",
        columns=right_columns,
        binds=binds,
        project_id=project_id,
        sources=[right_source],
        source_bind_start=source_index,
        column_bind_prefix="right",
    )
    ctes.extend([left_cte, right_cte])

    join_clauses: list[str] = []
    for left_key, right_key in zip(
        relationship.left_key_ids,
        relationship.right_key_ids,
        strict=True,
    ):
        left_ref = _resolve_field(left_key, left_local_refs)
        right_ref = _resolve_field(right_key, right_local_refs)
        join_clauses.append(
            f"l.{left_ref.normalized} = r.{right_ref.normalized} "
            f"AND l.{left_ref.normalized} IS NOT NULL "
            f"AND r.{right_ref.normalized} IS NOT NULL"
        )
    if not join_clauses:
        raise TextToSQLCompilationError(
            "Relationship does not define join keys",
            error_code="EMPTY_JOIN_KEYS",
        )

    joined_select = [
        "l.row_id AS row_id",
        "l.document_id AS document_id",
        "l.filename AS filename",
        "l.sheet_name AS sheet_name",
        "l.table_id AS table_id",
        "l.row_number AS row_number",
        "r.document_id AS right_document_id",
        "r.filename AS right_filename",
        "r.sheet_name AS right_sheet_name",
        "r.table_id AS right_table_id",
        "r.row_number AS right_row_number",
    ]
    for ref in {item.raw: item for item in left_local_refs.values()}.values():
        for suffix in ("raw", "normalized", "number", "date"):
            name = getattr(ref, suffix)
            joined_select.append(f"l.{name} AS l_{name}")
    for ref in {item.raw: item for item in right_local_refs.values()}.values():
        for suffix in ("raw", "normalized", "number", "date"):
            name = getattr(ref, suffix)
            joined_select.append(f"r.{name} AS r_{name}")

    join_keyword = "LEFT JOIN" if join_plan.join_type == "left" else "JOIN"
    ctes.append(
        "joined AS (SELECT "
        + ", ".join(joined_select)
        + f" FROM left_p l {join_keyword} right_p r ON "
        + " AND ".join(f"({clause})" for clause in join_clauses)
        + ")"
    )
    left_refs = _prefixed_refs(left_local_refs, "q", "l_")
    right_refs = _prefixed_refs(right_local_refs, "q", "r_")
    field_refs = dict(left_refs)
    left_normalized = {ref.column.normalized for ref in left_local_refs.values()}
    for key, ref in right_refs.items():
        if ref.column.normalized not in left_normalized:
            field_refs[key] = ref

    metadata_columns.extend(
        [
            "q.right_document_id",
            "q.right_filename",
            "q.right_sheet_name",
            "q.right_table_id",
            "q.right_row_number",
        ]
    )
    join_cardinality = {
        "1:1": "one-to-one",
        "1:N": "one-to-many",
        "N:1": "many-to-one",
    }.get(relationship.cardinality, relationship.cardinality)
    return SourceBuild(
        ctes=ctes,
        base_relation="joined",
        field_refs=field_refs,
        metadata_columns=metadata_columns,
        join_cardinality=join_cardinality,
    )


def build_computed_fields(
    plan: TextToSQLPlan,
    field_refs: dict[str, _FieldRef],
) -> tuple[list[str], dict[str, str]]:
    parts: list[str] = []
    refs: dict[str, str] = {}
    for index, computed in enumerate(plan.computed_fields):
        left = _resolve_field(computed.left_column, field_refs).number
        right = _resolve_field(computed.right_column, field_refs).number
        operation = computed.operation
        expressions = {
            "absolute_difference": f"ABS({left} - {right})",
            "difference": f"({left} - {right})",
            "subtract": f"({left} - {right})",
            "addition": f"({left} + {right})",
            "add": f"({left} + {right})",
            "ratio": f"CASE WHEN {right} = 0 THEN NULL ELSE {left} / {right} END",
            "divide": f"CASE WHEN {right} = 0 THEN NULL ELSE {left} / {right} END",
            "percentage_change": (
                f"CASE WHEN {right} = 0 THEN NULL "
                f"ELSE (({left} - {right}) / {right}) * 100 END"
            ),
            "percent_change": (
                f"CASE WHEN {right} = 0 THEN NULL "
                f"ELSE (({left} - {right}) / {right}) * 100 END"
            ),
            "multiply": f"({left} * {right})",
        }
        if operation not in expressions:
            raise TextToSQLCompilationError(
                f"Unsupported computed operation: {operation}",
                error_code="UNSUPPORTED_COMPUTED_OPERATION",
            )
        alias = f"calc_{index}"
        parts.append(f"{expressions[operation]} AS {alias}")
        refs[computed.alias] = f"q.{alias}"
    return parts, refs


class FilterCompiler:
    def __init__(
        self,
        field_refs: dict[str, _FieldRef],
        binds: dict[str, Any],
        computed_refs: dict[str, str] | None = None,
    ):
        self.field_refs = field_refs
        self.binds = binds
        self.computed_refs = computed_refs or {}
        self.normalized_computed_refs = {
            _normalize(name): expression
            for name, expression in self.computed_refs.items()
        }
        self.index = 0

    def compile(self, filter_plan: Any) -> str:
        computed_target = self.computed_refs.get(
            filter_plan.column
        ) or self.normalized_computed_refs.get(_normalize(filter_plan.column))
        field = None
        if computed_target is not None:
            target = computed_target
            coerce = _decimal
        else:
            field = _resolve_field(filter_plan.column, self.field_refs)
            target = _typed_target(field)

            def coerce(value: Any) -> Any:
                return _typed_value(field, value)
        operator = (
            "not_null"
            if filter_plan.operator == "is_not_null"
            else filter_plan.operator
        )
        bind_base = f"filter_{self.index}"
        self.index += 1
        if operator == "is_null":
            return f"{target} IS NULL"
        if operator == "not_null":
            return f"{target} IS NOT NULL"
        try:
            if operator in {"in", "not_in"}:
                placeholders = []
                for index, value in enumerate(filter_plan.values):
                    name = f"{bind_base}_{index}"
                    self.binds[name] = coerce(value)
                    placeholders.append(f":{name}")
                keyword = "IN" if operator == "in" else "NOT IN"
                return f"{target} {keyword} ({', '.join(placeholders)})"
            if operator == "between":
                low, high = f"{bind_base}_low", f"{bind_base}_high"
                self.binds[low] = coerce(filter_plan.value)
                self.binds[high] = coerce(filter_plan.second_value)
                return f"{target} BETWEEN :{low} AND :{high}"
            self.binds[bind_base] = coerce(filter_plan.value)
        except (ValueError, InvalidOperation) as exc:
            raise TextToSQLCompilationError(
                f"Invalid filter value for column '{filter_plan.column}': {exc}",
                error_code="INVALID_FILTER_VALUE",
                retryable=True,
            ) from exc
        comparison = {
            "eq": "=",
            "neq": "<>",
            "gt": ">",
            "gte": ">=",
            "lt": "<",
            "lte": "<=",
        }
        if operator in comparison:
            return f"{target} {comparison[operator]} :{bind_base}"
        expressions = {
            "contains": f"INSTR({target}, :{bind_base}) > 0",
            "not_contains": f"INSTR({target}, :{bind_base}) = 0",
            "starts_with": f"INSTR({target}, :{bind_base}) = 1",
            "ends_with": f"SUBSTR({target}, -LENGTH(:{bind_base})) = :{bind_base}",
        }
        if operator in expressions:
            return expressions[operator]
        raise TextToSQLCompilationError(
            f"Unsupported filter operator: {operator}",
            error_code="UNSUPPORTED_FILTER_OPERATOR",
        )

    def build_where(self, plan: TextToSQLPlan) -> str:
        clauses = [self.compile(item) for item in plan.filters]
        for group in plan.filter_groups:
            grouped = [self.compile(item) for item in group.filters]
            joiner = " AND " if group.logic == "and" else " OR "
            clauses.append("(" + joiner.join(grouped) + ")")
        if not clauses:
            return ""
        joiner = " AND " if plan.filter_logic == "and" else " OR "
        return " WHERE " + joiner.join(clauses)


def build_selection(
    plan: TextToSQLPlan,
    schema: list[SchemaColumn],
    field_refs: dict[str, _FieldRef],
    computed_refs: dict[str, str],
) -> SelectionBuild:
    output_labels: dict[str, str] = {}
    select_parts: list[str] = []
    group_by_parts: list[str] = []
    group_output_by_name: dict[str, str] = {}
    metric_expression_by_alias: dict[str, str] = {}
    order_alias_by_name: dict[str, str] = {}
    select_aliases: list[str] = []
    normalized_computed_refs = {
        _normalize(name): expression for name, expression in computed_refs.items()
    }

    for index, name in enumerate(plan.group_by):
        expression = _typed_target(_resolve_field(name, field_refs))
        alias = f"group_{index}"
        select_parts.append(f"{expression} AS {alias}")
        group_by_parts.append(expression)
        group_output_by_name[name] = alias
        order_alias_by_name[name] = alias
        output_labels[alias.upper()] = name
        select_aliases.append(name)

    for index, name in enumerate(plan.select_columns):
        alias = f"field_{index}"
        expression = computed_refs.get(name) or normalized_computed_refs.get(
            _normalize(name)
        )
        if expression is None:
            expression = _resolve_field(name, field_refs).raw
        select_parts.append(f"{expression} AS {alias}")
        order_alias_by_name[name] = alias
        output_labels[alias.upper()] = name
        select_aliases.append(name)

    for index, metric in enumerate(plan.metrics):
        alias = f"metric_{index}"
        label = metric.alias
        if metric.ad_hoc:
            operation = metric.ad_hoc.operation
            if operation == "count":
                expression = "COUNT(*)"
            else:
                field = _resolve_field(metric.ad_hoc.column, field_refs)
                if operation == "count_distinct":
                    expression = f"COUNT(DISTINCT {_typed_target(field)})"
                elif operation in {"sum", "avg", "min", "max"}:
                    expression = f"{operation.upper()}({field.number})"
                else:
                    raise TextToSQLCompilationError(
                        f"Unsupported metric operation: {operation}",
                        error_code="UNSUPPORTED_METRIC_OPERATION",
                    )
        else:
            semantic = GLOBAL_SEMANTIC_REGISTRY.get_metric(metric.semantic.metric_id)
            if semantic is None:
                raise TextToSQLCompilationError(
                    f"Unknown semantic metric: {metric.semantic.metric_id}",
                    error_code="UNKNOWN_SEMANTIC_METRIC",
                )
            field = _resolve_field(semantic.column_id, field_refs)
            operation = str(
                semantic.aggregate.value
                if hasattr(semantic.aggregate, "value")
                else semantic.aggregate
            )
            expression = (
                "COUNT(*)"
                if operation == "count"
                else f"COUNT(DISTINCT {_typed_target(field)})"
                if operation == "count_distinct"
                else f"{operation.upper()}({field.number})"
            )
        select_parts.append(f"{expression} AS {alias}")
        metric_expression_by_alias[label] = expression
        order_alias_by_name[label] = alias
        output_labels[alias.upper()] = label
        select_aliases.append(label)

    if not plan.metrics:
        selected_names = {_normalize(name) for name in plan.select_columns}
        for index, computed in enumerate(plan.computed_fields):
            if _normalize(computed.alias) in selected_names:
                continue
            alias = f"computed_{index}"
            expression = computed_refs[computed.alias]
            select_parts.append(f"{expression} AS {alias}")
            order_alias_by_name[computed.alias] = alias
            output_labels[alias.upper()] = computed.alias
            select_aliases.append(computed.alias)

    if not select_parts:
        for index, column in enumerate(schema):
            alias = f"field_{index}"
            select_parts.append(
                f"{_resolve_field(column.name, field_refs).raw} AS {alias}"
            )
            output_labels[alias.upper()] = column.name
            select_aliases.append(column.name)
            order_alias_by_name[column.name] = alias
    return SelectionBuild(
        select_parts,
        group_by_parts,
        group_output_by_name,
        metric_expression_by_alias,
        order_alias_by_name,
        output_labels,
        select_aliases,
    )


def apply_having(
    core_sql: str,
    plan: TextToSQLPlan,
    metric_expressions: dict[str, str],
    binds: dict[str, Any],
) -> str:
    clauses = []
    symbols = {"eq": "=", "neq": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
    normalized_metrics = {_normalize(k): v for k, v in metric_expressions.items()}
    for index, having in enumerate(plan.having):
        expression = (
            metric_expressions.get(having.metric_alias)
            or normalized_metrics.get(_normalize(having.metric_alias))
        )
        if expression is None:
            raise TextToSQLCompilationError(
                f"Unknown HAVING metric alias: {having.metric_alias}",
                error_code="UNKNOWN_HAVING_METRIC",
            )
        name = f"having_{index}"
        if having.operator == "between":
            binds[f"{name}_low"] = _decimal(having.value)
            binds[f"{name}_high"] = _decimal(having.second_value)
            clauses.append(f"({expression} BETWEEN :{name}_low AND :{name}_high)")
        else:
            binds[name] = _decimal(having.value)
            clauses.append(f"({expression} {symbols[having.operator]} :{name})")
    if clauses:
        joiner = " AND " if plan.having_logic == "and" else " OR "
        core_sql += " HAVING " + joiner.join(clauses)
    return core_sql


def apply_ordering(
    core_sql: str,
    plan: TextToSQLPlan,
    aliases: dict[str, str],
    computed_refs: dict[str, str],
    output_labels: dict[str, str],
) -> str:
    parts = []
    normalized_aliases = {_normalize(k): v for k, v in aliases.items()}
    normalized_computed = {_normalize(k): v for k, v in computed_refs.items()}
    for order in plan.order_by:
        alias = (
            aliases.get(order.column)
            or normalized_aliases.get(_normalize(order.column))
            or computed_refs.get(order.column)
            or normalized_computed.get(_normalize(order.column))
        )
        if alias is None:
            raise TextToSQLCompilationError(
                f"ORDER BY references an unavailable output: {order.column}",
                error_code="INVALID_ORDER_BY",
            )
        parts.append(f"{alias} {order.direction.upper()} NULLS LAST")
    ordered = {part.split(" ", 1)[0].casefold() for part in parts}
    for index, _name in enumerate(plan.group_by):
        alias = f"group_{index}"
        if alias.casefold() not in ordered:
            parts.append(f"{alias} ASC NULLS LAST")
    if plan.distinct and not parts:
        first_alias = next(iter(output_labels), None)
        if first_alias:
            parts.append(f"{first_alias.lower()} ASC NULLS LAST")
    if parts and not plan.metrics and not plan.group_by and not plan.distinct:
        parts.append("q.row_number ASC NULLS LAST")
    return core_sql + (" ORDER BY " + ", ".join(parts) if parts else "")


def build_provenance_sql(
    *,
    ctes: list[str],
    core_sql: str,
    where_sql: str,
    metadata_columns: list[str],
    plan: TextToSQLPlan,
    field_refs: dict[str, _FieldRef],
    group_outputs: dict[str, str],
    requested_limit: int,
    rows_per_result: int,
    binds: dict[str, Any],
    count_only: bool = False,
) -> str:
    if not count_only:
        binds["provenance_limit"] = max(requested_limit, 1) * rows_per_result
    select = ", ".join(metadata_columns)
    if not plan.group_by:
        body = f"SELECT DISTINCT {select} FROM enriched q" + where_sql
        if count_only:
            return (
                "WITH "
                + ", ".join(ctes)
                + " SELECT COUNT(*) AS total_count FROM ("
                + body
                + ")"
            )
        return (
            "WITH "
            + ", ".join(ctes)
            + " SELECT * FROM ("
            + body
            + ") WHERE ROWNUM <= :provenance_limit"
        )
    binds["provenance_group_limit"] = requested_limit
    qualified = (
        "qualified_groups AS (SELECT * FROM ("
        + core_sql
        + ") WHERE ROWNUM <= :provenance_group_limit)"
    )
    conditions = []
    for name in plan.group_by:
        source = _typed_target(_resolve_field(name, field_refs))
        grouped = f"g.{group_outputs[name]}"
        conditions.append(
            f"({source} = {grouped} OR ({source} IS NULL AND {grouped} IS NULL))"
        )
    body = (
        f"SELECT DISTINCT {select} FROM enriched q JOIN qualified_groups g ON "
        + " AND ".join(conditions)
        + where_sql
    )
    if count_only:
        return (
            "WITH "
            + ", ".join(ctes + [qualified])
            + " SELECT COUNT(*) AS total_count FROM ("
            + body
            + ")"
        )
    return (
        "WITH "
        + ", ".join(ctes + [qualified])
        + " SELECT * FROM ("
        + body
        + ") WHERE ROWNUM <= :provenance_limit"
    )
