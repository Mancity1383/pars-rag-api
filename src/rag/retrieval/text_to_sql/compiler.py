"""Compile validated Text-to-SQL plans into parameterized Oracle SELECT queries."""

from __future__ import annotations

from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.retrieval.text_to_sql.compiler_builder import (
    FilterCompiler,
    apply_having,
    apply_ordering,
    build_computed_fields,
    build_provenance_sql,
    build_selection,
    build_source_relation,
)
from src.rag.retrieval.text_to_sql.models import (
    CompiledQuery,
    SchemaColumn,
    SpreadsheetSource,
    TextToSQLCompilationError,
    TextToSQLPlan,
)
from src.rag.retrieval.text_to_sql.plan_validator import validate_text_to_sql_plan
from src.rag.retrieval.text_to_sql.sql_policy import validate_oracle_read_only_sql

logger = get_logger(__name__)


def compile_text_to_sql_plan(
    project_id: str,
    plan: TextToSQLPlan,
    schema: list[SchemaColumn],
    sources: list[SpreadsheetSource] | None = None,
    *,
    previous_plan: TextToSQLPlan | None = None,
) -> CompiledQuery:
    """Validate and compile a plan through isolated, testable build phases."""

    sources = sources or []
    validate_text_to_sql_plan(plan, schema, sources, previous_plan)
    if plan.applicability != "applicable":
        raise TextToSQLCompilationError(
            f"Cannot compile plan with applicability={plan.applicability}",
            error_code="PLAN_NOT_APPLICABLE",
            retryable=False,
        )

    logger.debug(
        "compiling_text_to_sql_plan",
        source_count=len(sources),
        schema_column_count=len(schema),
        has_join=bool(plan.joins),
        filter_count=(
            len(plan.filters) + sum(len(group.filters) for group in plan.filter_groups)
        ),
        computed_field_count=len(plan.computed_fields),
        metric_count=len(plan.metrics),
        group_by_count=len(plan.group_by),
        distinct=plan.distinct,
        requested_limit=plan.limit,
    )

    binds: dict[str, Any] = {}
    source = build_source_relation(project_id, plan, schema, sources, binds)
    computed_parts, computed_refs = build_computed_fields(
        plan,
        source.field_refs,
    )

    ctes = list(source.ctes)
    enriched_select = "SELECT q.*"
    if computed_parts:
        enriched_select += ", " + ", ".join(computed_parts)
    ctes.append(f"enriched AS ({enriched_select} FROM {source.base_relation} q)")

    where_sql = FilterCompiler(
        source.field_refs,
        binds,
        computed_refs,
    ).build_where(plan)
    selection = build_selection(
        plan,
        schema,
        source.field_refs,
        computed_refs,
    )
    distinct_prefix = "DISTINCT " if plan.distinct else ""
    core_sql = (
        f"SELECT {distinct_prefix}"
        + ", ".join(selection.select_parts)
        + " FROM enriched q"
        + where_sql
    )
    if selection.group_by_parts:
        core_sql += " GROUP BY " + ", ".join(selection.group_by_parts)
    core_sql = apply_having(
        core_sql,
        plan,
        selection.metric_expression_by_alias,
        binds,
    )
    # Count before ORDER BY and result limiting. This is the authoritative
    # cardinality shown to users when the visible result is truncated.
    count_sql = (
        "WITH "
        + ", ".join(ctes)
        + " SELECT COUNT(*) AS total_count FROM ("
        + core_sql
        + ")"
    )
    core_sql = apply_ordering(
        core_sql,
        plan,
        selection.order_alias_by_name,
        computed_refs,
        selection.output_labels,
    )

    # Treat the configured row ceiling as a hard database-side bound.  The
    # planner model permits a wider range so it can faithfully parse a user's
    # request, but generated SQL must never fetch beyond the deployment budget.
    requested_limit = min(
        int(plan.limit),
        max(1, int(appConfig.get("text_to_sql_max_rows", 100))),
    )
    binds["result_fetch_limit"] = requested_limit + 1
    final_query = "SELECT * FROM (" + core_sql + ") WHERE ROWNUM <= :result_fetch_limit"
    full_sql = "WITH " + ", ".join(ctes) + " " + final_query

    provenance_sql = build_provenance_sql(
        ctes=ctes,
        core_sql=core_sql,
        where_sql=where_sql,
        metadata_columns=source.metadata_columns,
        plan=plan,
        field_refs=source.field_refs,
        group_outputs=selection.group_output_by_name,
        requested_limit=requested_limit,
        rows_per_result=int(
            appConfig.get("text_to_sql_provenance_rows_per_result", 20)
        ),
        binds=binds,
    )
    provenance_count_sql = build_provenance_sql(
        ctes=ctes,
        core_sql=core_sql,
        where_sql=where_sql,
        metadata_columns=source.metadata_columns,
        plan=plan,
        field_refs=source.field_refs,
        group_outputs=selection.group_output_by_name,
        requested_limit=requested_limit,
        rows_per_result=int(
            appConfig.get("text_to_sql_provenance_rows_per_result", 20)
        ),
        binds=binds,
        count_only=True,
    )

    validate_oracle_read_only_sql(full_sql)
    validate_oracle_read_only_sql(provenance_sql)
    validate_oracle_read_only_sql(provenance_count_sql)
    validate_oracle_read_only_sql(count_sql)
    return CompiledQuery(
        sql=full_sql,
        binds=binds,
        select_aliases=selection.select_aliases,
        output_labels=selection.output_labels,
        requested_limit=requested_limit,
        is_aggregate=bool(plan.metrics or plan.group_by),
        join_cardinality=source.join_cardinality,
        provenance_sql=provenance_sql,
        provenance_count_sql=provenance_count_sql,
        count_sql=count_sql,
    )
