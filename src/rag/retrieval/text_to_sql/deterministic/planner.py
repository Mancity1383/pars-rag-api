"""Public orchestration entry point for conservative deterministic planning."""

from __future__ import annotations

from src.rag.retrieval.text_to_sql.deterministic.analysis import analyze_request
from src.rag.retrieval.text_to_sql.deterministic.builders import (
    build_aggregate_plan,
    build_computed_plan,
    build_date_range_plan,
    build_list_plan,
    build_numeric_comparison_plan,
    build_ranking_plan,
    has_ranking_intent,
    requested_computations,
)
from src.rag.retrieval.text_to_sql.deterministic.constraints import (
    select_unique_plan,
)
from src.rag.retrieval.text_to_sql.models import (
    SchemaColumn,
    SpreadsheetSource,
    TextToSQLPlan,
)


def build_deterministic_plan(
    query: str,
    columns: list[SchemaColumn],
    sources: list[SpreadsheetSource] | None = None,
) -> TextToSQLPlan | None:
    """Build a plan only for explicit, unambiguous, schema-grounded syntax."""
    context = analyze_request(query, columns, sources or [])
    if context is None:
        return None

    computations = requested_computations(context)
    if computations:
        return select_unique_plan(
            build_computed_plan(context, computation) for computation in computations
        )
    if context.date_range:
        return select_unique_plan((build_date_range_plan(context),))
    if context.comparison and not context.operation:
        return select_unique_plan((build_numeric_comparison_plan(context),))
    if context.operation in {"max", "min"} and has_ranking_intent(context):
        return select_unique_plan((build_ranking_plan(context),))
    if context.operation:
        return select_unique_plan((build_aggregate_plan(context),))
    return select_unique_plan((build_list_plan(context),))
