"""Intent-specific deterministic plan builders."""

from __future__ import annotations

from src.rag.retrieval.text_to_sql.deterministic.context import PlanningContext
from src.rag.retrieval.text_to_sql.deterministic.cues import (
    FILTER_INTENT_CUES,
    get_planner_cues,
)
from src.rag.retrieval.text_to_sql.deterministic.grounding import (
    column_nearest_to_marker,
    grouping_column,
)
from src.rag.retrieval.text_to_sql.deterministic.parsing import (
    explicit_order_direction,
    explicit_sort_direction,
    is_explicit_limit_target,
    query_limit,
    query_limit_before_columns,
    ranking_markers,
)
from src.rag.retrieval.text_to_sql.deterministic.semantics import (
    contains_cue,
    literal_spans,
    semantic_normalize,
)
from src.rag.retrieval.text_to_sql.models import (
    AdHocMetricDef,
    SchemaColumn,
    SQLComputedFieldPlan,
    SQLFilterPlan,
    SQLHavingPlan,
    SQLMetricPlan,
    SQLOrderPlan,
    TextToSQLPlan,
)

_NUMERIC_COMPARISON_MARKERS = (
    ">=",
    "<=",
    ">",
    "<",
    "between",
    "greater than",
    "more than",
    "less than",
    "at least",
    "at most",
    "بین",
    "مابین",
    "بازه",
    "تا",
    "الی",
    "بیشتر",
    "بیش از",
    "بالاتر",
    "افزون بر",
    "کمتر",
    "پایین تر",
    "پایین‌ترین",
    "زیر",
    "حداقل",
    "دست کم",
    "دست‌کم",
    "حداکثر",
)


def requested_computations(
    context: PlanningContext,
) -> tuple[tuple[str, str], ...]:
    """Return distinct computations, suppressing only contained longer cues."""
    query = context.query
    cue_groups = get_planner_cues().computation_terms
    column_spans = [
        span
        for column in context.mentioned
        for span in literal_spans(query, column.normalized)
    ]
    all_occurrences = [
        (operation, term, span)
        for operation, terms in cue_groups
        for term in terms
        for span in literal_spans(query, term)
    ]
    occurrences = [
        occurrence
        for occurrence in all_occurrences
        if not any(
            column_span[0] <= occurrence[2][0] and column_span[1] >= occurrence[2][1]
            for column_span in column_spans
        )
    ]
    selected_operations = {
        operation
        for operation, term, span in occurrences
        if not any(
            other_operation != operation
            and len(other_term) > len(term)
            and other_span[0] <= span[0]
            and other_span[1] >= span[1]
            for other_operation, other_term, other_span in occurrences
        )
    }
    operations_with_occurrences = {operation for operation, _, _ in all_occurrences}
    for operation, terms in cue_groups:
        if operation not in operations_with_occurrences and contains_cue(
            context.query,
            terms,
            use_farsnet=False,
        ):
            selected_operations.add(operation)
    return tuple(
        (operation, "calculated_value")
        for operation, _ in cue_groups
        if operation in selected_operations
    )


def build_computed_plan(
    context: PlanningContext,
    computation: tuple[str, str],
) -> TextToSQLPlan | None:
    cues = get_planner_cues()
    if (
        context.operation
        or context.comparison
        or context.date_range
        or context.grouping_requested
        or explicit_order_direction(context.query)
        or contains_cue(context.query, cues.argmax_terms, use_farsnet=True)
        or contains_cue(context.query, cues.argmin_terms, use_farsnet=True)
        or contains_cue(
            context.query,
            ("برتر", "اول", "اولین", "top"),
            use_farsnet=False,
        )
    ):
        return None

    numeric_columns = [item for item in context.mentioned if item.is_numeric]
    if len(numeric_columns) != 2:
        return None
    operation, alias = computation
    computed = SQLComputedFieldPlan(
        alias=alias,
        operation=operation,
        left_column=numeric_columns[0].name,
        right_column=numeric_columns[1].name,
    )
    return TextToSQLPlan(
        intent="comparison",
        source_keys=list(context.source_keys),
        combine_sources=context.combine_sources,
        computed_fields=[computed],
        select_columns=[computed.alias],
        filters=list(context.sample_filters),
        limit=query_limit(context.query),
        confidence=1.0,
    )


def build_date_range_plan(context: PlanningContext) -> TextToSQLPlan | None:
    if (
        context.operation
        or context.comparison
        or context.date_range is None
        or explicit_sort_direction(context.query)
    ):
        return None
    start_date, end_date = context.date_range
    date_columns = [item for item in context.mentioned if item.is_date]
    if len(date_columns) != 1:
        return None
    date_column = column_nearest_to_marker(
        context.query,
        date_columns,
        (
            start_date,
            end_date,
            "بین",
            "مابین",
            "between",
            "from",
            "از",
            "تا",
            "الی",
        ),
    )
    if date_column is None:
        return None
    filters = list(context.sample_filters)
    filters.append(
        SQLFilterPlan(
            column=date_column.name,
            operator="between",
            value=start_date,
            second_value=end_date,
        )
    )
    return TextToSQLPlan(
        intent="comparison",
        source_keys=list(context.source_keys),
        combine_sources=context.combine_sources,
        select_columns=[item.name for item in context.mentioned] or [date_column.name],
        filters=filters,
        limit=query_limit(context.query),
        confidence=1.0,
    )


def build_numeric_comparison_plan(
    context: PlanningContext,
) -> TextToSQLPlan | None:
    if (
        context.comparison is None
        or context.operation
        or explicit_sort_direction(context.query)
    ):
        return None
    numeric_columns = [
        item for item in context.mentioned if item.is_numeric or item.is_date
    ]
    if len(numeric_columns) != 1:
        return None
    numeric_column = column_nearest_to_marker(
        context.query,
        numeric_columns,
        _NUMERIC_COMPARISON_MARKERS,
    )
    if numeric_column is None:
        return None
    operator, value, second_value = context.comparison
    filters = list(context.sample_filters)
    filters.append(
        SQLFilterPlan(
            column=numeric_column.name,
            operator=operator,
            value=value,
            second_value=second_value,
        )
    )
    return TextToSQLPlan(
        intent="comparison",
        source_keys=list(context.source_keys),
        combine_sources=context.combine_sources,
        select_columns=[item.name for item in context.mentioned]
        or [numeric_column.name],
        filters=filters,
        limit=query_limit(context.query),
        confidence=1.0,
    )


def has_ranking_intent(context: PlanningContext) -> bool:
    explicit_ranking_target = (
        "نفر",
        "مورد",
        "ردیف",
        "رکورد",
        "اول",
        "اولین",
        "برتر",
        "تاپ",
        "top",
        "row",
        "rows",
        "record",
        "records",
    )
    if query_limit(context.query, default=100) != 100 or contains_cue(
        context.query,
        explicit_ranking_target,
        use_farsnet=False,
    ):
        return True
    if contains_cue(
        context.query,
        ("what is", "what's", "چه مقدار", "چقدر"),
        use_farsnet=False,
    ):
        # Scalar questions asking for the maximum/minimum value are aggregates,
        # not requests for the full row holding that value.
        return False
    return context.list_cue


def build_ranking_plan(context: PlanningContext) -> TextToSQLPlan | None:
    if context.operation not in {"max", "min"} or not has_ranking_intent(context):
        return None
    metric_columns = [
        item
        for item in context.mentioned
        if (item.is_numeric or item.is_date)
        and not is_explicit_limit_target(context.query, item.normalized)
    ]
    if len(metric_columns) != 1:
        return None
    metric_column = column_nearest_to_marker(
        context.query,
        metric_columns,
        ranking_markers(context.operation),
    )
    if metric_column is None:
        return None
    is_profile_request = contains_cue(
        context.query,
        get_planner_cues().profile_terms,
        use_farsnet=True,
    )
    select_columns = [item.name for item in context.mentioned] or [metric_column.name]
    if is_profile_request and len(context.mentioned) <= 1:
        select_columns = []
    return TextToSQLPlan(
        intent="list",
        source_keys=list(context.source_keys),
        combine_sources=context.combine_sources,
        select_columns=select_columns,
        filters=list(context.sample_filters),
        order_by=[
            SQLOrderPlan(
                column=metric_column.name,
                direction="desc" if context.operation == "max" else "asc",
            )
        ],
        limit=query_limit_before_columns(
            context.query,
            [item.name for item in context.mentioned],
            default=1,
        ),
        confidence=1.0,
    )


def _scaled_having_value(value: str) -> float:
    number = float(value.rstrip("%٪"))
    return number / 100.0 if value.endswith(("%", "٪")) else number


def build_aggregate_plan(context: PlanningContext) -> TextToSQLPlan | None:
    if context.operation is None:
        return None
    group_column = (
        grouping_column(context.query, context.mentioned)
        if context.grouping_requested
        else None
    )
    if context.grouping_requested and group_column is None:
        return None

    metric_column: SchemaColumn | None = None
    metric_column_name: str | None = None
    if context.operation != "count":
        filter_columns = {item.column for item in context.sample_filters}
        metric_candidates = [
            item
            for item in context.mentioned
            if item.is_numeric
            and (group_column is None or item.name != group_column.name)
            and item.name not in filter_columns
        ]
        if len(metric_candidates) != 1:
            return None
        metric_column = metric_candidates[0]
        metric_column_name = metric_column.name

    metric = SQLMetricPlan(
        ad_hoc=AdHocMetricDef(
            operation=context.operation,
            column=metric_column_name,
        ),
        alias="result",
    )
    order_direction = explicit_order_direction(context.query)
    if (
        group_column is None
        and contains_cue(context.query, ("top", "برتر", "اول"), use_farsnet=False)
        and order_direction
    ):
        inferred_groups = [
            item
            for item in context.mentioned
            if metric_column is None or item.name != metric_column.name
        ]
        if len(inferred_groups) > 1:
            return None
        group_column = inferred_groups[0] if inferred_groups else None

    order_by = (
        [SQLOrderPlan(column="result", direction=order_direction)]
        if group_column and order_direction
        else []
    )
    having: list[SQLHavingPlan] = []
    if context.comparison:
        if group_column is None or contains_cue(
            context.query,
            FILTER_INTENT_CUES,
            use_farsnet=False,
        ):
            return None
        operator, value, second_value = context.comparison
        having = [
            SQLHavingPlan(
                metric_alias="result",
                operator=operator,
                value=_scaled_having_value(value),
                second_value=(
                    _scaled_having_value(second_value)
                    if second_value is not None
                    else None
                ),
            )
        ]

    return TextToSQLPlan(
        intent="aggregate",
        source_keys=list(context.source_keys),
        combine_sources=context.combine_sources,
        filters=list(context.sample_filters),
        metrics=[metric],
        group_by=[group_column.name] if group_column else [],
        having=having,
        order_by=order_by,
        limit=query_limit(context.query),
        confidence=1.0,
    )


def build_list_plan(context: PlanningContext) -> TextToSQLPlan | None:
    if not context.list_cue or not (context.mentioned or context.sample_filters):
        return None
    if context.grouping_requested:
        return None
    if explicit_sort_direction(context.query):
        return None
    if context.date_literals:
        matched_dates = {
            semantic_normalize(str(item.value))
            for item in context.sample_filters
            if item.value is not None
            and any(
                column.name == item.column and column.is_date
                for column in context.columns
            )
        }
        if any(
            semantic_normalize(value) not in matched_dates
            for value in context.date_literals
        ):
            return None
    if (
        contains_cue(
            context.query,
            FILTER_INTENT_CUES,
            use_farsnet=False,
        )
        and not context.sample_filters
    ):
        return None

    is_profile_request = contains_cue(
        context.query,
        get_planner_cues().profile_terms,
        use_farsnet=True,
    )
    filter_columns = {item.column for item in context.sample_filters}
    non_filter_columns = [
        item.name for item in context.mentioned if item.name not in filter_columns
    ]
    select_columns = non_filter_columns or [item.name for item in context.mentioned]
    if is_profile_request and len(context.mentioned) <= 1:
        select_columns = []
    return TextToSQLPlan(
        intent="lookup" if context.sample_filters else "list",
        source_keys=list(context.source_keys),
        combine_sources=context.combine_sources,
        select_columns=select_columns,
        filters=list(context.sample_filters),
        limit=query_limit(context.query),
        confidence=1.0,
    )
