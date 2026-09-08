"""One-pass request analysis for deterministic planning."""

from __future__ import annotations

from typing import Sequence

from src.rag.retrieval.text_to_sql.catalog import _source_keys_from_query
from src.rag.retrieval.text_to_sql.deterministic.context import PlanningContext
from src.rag.retrieval.text_to_sql.deterministic.cues import (
    ALTERNATIVE_FILTER_CUES,
    CAUSAL_AND_SUBJECTIVE_CUES,
    FILTER_INTENT_CUES,
    ROW_COUNT_TARGET_CUES,
    UNSUPPORTED_ANALYTIC_CUES,
    UNSUPPORTED_FILTER_OPERATION_CUES,
    UNSUPPORTED_NEGATION_CUES,
    get_planner_cues,
)
from src.rag.retrieval.text_to_sql.deterministic.grounding import linked_value_filters
from src.rag.retrieval.text_to_sql.deterministic.parsing import (
    comparison_from_query,
    comparison_has_unconsumed_numbers,
    date_range_from_query,
    explicitly_combines_all_sources,
    extract_date_literals,
    has_comparison_request,
    order_direction_candidates,
)
from src.rag.retrieval.text_to_sql.deterministic.semantics import (
    contains_cue,
    first_cue_span,
    literal_spans,
    semantic_aggregate_operations,
    semantic_mentioned_columns,
    semantic_normalize,
)
from src.rag.retrieval.text_to_sql.models import SchemaColumn, SpreadsheetSource


def analyze_request(
    query: str,
    columns: Sequence[SchemaColumn],
    sources: Sequence[SpreadsheetSource],
) -> PlanningContext | None:
    """Extract grounded request state or reject unsafe ambiguity."""
    if not columns or not query or not query.strip():
        return None
    if contains_cue(query, CAUSAL_AND_SUBJECTIVE_CUES, use_farsnet=False):
        return None
    if any(literal_spans(query, cue) for cue in UNSUPPORTED_NEGATION_CUES):
        return None
    if contains_cue(query, UNSUPPORTED_ANALYTIC_CUES, use_farsnet=False):
        return None
    if contains_cue(
        query,
        UNSUPPORTED_FILTER_OPERATION_CUES,
        use_farsnet=False,
    ):
        return None

    mentioned = tuple(semantic_mentioned_columns(query, columns))
    mentioned_names = [semantic_normalize(item.normalized) for item in mentioned]
    if len(mentioned_names) != len(set(mentioned_names)):
        return None
    source_keys = _source_keys_from_query(query, list(sources))
    combine_sources = explicitly_combines_all_sources(query, sources)
    if combine_sources:
        source_keys = []
    elif len(source_keys) > 1:
        return None

    comparison = comparison_from_query(query)
    date_range = date_range_from_query(query)
    date_literals = tuple(extract_date_literals(query))
    if comparison is None and has_comparison_request(query):
        return None
    if comparison and comparison_has_unconsumed_numbers(query, comparison):
        return None
    if date_range and len(date_literals) != 2:
        return None

    cues = get_planner_cues()
    list_cue = contains_cue(query, cues.list_terms, use_farsnet=True)
    literal_list_cue = (
        first_cue_span(query, cues.list_terms, use_farsnet=False) is not None
    )
    aggregate_operations = semantic_aggregate_operations(
        query,
        has_comparison=bool(comparison),
        mentioned_columns=mentioned if literal_list_cue else (),
    )
    if len(aggregate_operations) > 1:
        return None
    operation = next(iter(aggregate_operations), None)
    if len(order_direction_candidates(query)) > 1:
        return None
    grouping_requested = (
        first_cue_span(query, cues.group_markers, use_farsnet=False) is not None
        or (
            operation is not None
            and first_cue_span(query, ("by",), use_farsnet=False) is not None
        )
    )
    sample_filters = tuple(
        linked_value_filters(
            query,
            columns,
            skip_numeric=bool(comparison),
            skip_dates=bool(date_range),
        )
    )
    strict_filter_cues = tuple(
        cue for cue in FILTER_INTENT_CUES if cue not in {"with", "با"}
    )
    if (
        contains_cue(query, strict_filter_cues, use_farsnet=False)
        and not sample_filters
        and comparison is None
        and date_range is None
    ):
        # A deterministic plan must never silently discard an explicit filter.
        # Unknown or ungrounded values are delegated to the schema-grounded LLM.
        return None
    has_disjunction = contains_cue(query, ("or", "یا"), use_farsnet=False)
    if has_disjunction:
        if len({item.column for item in sample_filters}) > 1:
            return None
        if sample_filters and (comparison or date_range):
            return None
    if any(item.operator == "in" for item in sample_filters) and not contains_cue(
        query,
        ALTERNATIVE_FILTER_CUES,
        use_farsnet=False,
    ):
        return None
    if operation == "count" and not (
        mentioned
        or sample_filters
        or source_keys
        or combine_sources
        or contains_cue(query, ROW_COUNT_TARGET_CUES, use_farsnet=False)
    ):
        return None

    return PlanningContext(
        query=query,
        columns=tuple(columns),
        mentioned=mentioned,
        source_keys=tuple(source_keys),
        combine_sources=combine_sources,
        comparison=comparison,
        date_range=date_range,
        grouping_requested=grouping_requested,
        date_literals=date_literals,
        sample_filters=sample_filters,
        list_cue=list_cue,
        operation=operation,
    )
