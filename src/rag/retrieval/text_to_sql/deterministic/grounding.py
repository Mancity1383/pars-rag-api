"""Schema and sample-value grounding helpers for deterministic planning."""

from __future__ import annotations

import re
from math import isclose
from typing import Iterable, Sequence

from src.rag.retrieval.text_to_sql.deterministic.cues import get_planner_cues
from src.rag.retrieval.text_to_sql.deterministic.semantics import (
    first_cue_span,
    semantic_mentioned_columns,
    semantic_normalize,
    token_forms,
)
from src.rag.retrieval.text_to_sql.models import SchemaColumn, SQLFilterPlan
from src.rag.retrieval.text_to_sql.sql_policy import _literal_span


def column_nearest_to_marker(
    query: str,
    columns: Iterable[SchemaColumn],
    markers: Iterable[str],
) -> SchemaColumn | None:
    """Select the grounded column nearest to an explicit syntax marker."""
    normalized = semantic_normalize(query)
    candidates = list(columns)
    if not candidates:
        return None

    marker_spans = [
        _literal_span(normalized, semantic_normalize(marker)) for marker in markers
    ]
    marker_spans = [span for span in marker_spans if span is not None]
    if not marker_spans:
        return candidates[0] if len(candidates) == 1 else None

    grammar_particles = get_planner_cues().grammar_particles
    query_tokens = token_forms(query) - grammar_particles
    best: tuple[float, SchemaColumn] | None = None
    best_is_tied = False
    for column in candidates:
        span = _literal_span(normalized, semantic_normalize(column.normalized))
        if span is None:
            column_tokens = token_forms(column.normalized) - grammar_particles
            if column_tokens & query_tokens:
                span = (0, len(normalized))
        if span is None:
            continue
        center = (span[0] + span[1]) / 2
        distance = min(
            abs(center - (marker[0] + marker[1]) / 2) for marker in marker_spans
        )
        if best is None or distance < best[0] and not isclose(distance, best[0]):
            best = (distance, column)
            best_is_tied = False
        elif best is not None and isclose(distance, best[0]):
            best_is_tied = True
    if best_is_tied:
        return None
    return best[1] if best else (candidates[0] if len(candidates) == 1 else None)


def linked_value_filters(
    query: str,
    columns: Sequence[SchemaColumn],
    *,
    skip_numeric: bool = False,
    skip_dates: bool = False,
) -> list[SQLFilterPlan]:
    """Link exact sample values only when the best column is unambiguous."""
    normalized = semantic_normalize(query)
    mentioned = {item.normalized for item in semantic_mentioned_columns(query, columns)}
    occurrences: dict[
        tuple[str, int],
        list[tuple[SchemaColumn, str, int, bool]],
    ] = {}

    for column in columns:
        if skip_numeric and column.is_numeric:
            continue
        if skip_dates and column.is_date:
            continue
        column_span = _literal_span(normalized, semantic_normalize(column.normalized))
        column_position = column_span[0] if column_span else None
        for sample in column.samples:
            normalized_sample = semantic_normalize(sample)
            if len(normalized_sample) < 2:
                continue
            span = _literal_span(normalized, normalized_sample)
            if span is None:
                continue
            distance = (
                abs(span[0] - column_position)
                if column_position is not None
                else len(normalized) + 1
            )
            key = (normalized_sample, span[0])
            occurrences.setdefault(key, []).append(
                (
                    column,
                    sample,
                    distance,
                    column.normalized in mentioned,
                )
            )

    selected: list[tuple[SchemaColumn, str]] = []
    for candidates in occurrences.values():
        ranked = sorted(
            candidates,
            key=lambda item: (
                not item[3],
                item[2],
                -len(item[0].normalized),
            ),
        )
        if len(ranked) > 1:
            first, second = ranked[0], ranked[1]
            if first[3] == second[3] and first[2] == second[2]:
                continue
        selected.append((ranked[0][0], ranked[0][1]))

    grouped: dict[str, tuple[SchemaColumn, list[str]]] = {}
    for column, sample in selected:
        entry = grouped.setdefault(column.normalized, (column, []))
        if sample not in entry[1]:
            entry[1].append(sample)

    filters: list[SQLFilterPlan] = []
    for column, samples in grouped.values():
        if len(samples) == 1:
            filters.append(
                SQLFilterPlan(column=column.name, operator="eq", value=samples[0])
            )
        else:
            filters.append(
                SQLFilterPlan(column=column.name, operator="in", values=samples)
            )
    return filters


def grouping_column(
    query: str,
    mentioned: Sequence[SchemaColumn],
    *,
    excluded: set[str] | None = None,
) -> SchemaColumn | None:
    """Resolve the column following an explicit grouping marker."""
    excluded = excluded or set()
    candidates = [item for item in mentioned if item.name not in excluded]
    if not candidates:
        return None

    cues = get_planner_cues()
    normalized = semantic_normalize(query)
    marker_span = first_cue_span(
        query,
        (*cues.group_markers, "by"),
        use_farsnet=False,
    )
    if marker_span is None:
        return None
    suffix = normalized[marker_span[1] :]
    suffix_tokens = set(re.findall(r"\w+", suffix))
    suffix_lemmas = token_forms(suffix) - cues.grammar_particles

    scored: list[tuple[int, int, int, SchemaColumn]] = []
    for item in candidates:
        tokens = set(re.findall(r"\w+", item.normalized))
        overlap = len(tokens & suffix_tokens)
        if not overlap:
            column_lemmas = token_forms(item.normalized) - cues.grammar_particles
            overlap = len(column_lemmas & suffix_lemmas)
        scored.append(
            (
                int(semantic_normalize(item.normalized) in suffix),
                overlap,
                -len(item.normalized),
                item,
            )
        )
    scored.sort(key=lambda item: item[:3], reverse=True)
    if not scored or scored[0][0:2] == (0, 0):
        return None
    if len(scored) > 1 and scored[0][0:2] == scored[1][0:2]:
        return None
    return scored[0][3]
