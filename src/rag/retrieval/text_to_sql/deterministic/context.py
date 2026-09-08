"""Shared immutable state for deterministic plan builders."""

from __future__ import annotations

from dataclasses import dataclass

from src.rag.retrieval.text_to_sql.deterministic.parsing import Comparison, DateRange
from src.rag.retrieval.text_to_sql.models import (
    SchemaColumn,
    SQLFilterPlan,
)


@dataclass(frozen=True, slots=True)
class PlanningContext:
    """Analysis shared by the intent-specific plan builders."""

    query: str
    columns: tuple[SchemaColumn, ...]
    mentioned: tuple[SchemaColumn, ...]
    source_keys: tuple[str, ...]
    combine_sources: bool
    comparison: Comparison | None
    date_range: DateRange | None
    grouping_requested: bool
    date_literals: tuple[str, ...]
    sample_filters: tuple[SQLFilterPlan, ...]
    list_cue: bool
    operation: str | None
