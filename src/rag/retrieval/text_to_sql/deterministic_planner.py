"""Backward-compatible facade for deterministic Text-to-SQL planning.

The implementation lives in the ``deterministic`` package. Existing imports are
kept here so callers can migrate independently of the internal module layout.
"""

from __future__ import annotations

from src.rag.retrieval.text_to_sql.deterministic.grounding import (
    linked_value_filters as _linked_value_filters,
)
from src.rag.retrieval.text_to_sql.deterministic.parsing import (
    explicit_order_direction as _explicit_order_direction,
)
from src.rag.retrieval.text_to_sql.deterministic.parsing import (
    query_limit as _query_limit,
)
from src.rag.retrieval.text_to_sql.deterministic.planner import (
    build_deterministic_plan as _deterministic_plan,
)
from src.rag.retrieval.text_to_sql.deterministic.semantics import (
    persian_semantic_status as _persian_semantic_status,
)

__all__ = [
    "_deterministic_plan",
    "_explicit_order_direction",
    "_linked_value_filters",
    "_persian_semantic_status",
    "_query_limit",
]
