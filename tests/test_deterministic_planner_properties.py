"""Property-based safety tests for deterministic planning invariants."""

from __future__ import annotations

from itertools import combinations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.rag.retrieval.text_to_sql.deterministic_planner import _deterministic_plan
from src.rag.retrieval.text_to_sql.models import SchemaColumn

pytestmark = [pytest.mark.unit]

_NUMERIC_NAMES = ("Amount", "Tax", "Price", "Score")
_AGGREGATE_CUES = ("count", "sum", "average", "highest", "lowest")
_COMPUTATION_CUES = (
    "absolute difference",
    "difference",
    "ratio",
    "percentage change",
    "plus",
    "minus",
    "multiplied by",
    "divided by",
)
_COMPARISON_CUES = (">", "<", ">=", "<=", "=", "!=", "greater than")


def _numeric_column(name: str) -> SchemaColumn:
    return SchemaColumn(
        normalized=name.lower(),
        name=name,
        value_count=100,
        numeric_count=100,
    )


@settings(max_examples=80, deadline=None, derandomize=True)
@given(
    pair=st.sampled_from(tuple(combinations(_AGGREGATE_CUES, 2))),
    metric=st.sampled_from(_NUMERIC_NAMES),
    separator=st.sampled_from((" and ", " & ", " همچنین ")),
)
def test_conflicting_aggregate_property_always_delegates(
    pair,
    metric,
    separator,
):
    query = f"show {pair[0]}{separator}{pair[1]} {metric}"
    assert _deterministic_plan(query, [_numeric_column(metric)]) is None


@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    pair=st.sampled_from(tuple(combinations(_COMPUTATION_CUES, 2))),
    names=st.sampled_from(tuple(combinations(_NUMERIC_NAMES, 2))),
)
def test_conflicting_computation_property_always_delegates(pair, names):
    columns = [_numeric_column(name) for name in names]
    query = f"show {pair[0]} and {pair[1]} between {names[0]} and {names[1]}"
    assert _deterministic_plan(query, columns) is None


@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    names=st.sampled_from(tuple(combinations(_NUMERIC_NAMES, 2))),
    cue=st.sampled_from(_COMPARISON_CUES),
    value=st.integers(min_value=-100_000, max_value=100_000),
    reverse_schema=st.booleans(),
)
def test_one_comparison_never_guesses_between_two_columns(
    names,
    cue,
    value,
    reverse_schema,
):
    columns = [_numeric_column(name) for name in names]
    if reverse_schema:
        columns.reverse()
    query = f"show rows where {names[0]} and {names[1]} {cue} {value}"
    assert _deterministic_plan(query, columns) is None


@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    metric=st.sampled_from(_NUMERIC_NAMES),
    cue=st.sampled_from(_COMPARISON_CUES),
    values=st.tuples(
        st.integers(min_value=-100_000, max_value=100_000),
        st.integers(min_value=-100_000, max_value=100_000),
    ).filter(lambda pair: pair[0] != pair[1]),
)
def test_comparison_never_drops_an_extra_number(metric, cue, values):
    query = f"show rows where {metric} {cue} {values[0]} and {values[1]}"
    assert _deterministic_plan(query, [_numeric_column(metric)]) is None


@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    order=st.permutations(("Amount", "Tax", "Category")),
    operation=st.sampled_from(("difference", "ratio", "plus", "minus")),
)
def test_schema_order_does_not_change_explicit_computation(order, operation):
    columns = [
        (
            SchemaColumn(
                normalized="category",
                name="Category",
                samples=["Alpha"],
            )
            if name == "Category"
            else _numeric_column(name)
        )
        for name in order
    ]
    plan = _deterministic_plan(f"show Amount {operation} Tax", columns)
    assert plan is not None
    computed = plan.computed_fields[0]
    assert computed.left_column == "Amount"
    assert computed.right_column == "Tax"
