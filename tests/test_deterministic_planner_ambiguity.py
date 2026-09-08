"""Ambiguity-boundary tests for conservative deterministic planning."""

from __future__ import annotations

from itertools import combinations

import pytest

from src.rag.retrieval.text_to_sql.deterministic_planner import _deterministic_plan
from src.rag.retrieval.text_to_sql.models import SchemaColumn

pytestmark = [pytest.mark.unit]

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


@pytest.fixture
def columns():
    return [
        SchemaColumn(
            normalized="category",
            name="Category",
            samples=["Alpha", "Beta"],
        ),
        SchemaColumn(
            normalized="amount",
            name="Amount",
            value_count=20,
            numeric_count=20,
        ),
        SchemaColumn(
            normalized="tax",
            name="Tax",
            value_count=20,
            numeric_count=20,
        ),
        SchemaColumn(
            normalized="created at",
            name="Created At",
            value_count=20,
            date_count=20,
        ),
    ]


@pytest.mark.parametrize(
    ("query", "operator"),
    [
        ("show rows where Amount = 10", "eq"),
        ("show rows where 10 = Amount", "eq"),
        ("show rows where Amount != 10", "neq"),
        ("show rows where Amount <> 10", "neq"),
    ],
)
def test_explicit_numeric_equality_is_not_treated_as_ambiguous(
    query,
    operator,
    columns,
):
    plan = _deterministic_plan(query, columns)
    assert plan is not None
    assert plan.filters[-1].operator == operator
    assert plan.filters[-1].value == "10"


def test_limit_number_is_not_an_unconsumed_comparison_number(columns):
    plan = _deterministic_plan("show top 5 rows where Amount = 10", columns)
    assert plan is not None
    assert plan.limit == 5
    assert plan.filters[-1].operator == "eq"


def test_sample_and_numeric_filters_remain_a_supported_conjunction(columns):
    query = "show rows where Category is Alpha and Amount is greater than 10"
    plan = _deterministic_plan(query, columns)
    assert plan is not None
    assert [(item.column, item.operator) for item in plan.filters] == [
        ("Category", "eq"),
        ("Amount", "gt"),
    ]


@pytest.mark.parametrize(
    "query",
    [
        "show rows where Amount is null",
        "show rows where Category contains Alpha",
        "show rows where Category starts with Alpha",
        "show rows where Category حاوی Alpha است",
        "show rows where Amount خالی است",
    ],
)
def test_unsupported_filter_operations_delegate(query, columns):
    assert _deterministic_plan(query, columns) is None


def test_duplicate_normalized_schema_labels_delegate():
    duplicate_columns = [
        SchemaColumn(
            normalized="amount",
            name="Amount A",
            value_count=10,
            numeric_count=10,
        ),
        SchemaColumn(
            normalized="amount",
            name="Amount B",
            value_count=10,
            numeric_count=10,
        ),
    ]
    assert _deterministic_plan("show amount", duplicate_columns) is None


def test_aggregate_word_inside_column_name_is_not_an_aggregate():
    total_amount = SchemaColumn(
        normalized="total amount",
        name="Total Amount",
        value_count=10,
        numeric_count=10,
    )
    listed = _deterministic_plan("show Total Amount", [total_amount])
    assert listed is not None
    assert listed.intent == "list"
    assert listed.select_columns == ["Total Amount"]

    aggregated = _deterministic_plan("sum Total Amount", [total_amount])
    assert aggregated is not None
    assert aggregated.intent == "aggregate"
    assert aggregated.metrics[0].ad_hoc.operation == "sum"


def test_computation_word_inside_column_name_is_not_a_computation():
    computation_columns = [
        SchemaColumn(
            normalized="profit ratio",
            name="Profit Ratio",
            value_count=10,
            numeric_count=10,
        ),
        SchemaColumn(
            normalized="tax",
            name="Tax",
            value_count=10,
            numeric_count=10,
        ),
    ]
    listed = _deterministic_plan(
        "show Profit Ratio and Tax",
        computation_columns,
    )
    assert listed is not None
    assert listed.computed_fields == []

    computed = _deterministic_plan(
        "show ratio between Profit Ratio and Tax",
        computation_columns,
    )
    assert computed is not None
    assert computed.computed_fields[0].operation == "ratio"


@pytest.mark.parametrize(
    ("query", "operation"),
    [
        ("show Amount plus Tax", "addition"),
        ("show Amount minus Tax", "subtract"),
        ("show Amount multiplied by Tax", "multiply"),
        ("show Amount divided by Tax", "divide"),
        ("Amount به علاوه Tax را نشان بده", "addition"),
        ("Amount منهای Tax را نشان بده", "subtract"),
    ],
)
def test_unambiguous_infix_computations_are_supported(query, operation, columns):
    plan = _deterministic_plan(query, columns)
    assert plan is not None
    assert plan.computed_fields[0].operation == operation
    assert plan.computed_fields[0].left_column == "Amount"
    assert plan.computed_fields[0].right_column == "Tax"


@pytest.mark.parametrize(
    "query",
    [
        "subtract Tax from Amount",
        "divide Tax into Amount",
    ],
)
def test_order_sensitive_reverse_computation_syntax_delegates(query, columns):
    assert _deterministic_plan(query, columns) is None


def test_supported_persian_non_negated_bound_is_not_blocked(columns):
    plan = _deterministic_plan("Amount کمتر نباشد از 10 را نشان بده", columns)
    assert plan is not None
    assert plan.filters[-1].operator == "gte"


@pytest.mark.parametrize(
    ("left_cue", "right_cue"),
    tuple(combinations(_AGGREGATE_CUES, 2)),
)
def test_every_conflicting_aggregate_pair_delegates(
    left_cue,
    right_cue,
    columns,
):
    query = f"show {left_cue} and {right_cue} Amount"
    assert _deterministic_plan(query, columns) is None


@pytest.mark.parametrize(
    ("left_cue", "right_cue"),
    tuple(combinations(_COMPUTATION_CUES, 2)),
)
def test_every_conflicting_computation_pair_delegates(
    left_cue,
    right_cue,
    columns,
):
    query = f"show {left_cue} and {right_cue} between Amount and Tax"
    assert _deterministic_plan(query, columns) is None


@pytest.mark.parametrize(
    "query",
    [
        "show Amount ascending and descending",
        "Amount را صعودی و نزولی نشان بده",
    ],
)
def test_every_conflicting_sort_direction_delegates(query, columns):
    assert _deterministic_plan(query, columns) is None
