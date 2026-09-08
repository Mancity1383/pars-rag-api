"""Adversarial safety and semantic-completeness tests for the deterministic planner.

All schemas and values are synthetic.  These tests intentionally prefer delegation
(``None``) over a plan that drops or guesses part of the user's request.
"""

from __future__ import annotations

import pytest

from src.rag.retrieval.text_to_sql.deterministic_planner import _deterministic_plan
from src.rag.retrieval.text_to_sql.models import SchemaColumn, SpreadsheetSource

pytestmark = pytest.mark.unit


@pytest.fixture
def safety_columns() -> list[SchemaColumn]:
    return [
        SchemaColumn(normalized="record id", name="Record ID", samples=["R-001"]),
        SchemaColumn(
            normalized="category", name="Category", samples=["Alpha", "Beta"]
        ),
        SchemaColumn(normalized="status", name="Status", samples=["Open", "Closed"]),
        SchemaColumn(
            normalized="order status", name="Order Status", samples=["Pending"]
        ),
        SchemaColumn(
            normalized="amount", name="Amount", value_count=20, numeric_count=20
        ),
        SchemaColumn(
            normalized="tax", name="Tax", value_count=20, numeric_count=20
        ),
        SchemaColumn(
            normalized="created at", name="Created At", value_count=20, date_count=20
        ),
    ]


@pytest.fixture
def safety_sources(safety_columns) -> list[SpreadsheetSource]:
    profiles = {column.normalized: column for column in safety_columns}
    return [
        SpreadsheetSource(
            key="alpha_source",
            document_id="doc-alpha",
            filename="alpha.xlsx",
            sheet_name="Data",
            table_id="alpha-table",
            columns=set(profiles),
            profiles=profiles,
        ),
        SpreadsheetSource(
            key="beta_source",
            document_id="doc-beta",
            filename="beta.xlsx",
            sheet_name="Data",
            table_id="beta-table",
            columns=set(profiles),
            profiles=profiles,
        ),
    ]


def test_exact_column_does_not_expand_to_overlapping_column(safety_columns):
    plan = _deterministic_plan("show Status", safety_columns)

    assert plan is not None
    assert plan.select_columns == ["Status"]


def test_ambiguous_partial_column_reference_delegates():
    columns = [
        SchemaColumn(normalized="order status", name="Order Status"),
        SchemaColumn(
            normalized="order amount",
            name="Order Amount",
            value_count=10,
            numeric_count=10,
        ),
    ]

    assert _deterministic_plan("show order", columns) is None


def test_ambiguous_aggregate_metric_delegates():
    columns = [
        SchemaColumn(
            normalized="total amount",
            name="Total Amount",
            value_count=10,
            numeric_count=10,
        ),
        SchemaColumn(
            normalized="total tax",
            name="Total Tax",
            value_count=10,
            numeric_count=10,
        ),
    ]

    assert _deterministic_plan("sum total", columns) is None


def test_schema_order_does_not_change_exact_metric_choice():
    amount = SchemaColumn(
        normalized="amount", name="Amount", value_count=10, numeric_count=10
    )
    tax_amount = SchemaColumn(
        normalized="tax amount", name="Tax Amount", value_count=10, numeric_count=10
    )

    for columns in ([amount, tax_amount], [tax_amount, amount]):
        plan = _deterministic_plan("sum Amount", list(columns))
        assert plan is not None
        assert plan.metrics[0].ad_hoc.column == "Amount"


@pytest.mark.parametrize(
    "query",
    [
        "sum and average Amount",
        "مجموع و میانگین مبلغ",
    ],
)
def test_multiple_aggregate_operations_delegate(query):
    columns = [
        SchemaColumn(
            normalized="amount", name="Amount", value_count=10, numeric_count=10
        ),
        SchemaColumn(
            normalized="مبلغ", name="مبلغ", value_count=10, numeric_count=10
        ),
    ]

    assert _deterministic_plan(query, columns) is None


def test_count_requires_a_grounded_dataset_target(safety_columns):
    assert _deterministic_plan("how many days remain until 2027", safety_columns) is None


def test_numeric_filter_value_does_not_become_row_limit(safety_columns):
    plan = _deterministic_plan(
        "show rows where Amount is greater than 5", safety_columns
    )

    assert plan is not None
    assert plan.filters[-1].column == "Amount"
    assert plan.filters[-1].value == "5"
    assert plan.limit == 100


def test_explicit_top_n_is_kept_separate_from_filter_value(safety_columns):
    plan = _deterministic_plan(
        "show top 5 rows where Amount is greater than 10", safety_columns
    )

    assert plan is not None
    assert plan.filters[-1].value == "10"
    assert plan.limit == 5


def test_unresolved_grouping_dimension_delegates(safety_columns):
    assert _deterministic_plan("sum Amount group by Unknown", safety_columns) is None


def test_multiple_metrics_without_explicit_computation_delegate(safety_columns):
    assert _deterministic_plan("sum Amount and Tax", safety_columns) is None


@pytest.mark.parametrize(
    "query",
    [
        "show difference between Amount and Tax greater than 10",
        "show difference between Amount and Tax group by Category",
        (
            "show difference between Amount and Tax from "
            "2026-01-01 to 2026-02-01"
        ),
    ],
)
def test_computed_expression_with_unsupported_extra_semantics_delegates(
    query, safety_columns
):
    assert _deterministic_plan(query, safety_columns) is None


def test_two_dates_without_range_connector_do_not_invent_between_filter(
    safety_columns,
):
    query = "show Created At 2026-01-01 and 2026-02-01"
    assert _deterministic_plan(query, safety_columns) is None


def test_explicit_date_range_is_planned(safety_columns):
    plan = _deterministic_plan(
        "show rows where Created At is between 2026-01-01 and 2026-02-01",
        safety_columns,
    )

    assert plan is not None
    assert plan.filters[-1].column == "Created At"
    assert plan.filters[-1].operator == "between"
    assert plan.filters[-1].value == "2026-01-01"
    assert plan.filters[-1].second_value == "2026-02-01"


def test_date_range_plus_numeric_comparison_delegates(safety_columns):
    query = (
        "show rows where Created At is between 2026-01-01 and 2026-02-01 "
        "and Amount is greater than 10"
    )
    assert _deterministic_plan(query, safety_columns) is None


def test_unknown_filter_value_is_not_silently_dropped(safety_columns):
    assert (
        _deterministic_plan("show rows where Category is Gamma", safety_columns)
        is None
    )


def test_unknown_aggregate_filter_is_not_silently_dropped(safety_columns):
    assert (
        _deterministic_plan(
            "sum Amount where Category equals Gamma",
            safety_columns,
        )
        is None
    )


@pytest.mark.parametrize(("operation", "expected"), [("maximum", "max"), ("minimum", "min")])
def test_scalar_extreme_question_uses_aggregate_not_ranking(
    safety_columns,
    operation,
    expected,
):
    plan = _deterministic_plan(f"What is the {operation} Amount?", safety_columns)

    assert plan is not None
    assert plan.intent == "aggregate"
    assert plan.metrics[0].ad_hoc.operation == expected
    assert plan.metrics[0].ad_hoc.column == "Amount"


def test_exact_sample_filter_remains_supported(safety_columns):
    plan = _deterministic_plan("show rows where Category is Alpha", safety_columns)

    assert plan is not None
    assert len(plan.filters) == 1
    assert plan.filters[0].column == "Category"
    assert plan.filters[0].operator == "eq"
    assert plan.filters[0].value == "Alpha"


def test_cross_column_or_filter_delegates(safety_columns):
    query = "show rows where Category is Alpha or Status is Open"
    assert _deterministic_plan(query, safety_columns) is None


def test_same_column_alternatives_compile_to_one_in_filter(safety_columns):
    plan = _deterministic_plan(
        "show rows where Category is Alpha or Beta", safety_columns
    )

    assert plan is not None
    assert len(plan.filters) == 1
    assert plan.filters[0].column == "Category"
    assert plan.filters[0].operator == "in"
    assert plan.filters[0].values == ["Alpha", "Beta"]


def test_negated_sample_filter_delegates(safety_columns):
    assert (
        _deterministic_plan("show rows where Category is not Alpha", safety_columns)
        is None
    )


def test_aggregate_row_filter_is_not_misread_as_having(safety_columns):
    query = "sum Amount group by Category where Amount is greater than 10"
    assert _deterministic_plan(query, safety_columns) is None


def test_scalar_aggregate_comparison_delegates(safety_columns):
    assert _deterministic_plan("sum Amount greater than 10", safety_columns) is None


def test_multiple_numeric_comparison_clauses_delegate(safety_columns):
    query = "show rows where Amount is greater than 10 and Tax is less than 5"
    assert _deterministic_plan(query, safety_columns) is None


def test_reversed_symbolic_comparison_is_inverted(safety_columns):
    plan = _deterministic_plan("show rows where 10 < Amount", safety_columns)

    assert plan is not None
    assert plan.filters[-1].column == "Amount"
    assert plan.filters[-1].operator == "gt"
    assert plan.filters[-1].value == "10"


@pytest.mark.parametrize(
    "query",
    [
        "show sum and average Amount",
        "show highest and lowest Amount",
    ],
)
def test_list_cue_does_not_hide_ambiguous_aggregate(query, safety_columns):
    assert _deterministic_plan(query, safety_columns) is None


def test_multiple_computation_operations_delegate(safety_columns):
    query = "show difference and ratio between Amount and Tax"
    assert _deterministic_plan(query, safety_columns) is None


def test_conflicting_order_directions_delegate(safety_columns):
    query = "sum Amount group by Category ascending and descending"
    assert _deterministic_plan(query, safety_columns) is None


def test_one_comparison_cannot_guess_between_two_numeric_columns(safety_columns):
    query = "show rows where Amount and Tax are greater than 10"
    assert _deterministic_plan(query, safety_columns) is None


def test_one_date_range_cannot_guess_between_two_date_columns(safety_columns):
    columns = [
        *safety_columns,
        SchemaColumn(
            normalized="updated at",
            name="Updated At",
            value_count=20,
            date_count=20,
        ),
    ]
    query = (
        "show Created At and Updated At between 2025/01/01 and 2025/01/31"
    )
    assert _deterministic_plan(query, columns) is None


@pytest.mark.parametrize(
    "query",
    [
        "show rows where Category is Alpha or Amount is greater than 10",
        (
            "show rows where Category is Alpha or Created At "
            "between 2025/01/01 and 2025/01/31"
        ),
    ],
)
def test_disjunction_is_not_compiled_as_conjunction(query, safety_columns):
    assert _deterministic_plan(query, safety_columns) is None


def test_multiple_samples_require_an_explicit_alternative_cue(safety_columns):
    query = "show rows where Category is Alpha and Beta"
    assert _deterministic_plan(query, safety_columns) is None


@pytest.mark.parametrize(
    "query",
    [
        "show rows where Category isn't Alpha",
        "show rows excluding Category Alpha",
        "Category برابر Alpha نیست را نشان بده",
    ],
)
def test_additional_negation_forms_delegate(query, safety_columns):
    assert _deterministic_plan(query, safety_columns) is None


def test_unhandled_plain_list_sort_delegates(safety_columns):
    assert _deterministic_plan("show Amount ascending", safety_columns) is None


def test_multiple_grouping_dimensions_delegate(safety_columns):
    query = "sum Amount group by Category and Status"
    assert _deterministic_plan(query, safety_columns) is None


def test_multiple_date_ranges_delegate(safety_columns):
    query = (
        "show Created At between 2025/01/01 and 2025/01/31 or "
        "between 2025/02/01 and 2025/02/28"
    )
    assert _deterministic_plan(query, safety_columns) is None


def test_unconsumed_numeric_literal_delegates(safety_columns):
    query = "show rows where Amount is greater than 10 and 20"
    assert _deterministic_plan(query, safety_columns) is None


@pytest.mark.parametrize(
    "query",
    [
        "show median Amount",
        "show variance of Amount",
        "show distinct count of Category",
    ],
)
def test_unsupported_analytic_intent_is_not_silently_dropped(
    query,
    safety_columns,
):
    assert _deterministic_plan(query, safety_columns) is None


@pytest.mark.parametrize(
    "query",
    [
        "show Category across all files",
        "show rows across all files where Amount is greater than 10",
    ],
)
def test_combine_all_sources_is_preserved_on_nonaggregate_plans(
    query, safety_columns, safety_sources
):
    plan = _deterministic_plan(query, safety_columns, safety_sources)

    assert plan is not None
    assert plan.combine_sources is True
    assert plan.source_keys == []


def test_every_emitted_reference_is_schema_grounded(safety_columns):
    valid_names = {column.name for column in safety_columns}
    accepted_queries = [
        "show Status",
        "show rows where Category is Alpha",
        "average Amount group by Category",
        "show top 5 rows where Amount is greater than 10",
        "difference between Amount and Tax",
    ]

    for query in accepted_queries:
        plan = _deterministic_plan(query, safety_columns)
        assert plan is not None, query
        computed_aliases = {field.alias for field in plan.computed_fields}
        references = (set(plan.select_columns) - computed_aliases) | set(plan.group_by)
        references.update(item.column for item in plan.filters)
        references.update(
            item.column for item in plan.order_by if item.column != "result"
        )
        references.update(
            metric.ad_hoc.column
            for metric in plan.metrics
            if metric.ad_hoc and metric.ad_hoc.column
        )
        for field in plan.computed_fields:
            references.update((field.left_column, field.right_column))
        assert references <= valid_names, (query, references - valid_names)
