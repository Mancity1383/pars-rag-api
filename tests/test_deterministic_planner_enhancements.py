"""Coverage for deterministic planner grammar, matching, dates, and constraints."""

from __future__ import annotations

from datetime import datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.rag.retrieval.text_to_sql.deterministic.constraints import (
    select_unique_plan,
)
from src.rag.retrieval.text_to_sql.deterministic.dates import explicit_date_range
from src.rag.retrieval.text_to_sql.deterministic.matching import (
    indexed_literal_matches,
)
from src.rag.retrieval.text_to_sql.deterministic.numeric import (
    normalize_number_phrases,
    parse_number_phrase,
)
from src.rag.retrieval.text_to_sql.deterministic_planner import _deterministic_plan
from src.rag.retrieval.text_to_sql.models import SchemaColumn, TextToSQLPlan

pytestmark = [pytest.mark.unit]


def _numeric_column(normalized: str = "مبلغ", name: str = "Amount") -> SchemaColumn:
    return SchemaColumn(
        normalized=normalized,
        name=name,
        value_count=100,
        numeric_count=100,
    )


def _date_column() -> SchemaColumn:
    return SchemaColumn(
        normalized="تاریخ عضویت",
        name="JoinedAt",
        value_count=100,
        date_count=100,
    )


@pytest.mark.parametrize(
    ("phrase", "expected"),
    (
        ("بیست و پنج", "25"),
        ("دو میلیون و سیصد هزار", "2300000"),
        ("two hundred and forty five", "245"),
        ("پنجاه درصد", "50%"),
    ),
)
def test_number_grammar_parses_supported_compound_values(phrase, expected):
    assert parse_number_phrase(phrase) == expected


@pytest.mark.parametrize("phrase", ("دو سه", "twenty thirty", "هزار میلیون"))
def test_number_grammar_rejects_malformed_compositions(phrase):
    assert parse_number_phrase(phrase) is None


@settings(max_examples=30, deadline=None, derandomize=True)
@given(separator=st.sampled_from((" و ", "  و  ", "\u200cو\u200c")))
def test_number_grammar_handles_persian_spacing_variants(separator):
    assert parse_number_phrase(f"بیست{separator}پنج") == "25"


def test_compound_word_limit_drives_ranking_plan():
    plan = _deterministic_plan(
        "بیست و پنج رکورد با بیشترین مبلغ",
        [_numeric_column()],
    )
    assert plan is not None
    assert plan.limit == 25
    assert plan.order_by[0].column == "Amount"


@pytest.mark.parametrize(
    ("query", "value"),
    (
        ("فهرست مبلغ بیشتر از بیست و پنج هزار", "25000"),
        ("فهرست مبلغ بیشتر از پنجاه درصد", "50%"),
    ),
)
def test_compound_numbers_drive_comparison_filters(query, value):
    plan = _deterministic_plan(query, [_numeric_column()])
    assert plan is not None
    assert plan.filters[0].operator == "gt"
    assert plan.filters[0].value == value


def test_jalali_named_month_range_is_converted_without_guessing():
    plan = _deterministic_plan(
        "فهرست تاریخ عضویت از ۲۰ مرداد ۱۴۰۵ تا ۲۵ مرداد ۱۴۰۵",
        [_date_column()],
    )
    assert plan is not None
    assert plan.filters[0].value == "2026-08-11"
    assert plan.filters[0].second_value == "2026-08-16"


def test_relative_range_uses_an_explicit_reference_clock():
    assert explicit_date_range(
        "from yesterday to today",
        reference=datetime(2026, 8, 20, 12, 0, 0),
    ) == ("2026-08-19", "2026-08-20")


def test_aho_cue_index_respects_word_boundaries():
    assert indexed_literal_matches("topology top", ("top",)) == (((9, 12), "top"),)


def test_unique_schema_typo_is_grounded_but_tied_typo_is_rejected():
    query = "فهرست مبلع بیشتر از 100"
    unique = _deterministic_plan(query, [_numeric_column()])
    assert unique is not None
    assert unique.filters[0].column == "Amount"

    tied_columns = [
        _numeric_column("مبلغ", "Amount"),
        _numeric_column("مطلع", "Notice"),
    ]
    assert _deterministic_plan(query, tied_columns) is None
    assert _deterministic_plan(query, list(reversed(tied_columns))) is None


def test_z3_gate_accepts_one_semantic_model_only():
    plan = TextToSQLPlan(intent="list", select_columns=["Item"], limit=10)
    alternative = TextToSQLPlan(intent="list", select_columns=["Item"], limit=20)
    assert select_unique_plan((plan, plan.model_copy(deep=True))) == plan
    assert select_unique_plan((plan, alternative)) is None


def test_number_phrase_normalization_preserves_non_numeric_text():
    assert normalize_number_phrases("مبلغ بیشتر از پنجاه درصد") == ("مبلغ بیشتر از 50%")


def test_deterministic_planner_benchmark(benchmark):
    column = _numeric_column()
    plan = benchmark.pedantic(
        _deterministic_plan,
        args=("فهرست مبلغ بیشتر از بیست و پنج هزار", [column]),
        iterations=10,
        rounds=5,
    )
    assert plan is not None
    assert plan.filters[0].value == "25000"
