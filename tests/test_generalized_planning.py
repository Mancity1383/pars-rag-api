from __future__ import annotations

import pytest

from src.rag.retrieval.semantic_layer import (
    GLOBAL_SEMANTIC_REGISTRY,
    SemanticRelationship,
)
from src.rag.retrieval.text_to_sql import (
    SchemaColumn,
    SpreadsheetSource,
    _deterministic_plan,
    _linked_value_filters,
    looks_like_text_to_sql_query,
    route_text_to_sql_query,
)
from src.rag.retrieval.text_to_sql.models import SQLFilterPlan, TextToSQLPlan
from src.rag.retrieval.text_to_sql.plan_validator import (
    canonicalize_plan_filter_values,
)
from src.rag.retrieval.text_to_sql_schema_context import (
    build_text_to_sql_schema_context,
)

pytestmark = pytest.mark.unit


def test_router_delegates_nonempty_spreadsheet_requests_to_llm(generic_columns):
    assert looks_like_text_to_sql_query("show all rows", generic_columns)
    assert looks_like_text_to_sql_query("average Amount", generic_columns)
    decision = route_text_to_sql_query(
        "average response time of an unrelated service",
        generic_columns,
    )
    assert decision.disposition == "llm_required"


def test_router_accepts_colloquial_persian_column_reference():
    columns = [
        SchemaColumn(
            "تغییردهنده وضعیت",
            "تغییردهنده وضعیت",
            10,
            samples=["810240 - کاربر نمونه"],
        )
    ]
    assert looks_like_text_to_sql_query(
        "چند تا از سطرها تغییر دهنده وضعیتشون کاربر نمونه بوده",
        columns,
    )


def test_explicit_text_to_sql_request_overrides_only_the_router_gate(generic_columns):
    assert looks_like_text_to_sql_query(
        "از texttosql استفاده کن و این درخواست را برنامه‌ریزی کن",
        generic_columns,
    )


def test_router_bypasses_colloquial_and_english_requests(generic_columns):
    for query in (
        "اطلاعات محصول بدون sql لطفاً",
        "این سوال رو دیتابیس نخون و فقط متنی جواب بده",
        "اس کیو ال نزن فقط راگ",
        "don't use database for this query",
        "skip sql and use vector search",
    ):
        decision = route_text_to_sql_query(query, generic_columns)
        assert decision.disposition == "reject"
        assert decision.reason == "user_bypassed_text_to_sql"


def test_router_sends_colloquial_list_question_to_llm(generic_columns):
    decision = route_text_to_sql_query(
        "کدام رکوردها وضعیتشان بایگانی شده است؟",
        generic_columns,
    )
    assert decision.disposition == "llm_required"


def test_router_leaves_non_relational_classification_to_llm(
    generic_columns,
):
    decision = route_text_to_sql_query(
        "یک شعر کوتاه درباره بهار بنویس",
        generic_columns,
    )
    assert decision.disposition == "llm_required"


def test_router_rejects_oversized_query_before_llm(monkeypatch, generic_columns):
    from src.rag.retrieval.text_to_sql import router

    monkeypatch.setitem(router.appConfig, "text_to_sql_max_query_chars", 16)
    decision = route_text_to_sql_query("x" * 17, generic_columns)
    assert decision.disposition == "reject"
    assert decision.reason == "query_too_long"


def test_router_rejects_invalid_schema_before_llm():
    columns = [SchemaColumn(normalized="", name="", value_count=1)]
    decision = route_text_to_sql_query("show rows", columns)
    assert decision.disposition == "reject"
    assert decision.reason == "invalid_spreadsheet_schema"


def test_explicit_comparison_is_schema_driven(generic_columns):
    plan = _deterministic_plan(
        "show rows where Amount is greater than 15",
        generic_columns,
    )
    assert plan is not None
    assert plan.intent == "comparison"
    assert plan.filters[-1].column == "Amount"
    assert plan.filters[-1].operator == "gt"


def test_explicit_aggregate_is_schema_driven(generic_columns):
    plan = _deterministic_plan(
        "average Amount group by Category",
        generic_columns,
    )
    assert plan is not None
    assert plan.metrics[0].ad_hoc.operation == "avg"
    assert plan.metrics[0].ad_hoc.column == "Amount"
    assert plan.group_by == ["Category"]


def test_deterministic_aggregate_uses_having_and_explicit_sort_direction(
    generic_columns,
):
    plan = _deterministic_plan(
        "sum Amount group by Category greater than 10 sorted descending",
        generic_columns,
    )

    assert plan is not None
    assert plan.having[0].metric_alias == "result"
    assert plan.having[0].operator == "gt"
    assert plan.having[0].value == 10
    assert plan.order_by[0].column == "result"
    assert plan.order_by[0].direction == "desc"


def test_deterministic_aggregate_combines_all_compatible_sources(generic_columns):
    profiles = {column.normalized: column for column in generic_columns}
    sources = [
        SpreadsheetSource(
            "s1", "d1", "a.xlsx", "Data", "Data:1", set(profiles), profiles
        ),
        SpreadsheetSource(
            "s2", "d2", "b.xlsx", "Data", "Data:1", set(profiles), profiles
        ),
    ]

    plan = _deterministic_plan("sum Amount across all files", generic_columns, sources)

    assert plan is not None
    assert plan.combine_sources is True
    assert plan.source_keys == []


def test_schema_context_exposes_only_approved_join_relationships(generic_columns):
    profiles = {column.normalized: column for column in generic_columns}
    sources = [
        SpreadsheetSource(
            "left", "d1", "left.xlsx", "Data", "Data:1", set(profiles), profiles
        ),
        SpreadsheetSource(
            "right", "d2", "right.xlsx", "Data", "Data:1", set(profiles), profiles
        ),
    ]
    GLOBAL_SEMANTIC_REGISTRY.relationships["left_right_key"] = SemanticRelationship(
        id="left_right_key",
        left_source_id="left",
        right_source_id="right",
        left_key_ids=["record key"],
        right_key_ids=["record key"],
        cardinality="1:N",
        status="approved",
        left_grain="one row per record key",
        right_grain="many rows per record key",
        fanout_policy="safe",
    )

    context = build_text_to_sql_schema_context(
        "p1", generic_columns, sources, "join them"
    )

    assert context["capabilities"]["joins"] is True
    assert context["approved_relationships"] == [
        {
            "id": "left_right_key",
            "left_source_key": "left",
            "right_source_key": "right",
            "left_columns": ["record key"],
            "right_columns": ["record key"],
            "cardinality": "1:N",
            "fanout_policy": "safe",
        }
    ]


def test_schema_context_never_truncates_executable_column_identifiers():
    long_identifier = "نام پروژه / " + ("عنوان طولانی " * 12).strip()
    column = SchemaColumn(long_identifier, long_identifier, 3, samples=["نمونه"])
    source = SpreadsheetSource(
        "source",
        "document",
        "projects.xlsx",
        "Sheet1",
        "Sheet1:1",
        {long_identifier},
        {long_identifier: column},
    )

    context = build_text_to_sql_schema_context(
        "project", [column], [source], "پروژه‌ها را نمایش بده"
    )

    assert context["columns"][0]["normalized"] == long_identifier
    assert context["columns"][0]["name"] == long_identifier
    assert context["sources"][0]["columns"] == [long_identifier]


def test_complete_categorical_dictionary_resolves_near_exact_filter_value():
    column = SchemaColumn(
        normalized="مقطع پذیرش",
        name="مقطع پذیرش",
        value_count=13,
        distinct_count=2,
        total_rows=13,
        samples=["دکتری", "کارشناسی ارشد"],
    )
    plan = TextToSQLPlan(
        intent="list",
        confidence=0.95,
        select_columns=["مقطع پذیرش"],
        filters=[
            SQLFilterPlan(column="مقطع پذیرش", operator="eq", value="دکترا")
        ],
    )

    canonical, resolutions = canonicalize_plan_filter_values(plan, [column])

    assert canonical.filters[0].value == "دکتری"
    assert plan.filters[0].value == "دکترا"
    assert resolutions == [
        {
            "column": "مقطع پذیرش",
            "original": "دکترا",
            "resolved": "دکتری",
        }
    ]


def test_incomplete_categorical_dictionary_never_guesses_filter_value():
    column = SchemaColumn(
        normalized="وضعیت",
        name="وضعیت",
        value_count=20,
        distinct_count=10,
        total_rows=20,
        samples=["تکمیل شده", "در انتظار", "رد شده"],
    )
    plan = TextToSQLPlan(
        intent="list",
        confidence=0.95,
        filters=[SQLFilterPlan(column="وضعیت", operator="eq", value="تکمیل شد")],
    )

    canonical, resolutions = canonicalize_plan_filter_values(plan, [column])

    assert canonical.filters[0].value == "تکمیل شد"
    assert resolutions == []


def test_ambiguous_sample_value_is_not_guessed():
    from src.rag.retrieval.text_to_sql import SchemaColumn

    columns = [
        SchemaColumn("left status", "Left Status", 2, samples=["Open"]),
        SchemaColumn("right status", "Right Status", 2, samples=["Open"]),
    ]
    assert _linked_value_filters("show Open rows", columns) == []
