"""Evaluation and benchmark suite for Persian deterministic Text-to-SQL planner.

Tests diverse categories:
1. Aggregations with Persian synonyms
2. Group By with Persian relational markers
3. Colloquial action verbs and entity profile lookups
4. Persian numerical ranges and boundary comparisons
5. Argmax/Argmin, Top-N rankings, and explicit sort orders
6. Two-column computed fields (difference, ratio, pct change)
7. Multi-source file combining
8. Ambiguous / out-of-scope negative safety checks (safe delegation to LLM)
"""

from __future__ import annotations

import time

import pytest

from src.rag.retrieval.text_to_sql.deterministic_planner import _deterministic_plan
from src.rag.retrieval.text_to_sql.models import SchemaColumn, SpreadsheetSource

pytestmark = [pytest.mark.unit, pytest.mark.persian]


@pytest.fixture
def eval_schema():
    columns = [
        SchemaColumn(name="نام", normalized="نام", samples=["علی", "رضا", "مریم", "سارا"]),
        SchemaColumn(name="شهر", normalized="شهر", samples=["تهران", "مشهد", "شیراز", "اصفهان"]),
        SchemaColumn(name="شعبه", normalized="شعبه", samples=["مرکزی", "شمال", "جنوب"]),
        SchemaColumn(name="استان", normalized="استان", samples=["تهران", "خراسان", "فارس"]),
        SchemaColumn(name="رشته", normalized="رشته", samples=["کامپیوتر", "مکانیک", "صنایع"]),
        SchemaColumn(name="سن", normalized="سن", numeric_count=100, value_count=100),
        SchemaColumn(name="درآمد", normalized="درآمد", numeric_count=100, value_count=100),
        SchemaColumn(name="هزینه", normalized="هزینه", numeric_count=100, value_count=100),
        SchemaColumn(name="فروش", normalized="فروش", numeric_count=100, value_count=100),
        SchemaColumn(name="کارکرد", normalized="کارکرد", numeric_count=100, value_count=100),
        SchemaColumn(name="تراکنش", normalized="تراکنش", numeric_count=100, value_count=100),
        SchemaColumn(name="مبلغ", normalized="مبلغ", numeric_count=100, value_count=100),
        SchemaColumn(name="امتیاز", normalized="امتیاز", numeric_count=100, value_count=100),
        SchemaColumn(name="قیمت", normalized="قیمت", numeric_count=100, value_count=100),
        SchemaColumn(name="نمره", normalized="نمره", numeric_count=100, value_count=100),
        SchemaColumn(name="سرمایه", normalized="سرمایه", numeric_count=100, value_count=100),
        SchemaColumn(name="سود", normalized="سود", numeric_count=100, value_count=100),
        SchemaColumn(name="هدف", normalized="هدف", numeric_count=100, value_count=100),
        SchemaColumn(name="تاریخ_عضویت", normalized="تاریخ عضویت", date_count=100, value_count=100),
    ]
    sources = [
        SpreadsheetSource(
            key="file1",
            document_id="doc1",
            filename="data_2025.xlsx",
            sheet_name="Main",
            table_id="",
            columns={c.name for c in columns},
            profiles={c.name: c for c in columns},
        ),
        SpreadsheetSource(
            key="file2",
            document_id="doc2",
            filename="data_2026.xlsx",
            sheet_name="Main",
            table_id="",
            columns={c.name for c in columns},
            profiles={c.name: c for c in columns},
        ),
    ]
    return columns, sources


def test_eval_aggregations(eval_schema):
    columns, sources = eval_schema
    test_cases = [
        # (Query, Expected Intent, Expected Metric Op, Expected Metric Col)
        ("معدل درآمد کاربران را حساب کن", "aggregate", "avg", "درآمد"),
        ("متوسط فروش شعب چقدر است", "aggregate", "avg", "فروش"),
        ("حاصل جمع کارکرد شعب", "aggregate", "sum", "کارکرد"),
        ("جمع کل مبالغ", "aggregate", "sum", "مبلغ"),
        ("شمارش تراکنش ها", "aggregate", "count", None),
        ("تعداد ردیف های ثبت شده", "aggregate", "count", None),
        ("چند تا رکورد داریم", "aggregate", "count", None),
        ("مجموع سود به دست آمده", "aggregate", "sum", "سود"),
    ]
    for query, expected_intent, expected_op, expected_col in test_cases:
        plan = _deterministic_plan(query, columns, sources)
        assert plan is not None, f"Failed to plan query: {query}"
        assert plan.intent == expected_intent, f"Wrong intent for {query}: got {plan.intent}"
        assert len(plan.metrics) == 1
        assert plan.metrics[0].ad_hoc.operation == expected_op, f"Wrong op for {query}"
        assert plan.metrics[0].ad_hoc.column == expected_col, f"Wrong col for {query}"


def test_eval_group_by_aggregations(eval_schema):
    columns, sources = eval_schema
    test_cases = [
        # (Query, Expected Op, Expected Col, Expected Group Col)
        ("مجموع فروش به تفکیک استان", "sum", "فروش", "استان"),
        ("میانگین سن بر اساس شهر", "avg", "سن", "شهر"),
        ("تعداد افراد برای هر شعبه", "count", None, "شعبه"),
        ("معدل نمرات بر حسب رشته", "avg", "نمره", "رشته"),
        ("جمع هزینه به ازای هر شعبه", "sum", "هزینه", "شعبه"),
        ("متوسط درآمد تفکیک شده بر اساس شهر", "avg", "درآمد", "شهر"),
    ]
    for query, expected_op, expected_col, expected_grp in test_cases:
        plan = _deterministic_plan(query, columns, sources)
        assert plan is not None, f"Failed to plan query: {query}"
        assert plan.intent == "aggregate"
        assert plan.metrics[0].ad_hoc.operation == expected_op
        assert plan.metrics[0].ad_hoc.column == expected_col
        assert plan.group_by == [expected_grp], f"Wrong group_by for {query}: got {plan.group_by}"


def test_eval_colloquial_lookups_and_profiles(eval_schema):
    columns, sources = eval_schema
    test_cases = [
        # (Query, Expected Intent, Expected Filter Col, Expected Filter Val, Is Profile)
        ("مشخصات کامل علی رو نشون بده", "lookup", "نام", "علی", True),
        ("اطلاعات رضا رو بیار", "lookup", "نام", "رضا", True),
        ("رکورد مریم رو در بیار", "lookup", "نام", "مریم", True),
        ("پروفایل سارا رو برگردون", "lookup", "نام", "سارا", True),
        ("لیست افراد شهر تهران را استخراج کن", "lookup", "شهر", "تهران", False),
        ("شعبه های شهر شیراز را پیدا کن", "lookup", "شهر", "شیراز", False),
    ]
    for query, expected_intent, exp_col, exp_val, is_profile in test_cases:
        plan = _deterministic_plan(query, columns, sources)
        assert plan is not None, f"Failed to plan query: {query}"
        assert plan.intent == expected_intent
        assert len(plan.filters) == 1
        assert plan.filters[0].column == exp_col
        assert plan.filters[0].value == exp_val
        if is_profile:
            assert plan.select_columns == []


def test_eval_numeric_ranges_and_comparisons(eval_schema):
    columns, sources = eval_schema
    test_cases = [
        # (Query, Expected Col, Expected Op, Expected Val, Expected Val2)
        ("افراد با سن از ۲۵ تا ۴۵", "سن", "between", "25", "45"),
        ("مبالغ بین ۱۰۰۰۰ و ۵۰۰۰۰", "مبلغ", "between", "10000", "50000"),
        ("سن ۲۰ الی ۳۵ سال", "سن", "between", "20", "35"),
        ("کاربران با حداقل امتیاز ۵۰", "امتیاز", "gte", "50", None),
        ("افراد با دست کم سن ۳۰", "سن", "gte", "30", None),
        ("محصولات با حداکثر قیمت ۲۰۰۰", "قیمت", "lte", "2000", None),
        ("فروش های بیشتر از ۱۰۰۰", "فروش", "gt", "1000", None),
        ("تراکنش های کمتر از ۵۰۰", "تراکنش", "lt", "500", None),
    ]
    for query, exp_col, exp_op, exp_val, exp_val2 in test_cases:
        plan = _deterministic_plan(query, columns, sources)
        assert plan is not None, f"Failed to plan query: {query}"
        assert plan.intent == "comparison"
        assert len(plan.filters) >= 1
        f = plan.filters[0]
        assert f.column == exp_col, f"Wrong column for {query}: got {f.column}"
        assert f.operator == exp_op, f"Wrong op for {query}: got {f.operator}"
        assert f.value == exp_val, f"Wrong value for {query}: got {f.value}"
        assert f.second_value == exp_val2, f"Wrong second_value for {query}: got {f.second_value}"


def test_eval_argmax_argmin_and_rankings(eval_schema):
    columns, sources = eval_schema
    test_cases = [
        # (Query, Expected Col, Expected Direction, Expected Limit)
        ("بیشترین فروش رو بیار", "فروش", "desc", 1),
        ("بالاترین درآمد را نشون بده", "درآمد", "desc", 1),
        ("کمترین سن را استخراج کن", "سن", "asc", 1),
        ("پایین ترین نمره رو بده", "نمره", "asc", 1),
        ("۵ نفر با بیشترین امتیاز", "امتیاز", "desc", 5),
        ("۱۰ تراکنش با کمترین مبلغ", "مبلغ", "asc", 10),
    ]
    for query, exp_col, exp_dir, exp_limit in test_cases:
        plan = _deterministic_plan(query, columns, sources)
        assert plan is not None, f"Failed to plan query: {query}"
        assert plan.intent == "list"
        assert len(plan.order_by) == 1
        assert plan.order_by[0].column == exp_col
        assert plan.order_by[0].direction == exp_dir
        assert plan.limit == exp_limit


def test_eval_computed_fields(eval_schema):
    columns, sources = eval_schema
    test_cases = [
        # (Query, Expected Op, Expected Left, Expected Right)
        ("تفاضل درآمد و هزینه", "difference", "درآمد", "هزینه"),
        ("اختلاف درآمد و هزینه را حساب کن", "difference", "درآمد", "هزینه"),
        ("نسبت سود به سرمایه", "ratio", "سود", "سرمایه"),
        ("درصد تغییر فروش و هدف", "percentage_change", "فروش", "هدف"),
    ]
    for query, exp_op, exp_left, exp_right in test_cases:
        plan = _deterministic_plan(query, columns, sources)
        assert plan is not None, f"Failed to plan query: {query}"
        assert plan.intent == "comparison"
        assert len(plan.computed_fields) == 1
        c = plan.computed_fields[0]
        assert c.operation == exp_op
        assert c.left_column == exp_left
        assert c.right_column == exp_right


def test_eval_multi_source_combining(eval_schema):
    columns, sources = eval_schema
    plan = _deterministic_plan("مجموع فروش در تمام فایل ها", columns, sources)
    assert plan is not None
    assert plan.combine_sources is True
    assert plan.metrics[0].ad_hoc.operation == "sum"
    assert plan.metrics[0].ad_hoc.column == "فروش"


def test_eval_conservative_negative_safety_checks(eval_schema):
    columns, sources = eval_schema
    ambiguous_or_unsupported = [
        "بهترین استراتژی برای فروش چیست؟",  # General QA
        "چرا سود کاهش یافته است؟",  # Causal reasoning
        "فروشندگان برتر بر اساس تفاضل سود و هزینه",  # Ranking of computed field (delegates to LLM)
        "پیش بینی فروش برای ماه بعد",  # Forecasting
        "اطلاعات ناموجود در دیتابیس",  # Non-grounded query
    ]
    for query in ambiguous_or_unsupported:
        plan = _deterministic_plan(query, columns, sources)
        assert plan is None, f"Query should be safely delegated to LLM: {query}"


def test_eval_benchmark_execution_speed(eval_schema):
    columns, sources = eval_schema
    queries = [
        "معدل درآمد کاربران را حساب کن",
        "مجموع فروش به تفکیک استان",
        "مشخصات کامل علی رو نشون بده",
        "افراد با سن از ۲۵ تا ۴۵",
        "۵ نفر با بیشترین امتیاز",
        "تفاضل درآمد و هزینه",
        "مجموع فروش در تمام فایل ها",
    ]
    # Warmup cache
    for q in queries:
        _deterministic_plan(q, columns, sources)

    start = time.perf_counter()
    for _ in range(50):
        for q in queries:
            _deterministic_plan(q, columns, sources)
    elapsed = time.perf_counter() - start
    avg_latency_ms = (elapsed / (50 * len(queries))) * 1000
    assert avg_latency_ms < 35.0, f"Average latency too slow: {avg_latency_ms:.2f} ms"
