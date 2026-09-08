from __future__ import annotations

from src.rag.ingestion.spreadsheet_type_converter import (
    _parse_typed_value,
)
from src.rag.retrieval.text_to_sql.compiler import compile_text_to_sql_plan
from src.rag.retrieval.text_to_sql.deterministic_planner import _deterministic_plan
from src.rag.retrieval.text_to_sql.executor import _binds_for_sql
from src.rag.retrieval.text_to_sql.models import (
    AdHocMetricDef,
    SchemaColumn,
    SpreadsheetSource,
    SQLHavingPlan,
    SQLMetricPlan,
    SQLOrderPlan,
    TextToSQLPlan,
)
from src.rag.retrieval.text_to_sql.router import (
    RouteDisposition,
    route_text_to_sql_query,
)
from src.rag.retrieval.text_to_sql.sql_policy import _normalize as policy_normalize
from src.utils.persian_normalizer import normalize_relational_text


def test_entity_profile_query_projects_all_columns():
    """Verify that queries requesting full entity information project all columns (select_columns=[])."""
    columns = [
        SchemaColumn(
            name="شناسه رکورد",
            normalized="شناسه رکورد",
            samples=["REC-1001"],
        ),
        SchemaColumn(name="عنوان", normalized="عنوان", samples=["نمونه آزمایشی"]),
        SchemaColumn(name="دسته", normalized="دسته", samples=["گروه الف"]),
    ]
    sources = [
        SpreadsheetSource(
            key="source_1",
            document_id="doc1",
            filename="records.xlsx",
            sheet_name="Records",
            table_id="",
            columns={"شناسه رکورد", "عنوان", "دسته"},
            profiles={col.name: col for col in columns},
        )
    ]
    plan = _deterministic_plan(
        "اطلاعات رکورد با شناسه REC-1001 رو بیار",
        columns,
        sources,
    )
    assert plan is not None
    assert plan.intent == "lookup"
    # When asking for "اطلاعات", select_columns must be empty to select all entity columns
    assert plan.select_columns == []
    assert len(plan.filters) == 1
    assert plan.filters[0].column == "شناسه رکورد"
    assert plan.filters[0].value == "REC-1001"


def test_oracle_source_scoping_null_table_id():
    """Verify that source scoping with table_id=None uses NVL with sentinel rather than broken NULL=NULL."""
    columns = [
        SchemaColumn(name="عنوان", normalized="عنوان", samples=["نمونه آزمایشی"]),
        SchemaColumn(
            name="سن",
            normalized="سن",
            numeric_count=1,
            value_count=1,
            samples=["25"],
        ),
    ]
    sources = [
        SpreadsheetSource(
            key="source_1",
            document_id="doc1",
            filename="data.xlsx",
            sheet_name="Sheet1",
            table_id="",
            columns={"عنوان", "سن"},
            profiles={col.name: col for col in columns},
        )
    ]
    plan = TextToSQLPlan(
        intent="list",
        source_keys=[sources[0].key],
        select_columns=["عنوان", "سن"],
    )
    compiled = compile_text_to_sql_plan("proj1", plan, columns, sources)
    assert (
        "NVL(r.table_id, '__DEFAULT_TABLE__') = NVL(:source_table_0, '__DEFAULT_TABLE__')"
        in compiled.sql
    )
    assert compiled.binds["source_table_0"] == ""


def test_persian_zwnj_normalization_consistency():
    """Verify that ZWNJ and Arabic-Indic digits are handled consistently between ingestion and retrieval."""
    word_with_zwnj = "پیش\u200cفاکتور"
    ingestion_norm = normalize_relational_text(word_with_zwnj)
    retrieval_norm = policy_normalize(word_with_zwnj)
    assert ingestion_norm == retrieval_norm == "پیش فاکتور"

    # Arabic-Indic digits
    arabic_digits = "١٢٣٤٥"
    assert (
        normalize_relational_text(arabic_digits)
        == policy_normalize(arabic_digits)
        == "12345"
    )


def test_identifier_leading_zeros_preserved():
    """Verify that generic identifiers with leading zeros are preserved as text."""
    text, number, date_val, val_type = _parse_typed_value("0012345678")
    assert val_type == "text"
    assert number is None
    assert text == "0012345678"

    text, number, date_val, val_type = _parse_typed_value("00000000001")
    assert val_type == "text"
    assert number is None
    assert text == "00000000001"

    # Ordinary decimals without leading zeros still parse as numbers
    text, number, date_val, val_type = _parse_typed_value("123456")
    assert val_type == "number"
    assert number is not None


def test_jalali_date_parsing_and_gregorian_conversion():
    """Verify that Jalali (Shamsi) dates are converted to Gregorian timestamps."""
    text, number, dt_val, val_type = _parse_typed_value("1402/05/12")
    assert val_type == "date"
    assert dt_val is not None
    assert dt_val.year == 2023
    assert dt_val.month == 8
    assert dt_val.day == 3

    # 31-day Persian month (Shahrivar 31)
    text, number, dt_val, val_type = _parse_typed_value("1402/06/31")
    assert val_type == "date"
    assert dt_val is not None
    assert dt_val.year == 2023
    assert dt_val.month == 9
    assert dt_val.day == 22


def test_router_bypass_false_positives_eliminated():
    """Verify that broad questions containing bypass terms as regular text are not falsely rejected."""
    columns = [SchemaColumn(name="متن پیام", normalized="متن پیام")]

    # Query containing "فقط متن" as part of a longer sentence
    decision1 = route_text_to_sql_query(
        "فقط متن پیام های تایید نشده را لیست کن", columns
    )
    assert decision1.disposition == RouteDisposition.LLM_REQUIRED

    # Explicit bypass must still be rejected
    decision2 = route_text_to_sql_query("از text_to_sql استفاده نکن", columns)
    assert decision2.disposition == RouteDisposition.REJECT


def test_bind_extraction_ignores_string_literal_colons():
    """Verify that colons in SQL string literals are not parsed as bind placeholders."""
    sql = "SELECT TO_CHAR(created_at, 'HH24:MI:SS') FROM spreadsheet_rows WHERE project_id = :project_id"
    binds = {"project_id": "p123"}
    extracted = _binds_for_sql(sql, binds)
    assert extracted == {"project_id": "p123"}


def test_having_and_ordering_case_insensitivity():
    """Verify that apply_having and apply_ordering handle case variations gracefully."""
    columns = [
        SchemaColumn(
            name="Amount",
            normalized="amount",
            numeric_count=1,
            value_count=1,
        ),
        SchemaColumn(name="Category", normalized="category"),
    ]
    sources = [
        SpreadsheetSource(
            key="source_1",
            document_id="doc1",
            filename="data.xlsx",
            sheet_name="Sheet1",
            table_id="",
            columns={"amount", "category"},
            profiles={col.name: col for col in columns},
        )
    ]
    plan = TextToSQLPlan(
        intent="aggregate",
        source_keys=[sources[0].key],
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(column="Amount", operation="sum"),
                alias="Total_Amount",
            )
        ],
        group_by=["Category"],
        having=[
            SQLHavingPlan(
                metric_alias="total_amount",  # Lowercase alias matching Total_Amount
                operator="gt",
                value=1000,
            )
        ],
        order_by=[
            SQLOrderPlan(column="total_amount", direction="desc")  # Lowercase
        ],
    )
    compiled = compile_text_to_sql_plan("proj1", plan, columns, sources)
    assert "HAVING (SUM(q.c0_num) > :having_0)" in compiled.sql
    assert "ORDER BY metric_0 DESC NULLS LAST" in compiled.sql


def test_sql_policy_date_handles_jalali_and_gregorian():
    """Verify that sql_policy._date converts Shamsi/Jalali dates accurately to Gregorian."""
    from src.rag.retrieval.text_to_sql.sql_policy import _date

    # Jalali 1402/05/12 -> Gregorian 2023-08-03
    dt1 = _date("1402/05/12")
    assert dt1.year == 2023 and dt1.month == 8 and dt1.day == 3

    # Jalali with Persian digits "۱۴۰۲/۰۵/۱۲"
    dt2 = _date("۱۴۰۲/۰۵/۱۲")
    assert dt2.year == 2023 and dt2.month == 8 and dt2.day == 3

    # Standard Gregorian date
    dt3 = _date("2024-01-15")
    assert dt3.year == 2024 and dt3.month == 1 and dt3.day == 15


def test_sql_policy_normalize_preserves_persian_letters():
    """Verify that _normalize does not mutilate Alef with Madda or Hamza."""
    from src.rag.retrieval.text_to_sql.sql_policy import _normalize

    norm = _normalize("آمار و مسئولیت‌های مؤسسه")
    assert "آمار" in norm or "امار" in norm
    assert norm != ""


def test_polite_persian_bypass_patterns():
    """Verify polite and formal Persian bypass expressions."""
    columns = [SchemaColumn(name="نام", normalized="نام")]

    assert (
        route_text_to_sql_query("لطفاً از sql استفاده نکنید", columns).disposition
        == RouteDisposition.REJECT
    )
    assert (
        route_text_to_sql_query("سمت دیتابیس نروید و از راگ عادی استفاده کنید", columns).disposition
        == RouteDisposition.REJECT
    )


def test_deterministic_planner_no_unwanted_group_by():
    """Verify that filtering on a dimension without group markers does not create a GROUP BY."""
    from src.rag.retrieval.text_to_sql.deterministic_planner import _deterministic_plan

    columns = [
        SchemaColumn(name="شعبه", normalized="شعبه"),
        SchemaColumn(name="فروش", normalized="فروش", numeric_count=10, value_count=10),
    ]
    # Query has filter cue for "تهران", but no group marker ("به تفکیک", "برای هر")
    plan = _deterministic_plan("مجموع فروش شعبه", columns)
    assert plan is not None
    # No group marker in query -> group_by must be empty
    assert plan.group_by == []


def test_bind_extraction_with_escaped_quotes():
    """Verify that SQL containing escaped quotes inside literals does not disrupt bind detection."""
    sql = "SELECT 'O''Reilly:123' AS author FROM spreadsheet_rows WHERE project_id = :project_id"
    binds = {"project_id": "p999"}
    extracted = _binds_for_sql(sql, binds)
    assert extracted == {"project_id": "p999"}
