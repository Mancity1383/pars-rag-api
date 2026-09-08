import json
import os
import uuid
from dataclasses import replace

import pytest

from src.rag.ingestion.office_common import rows_to_table_element
from src.rag.ingestion.spreadsheet_relational import (
    _aggregate_operation,
    _parse_typed_value,
    _query_tokens,
    delete_spreadsheet_relational_data,
    extract_relational_rows,
    replace_spreadsheet_relational_data,
    retrieve_spreadsheet_relational_chunks,
)
from src.rag.retrieval import text_to_sql as text_to_sql_module
from src.rag.retrieval.semantic_layer import (
    GLOBAL_SEMANTIC_REGISTRY,
    FanoutPolicy,
    RelationshipStatus,
    SemanticRelationship,
)
from src.rag.retrieval.text_to_sql import (
    AdHocMetricDef,
    SchemaColumn,
    SQLComputedFieldPlan,
    SQLFilterGroupPlan,
    SQLFilterPlan,
    SQLHavingPlan,
    SQLJoinPlan,
    SQLMetricPlan,
    SQLOrderPlan,
    TextToSQLPlan,
    _deterministic_plan,
    _execute_compiled,
    _fetch_semantic_schema,
    _fetch_source_catalog,
    compile_text_to_sql_plan,
    validate_oracle_read_only_sql,
)
from src.services.oracle_db import get_connection


def test_table_metadata_round_trips_lossless_relational_rows():
    element = rows_to_table_element(
        [
            ["کد", "ضخامت", "کد"],
            ["DN-1", "۲", "A"],
            ["DN-2", "", "B"],
        ],
        filename="generic.xlsx",
        page_number=2,
        page_name="Sheet A",
        table_id="Sheet A:1",
        row_number_start=9,
        number_formats=[
            ["General", "General", "General"],
            ["@", "0.00%", "@"],
            ["@", "0.00%", "@"],
        ],
    )

    records = extract_relational_rows([element])

    assert [record["row_number"] for record in records] == [9, 10]
    assert records[0]["headers"] == ["کد", "ضخامت", "کد [column 3]"]
    assert records[0]["values"] == ["DN-1", "۲", "A"]
    assert records[0]["number_formats"] == ["@", "0.00%", "@"]
    assert records[1]["values"] == ["DN-2", "", "B"]


def test_typed_values_support_persian_digits_percent_and_dates():
    _, number, _, value_type = _parse_typed_value("۰٫۷")
    assert str(number) == "0.7"
    assert value_type == "number"

    _, percent, _, value_type = _parse_typed_value("۲۵٪")
    assert str(percent) == "0.25"
    assert value_type == "number"

    _, _, date_value, value_type = _parse_typed_value("2026/07/28")
    assert date_value.year == 2026
    assert value_type == "date"


@pytest.mark.parametrize(
    "value",
    ["NaN", "Infinity", "-Infinity", "1e126", "1e-131", "9" * 39],
)
def test_typed_values_keep_unsupported_oracle_numbers_as_text(value):
    raw, number, date_value, value_type = _parse_typed_value(value)

    assert raw == value
    assert number is None
    assert date_value is None
    assert value_type == "text"


def test_query_router_is_language_neutral_and_keeps_single_digit_filters():
    assert _aggregate_operation("میانگین ضخامت چیست؟") == "avg"
    assert _aggregate_operation("count rows per material") == "count"
    assert _aggregate_operation("جمع تعداد برای هر فروشنده") == "sum"
    assert _aggregate_operation("شرح مجموعه قطعه چیست؟") is None
    assert "2" in _query_tokens("تمام قطعات SAPH440 با ضخامت 2")
    assert "saph440" in _query_tokens("تمام قطعات SAPH440 با ضخامت 2")


def test_sql_ast_guard_rejects_mutations_and_non_allowlisted_tables():
    with pytest.raises(ValueError):
        validate_oracle_read_only_sql("DELETE FROM spreadsheet_rows")
    with pytest.raises(ValueError):
        validate_oracle_read_only_sql("SELECT * FROM users")
    validate_oracle_read_only_sql(
        "SELECT * FROM spreadsheet_rows WHERE project_id = :project_id"
    )
    validate_oracle_read_only_sql(
        "SELECT DBMS_LOB.SUBSTR(value_text, 4000, 1) " "FROM spreadsheet_cells"
    )
    with pytest.raises(ValueError):
        validate_oracle_read_only_sql(
            "SELECT DBMS_LOB.ERASE(value_text, 1, 1) FROM spreadsheet_cells"
        )


def test_deterministic_planner_handles_persian_top_n_column_difference():
    schema = [
        SchemaColumn(
            "شماره فنی زیر مجموعه",
            "شماره فنی زیر مجموعه",
            20,
            0,
            0,
            ["ITEM-X9A2048"],
        ),
        SchemaColumn("عرض کویل", "عرض کویل", 20, 20, 0, ["1000"]),
        SchemaColumn(
            "عرض کویل بهینه",
            "عرض کویل بهینه",
            20,
            20,
            0,
            ["1120"],
        ),
    ]
    plan = _deterministic_plan(
        "پنج قطعه با بیشترین اختلاف بین عرض کویل بهینه و عرض کویل را نشان بده",
        schema,
    )

    # Computed Top-N is delegated to the structured planner.  The conservative
    # path must not return an unsorted LIMIT plan or guess whether "اختلاف"
    # means a signed or absolute difference.
    assert plan is None


def test_deterministic_planner_uses_specific_group_and_date_range():
    schema = [
        SchemaColumn("تعداد", "تعداد", 100, 100, 0, ["10"]),
        SchemaColumn("جنس", "جنس", 100, 0, 0, ["فولاد"]),
        SchemaColumn(
            "جنس اصلی سفارش گذاری شده",
            "جنس اصلی سفارش گذاری شده",
            100,
            0,
            0,
            ["SAPH440"],
        ),
        SchemaColumn(
            "تاریخ سند",
            "تاریخ سند",
            100,
            0,
            100,
            ["1404/08/01"],
        ),
    ]

    grouped = _deterministic_plan(
        "جمع تعداد برای هر جنس اصلی سفارش گذاری شده چقدر است؟",
        schema,
    )
    # The conservative fast path must not grow language-specific heuristics.
    # This natural-language grouping request belongs to the structured planner.
    assert grouped is None

    ranged = _deterministic_plan(
        "تعداد ردیف‌ها بین تاریخ سند 1404/08/01 و 1404/08/30 چقدر است؟",
        schema,
    )
    # Likewise, aggregate + date range is delegated rather than returning a
    # partial plan that silently ignores COUNT.
    assert ranged is None


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_ORACLE_INTEGRATION") != "1",
    reason="requires the configured Oracle development database",
)
def test_oracle_relational_lookup_and_aggregates_end_to_end():
    project_id = str(uuid.uuid4())
    document_id = str(uuid.uuid4())
    document = {
        "id": document_id,
        "project_id": project_id,
        "filename": "generic.xlsx",
    }
    records = [
        {
            "sheet_name": "Data",
            "sheet_index": 1,
            "table_id": "Data:1",
            "row_number": 2,
            "headers": ["code", "material", "thickness"],
            "values": ["P-1", "SAPH440", "2"],
        },
        {
            "sheet_name": "Data",
            "sheet_index": 1,
            "table_id": "Data:1",
            "row_number": 3,
            "headers": ["code", "material", "thickness"],
            "values": ["P-2", "SAPH440", "3"],
        },
        {
            "sheet_name": "Data",
            "sheet_index": 1,
            "table_id": "Data:1",
            "row_number": 4,
            "headers": ["code", "material", "thickness"],
            "values": ["P-3", "DC01", "2"],
        },
    ]
    try:
        metrics = replace_spreadsheet_relational_data(document, records)
        assert metrics == {"rows": 3, "cells": 9}

        exact = retrieve_spreadsheet_relational_chunks(
            project_id,
            "find all SAPH440 rows with thickness 2",
        )
        assert len(exact) == 1
        assert "P-1" in exact[0]["content"]

        average = retrieve_spreadsheet_relational_chunks(
            project_id,
            "average thickness for material SAPH440",
        )
        assert len(average) == 1
        assert "result=2.5" in average[0]["content"]
        assert "matched_rows=2" in average[0]["content"]

        count = retrieve_spreadsheet_relational_chunks(
            project_id,
            "count rows with material SAPH440",
        )
        assert len(count) == 1
        assert "result=2" in count[0]["content"]
    finally:
        delete_spreadsheet_relational_data(project_id=project_id)


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_ORACLE_INTEGRATION") != "1",
    reason="requires the configured Oracle development database",
)
def test_advanced_compiler_supports_computed_filters_grouping_and_ordering(
    monkeypatch,
):
    project_id = str(uuid.uuid4())
    document_id = str(uuid.uuid4())
    document = {
        "id": document_id,
        "project_id": project_id,
        "filename": "advanced.xlsx",
    }
    headers = [
        "code",
        "material",
        "initial width",
        "optimal width",
        "thickness",
    ]
    records = [
        {
            "sheet_name": "Data",
            "sheet_index": 1,
            "table_id": "Data:1",
            "row_number": row_number,
            "headers": headers,
            "values": values,
        }
        for row_number, values in [
            (2, ["P-1", "SAPH440", "1420", "1500", "2"]),
            (3, ["P-2", "SAPH440", "1000", "1020", "3"]),
            (4, ["P-3", "DC01", "900", "1000", "1.5"]),
            (5, ["P-NULL", "DC01", "800", "", "2"]),
        ]
    ]
    connection = get_connection()
    cursor = connection.cursor()
    try:
        replace_spreadsheet_relational_data(document, records)
        schema = _fetch_semantic_schema(cursor, project_id)

        average_plan = TextToSQLPlan(
            intent="aggregate",
            metrics=[
                SQLMetricPlan(
                    ad_hoc=AdHocMetricDef(
                        operation="avg",
                        column="thickness",
                    ),
                    alias="average thickness",
                )
            ],
            filters=[
                SQLFilterPlan(
                    column="material",
                    operator="eq",
                    value="SAPH440",
                )
            ],
            confidence=1,
        )
        compiled = compile_text_to_sql_plan(
            project_id,
            average_plan,
            schema,
        )
        rows, citations = _execute_compiled(connection, cursor, compiled)
        assert float(rows[0]["average thickness"]) == 2.5
        assert citations[0]["matched_rows"] == 2

        difference_plan = TextToSQLPlan(
            intent="comparison",
            select_columns=["code", "initial width", "optimal width"],
            computed_fields=[
                SQLComputedFieldPlan(
                    alias="width difference",
                    operation="subtract",
                    left_column="optimal width",
                    right_column="initial width",
                )
            ],
            filters=[
                SQLFilterPlan(
                    column="width difference",
                    operator="gt",
                    value=50,
                )
            ],
            order_by=[SQLOrderPlan(column="width difference", direction="desc")],
            confidence=1,
        )
        compiled = compile_text_to_sql_plan(
            project_id,
            difference_plan,
            schema,
        )
        rows, _ = _execute_compiled(connection, cursor, compiled)
        assert [row["code"] for row in rows] == ["P-3", "P-1"]
        assert [float(row["width difference"]) for row in rows] == [100, 80]

        top_difference_plan = difference_plan.model_copy(
            update={"filters": [], "limit": 3}
        )
        compiled = compile_text_to_sql_plan(
            project_id,
            top_difference_plan,
            schema,
        )
        rows, _ = _execute_compiled(connection, cursor, compiled)
        assert [row["code"] for row in rows] == ["P-3", "P-1", "P-2"]

        grouped_plan = TextToSQLPlan(
            intent="aggregate",
            metrics=[
                SQLMetricPlan(
                    ad_hoc=AdHocMetricDef(operation="count"),
                    alias="row count",
                )
            ],
            group_by=["material"],
            order_by=[SQLOrderPlan(column="row count", direction="desc")],
            confidence=1,
        )
        compiled = compile_text_to_sql_plan(
            project_id,
            grouped_plan,
            schema,
        )
        rows, _ = _execute_compiled(connection, cursor, compiled)
        assert {(row["material"], int(row["row count"])) for row in rows} == {
            ("saph440", 2),
            ("dc01", 2),
        }

        exact_top_group = grouped_plan.model_copy(
            update={
                "order_by": [SQLOrderPlan(column="material", direction="asc")],
                "limit": 1,
            }
        )
        compiled = compile_text_to_sql_plan(
            project_id,
            exact_top_group,
            schema,
        )
        rows, citations = _execute_compiled(connection, cursor, compiled)
        assert rows == [{"material": "dc01", "row count": 2}]
        assert citations == [
            {
                "document_id": document_id,
                "page": 1,
                "sheet": "Data",
                "row_start": 4,
                "row_end": 5,
                "row_ranges": [[4, 5]],
                "matched_rows": 2,
            }
        ]

        having_plan = grouped_plan.model_copy(
            update={
                "having": [
                    SQLHavingPlan(
                        metric="row count",
                        operator="gt",
                        value=1,
                    )
                ]
            }
        )
        compiled = compile_text_to_sql_plan(
            project_id,
            having_plan,
            schema,
        )
        rows, _ = _execute_compiled(connection, cursor, compiled)
        assert {(row["material"], int(row["row count"])) for row in rows} == {
            ("saph440", 2),
            ("dc01", 2),
        }

        nested_plan = TextToSQLPlan(
            intent="list",
            select_columns=["code", "material", "thickness"],
            filter_groups=[
                SQLFilterGroupPlan(
                    logic="or",
                    filters=[
                        SQLFilterPlan(column="material", value="SAPH440"),
                        SQLFilterPlan(column="material", value="DC01"),
                    ],
                ),
                SQLFilterGroupPlan(
                    filters=[
                        SQLFilterPlan(
                            column="thickness",
                            operator="gt",
                            value=1.5,
                        )
                    ]
                ),
            ],
            confidence=1,
        )
        compiled = compile_text_to_sql_plan(
            project_id,
            nested_plan,
            schema,
        )
        rows, _ = _execute_compiled(connection, cursor, compiled)
        assert {row["code"] for row in rows} == {"P-1", "P-2", "P-NULL"}

        distinct_plan = TextToSQLPlan(
            intent="list",
            select_columns=["material"],
            distinct=True,
            confidence=1,
        )
        compiled = compile_text_to_sql_plan(
            project_id,
            distinct_plan,
            schema,
        )
        rows, _ = _execute_compiled(connection, cursor, compiled)
        assert {row["material"] for row in rows} == {"SAPH440", "DC01"}

        dependencies = replace(
            text_to_sql_module.DEFAULT_DEPENDENCIES,
            llm_planner=lambda *_args, **_kwargs: difference_plan,
        )
        chunks = text_to_sql_module.retrieve_text_to_sql_chunks(
            project_id,
            "show rows where the width difference is greater than 50",
            dependencies=dependencies,
        )
        assert len(chunks) == 1
        assert "Analytical result (Text-to-SQL)" in chunks[0]["content"]
        assert chunks[0]["_relational_priority"] == 120
        assert chunks[0]["original_content"]["relational_citations"]
    finally:
        cursor.close()
        connection.close()
        delete_spreadsheet_relational_data(project_id=project_id)


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_ORACLE_INTEGRATION") != "1",
    reason="requires the configured Oracle development database",
)
def test_controlled_join_executes_across_two_catalogued_sources():
    project_id = str(uuid.uuid4())
    product_document = {
        "id": str(uuid.uuid4()),
        "project_id": project_id,
        "filename": "products.xlsx",
    }
    order_document = {
        "id": str(uuid.uuid4()),
        "project_id": project_id,
        "filename": "orders.xlsx",
    }
    connection = get_connection()
    cursor = connection.cursor()
    try:
        replace_spreadsheet_relational_data(
            product_document,
            [
                {
                    "sheet_name": "Products",
                    "sheet_index": 1,
                    "table_id": "Products:1",
                    "row_number": 2,
                    "headers": ["product id", "category"],
                    "values": ["P1", "Tools"],
                },
                {
                    "sheet_name": "Products",
                    "sheet_index": 1,
                    "table_id": "Products:1",
                    "row_number": 3,
                    "headers": ["product id", "category"],
                    "values": ["P2", "Food"],
                },
            ],
        )
        replace_spreadsheet_relational_data(
            order_document,
            [
                {
                    "sheet_name": "Orders",
                    "sheet_index": 1,
                    "table_id": "Orders:1",
                    "row_number": 2,
                    "headers": ["product id", "amount"],
                    "values": ["P1", "10"],
                },
                {
                    "sheet_name": "Orders",
                    "sheet_index": 1,
                    "table_id": "Orders:1",
                    "row_number": 3,
                    "headers": ["product id", "amount"],
                    "values": ["P1", "15"],
                },
                {
                    "sheet_name": "Orders",
                    "sheet_index": 1,
                    "table_id": "Orders:1",
                    "row_number": 4,
                    "headers": ["product id", "amount"],
                    "values": ["P2", "7"],
                },
            ],
        )
        schema = _fetch_semantic_schema(cursor, project_id)
        sources = _fetch_source_catalog(cursor, project_id)
        by_document = {source.document_id: source for source in sources}
        relationship_id = "products_to_orders"
        GLOBAL_SEMANTIC_REGISTRY.register_relationship(
            SemanticRelationship(
                id=relationship_id,
                left_source_id=by_document[product_document["id"]].key,
                right_source_id=by_document[order_document["id"]].key,
                left_key_ids=["product id"],
                right_key_ids=["product id"],
                cardinality="1:N",
                status=RelationshipStatus.APPROVED,
                left_grain="product",
                right_grain="order",
                fanout_policy=FanoutPolicy.SAFE,
            )
        )
        plan = TextToSQLPlan(
            intent="aggregate",
            metrics=[
                SQLMetricPlan(
                    ad_hoc=AdHocMetricDef(
                        operation="sum",
                        column="amount",
                    ),
                    alias="sales",
                )
            ],
            group_by=["category"],
            joins=[SQLJoinPlan(relationship_id=relationship_id)],
            order_by=[SQLOrderPlan(column="sales", direction="desc")],
            confidence=1,
        )
        compiled = compile_text_to_sql_plan(
            project_id,
            plan,
            schema,
            sources,
        )
        rows, citations = _execute_compiled(connection, cursor, compiled)
        assert rows == [
            {"category": "tools", "sales": 25},
            {"category": "food", "sales": 7},
        ]
        assert {citation["document_id"] for citation in citations} == {
            product_document["id"],
            order_document["id"],
        }
    finally:
        cursor.close()
        connection.close()
        delete_spreadsheet_relational_data(project_id=project_id)


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_ORACLE_INTEGRATION") != "1",
    reason="requires the configured Oracle development database",
)
def test_excel_number_format_percentage_survives_oracle_analytics():
    project_id = str(uuid.uuid4())
    document = {
        "id": str(uuid.uuid4()),
        "project_id": project_id,
        "filename": "rates.xlsx",
    }
    connection = get_connection()
    cursor = connection.cursor()
    try:
        replace_spreadsheet_relational_data(
            document,
            [
                {
                    "sheet_name": "Rates",
                    "sheet_index": 1,
                    "table_id": "Rates:1",
                    "row_number": 2,
                    "headers": ["name", "success rate"],
                    "values": ["A", "25.00%"],
                    "raw_values": ["A", 0.25],
                    "number_formats": ["General", "0.00%"],
                },
                {
                    "sheet_name": "Rates",
                    "sheet_index": 1,
                    "table_id": "Rates:1",
                    "row_number": 3,
                    "headers": ["name", "success rate"],
                    "values": ["B", "50.0%"],
                    "raw_values": ["B", 0.5],
                    "number_formats": ["General", "0.0%"],
                },
            ],
        )
        cursor.execute(
            """
            SELECT raw_value_text, DBMS_LOB.SUBSTR(value_text, 100, 1),
                   format_metadata
            FROM spreadsheet_cells
            WHERE project_id = :project_id
              AND normalized_column_name = 'success rate'
            ORDER BY row_number
            """,
            {"project_id": project_id},
        )
        stored = cursor.fetchall()
        raw_stored = stored[0][0]
        assert (
            raw_stored.read() if hasattr(raw_stored, "read") else raw_stored
        ) == "0.25"
        assert stored[0][1] == "25.00%"
        assert json.loads(stored[0][2])["decimal_scale"] == 2
        schema = _fetch_semantic_schema(cursor, project_id)
        rate = next(item for item in schema if item.name == "success rate")
        assert rate.dominant_type == "percentage"
        compiled = compile_text_to_sql_plan(
            project_id,
            TextToSQLPlan(
                intent="aggregate",
                metrics=[
                    SQLMetricPlan(
                        ad_hoc=AdHocMetricDef(
                            operation="avg",
                            column="success rate",
                        ),
                        alias="average rate",
                    )
                ],
                confidence=1,
            ),
            schema,
        )
        rows, _ = _execute_compiled(connection, cursor, compiled)
        assert rows == [{"average rate": 0.375}]
    finally:
        cursor.close()
        connection.close()
        delete_spreadsheet_relational_data(project_id=project_id)


def test_detect_number_format_metadata_currency_accounting_scientific_date():
    from src.rag.ingestion.spreadsheet_relational import detect_number_format_metadata

    meta_pct = detect_number_format_metadata("0.0%;[Red]-0.0%", "0.375")
    assert meta_pct["is_percentage"] is True
    assert meta_pct["display_value"] == "37.5%"

    meta_curr = detect_number_format_metadata("$#,##0.00", "1250")
    assert meta_curr["is_currency"] is True
    assert meta_curr["decimal_scale"] == 2

    meta_acct = detect_number_format_metadata("_($* #,##0.00_);_($* (#,##0.00)", "50")
    assert meta_acct["is_accounting"] is True

    meta_sci = detect_number_format_metadata("0.00E+00", "12000")
    assert meta_sci["is_scientific"] is True

    meta_dt = detect_number_format_metadata("yyyy-mm-dd", "2026-07-29")
    assert meta_dt["is_date_time"] is True


def test_safe_ddl_ignores_only_known_race_errors():
    from src.rag.ingestion.spreadsheet_relational import _safe_execute_ddl

    class Cursor:
        def __init__(self, error):
            self.error = error

        def execute(self, _statement):
            raise self.error

    _safe_execute_ddl(
        Cursor(RuntimeError("ORA-01430: column already exists")),
        "ALTER TABLE test ADD value NUMBER",
    )
    with pytest.raises(RuntimeError, match="ORA-01031"):
        _safe_execute_ddl(
            Cursor(RuntimeError("ORA-01031: insufficient privileges")),
            "CREATE INDEX test_idx ON test(value)",
        )
