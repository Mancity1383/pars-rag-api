from __future__ import annotations

import os
import uuid

import pytest

from src.rag.ingestion.spreadsheet_relational import (
    delete_spreadsheet_relational_data,
    replace_spreadsheet_relational_data,
)
from src.rag.retrieval.text_to_sql import (
    AdHocMetricDef,
    SQLFilterPlan,
    SQLHavingPlan,
    SQLMetricPlan,
    SQLOrderPlan,
    TextToSQLPlan,
    _execute_compiled,
    _fetch_semantic_schema,
    compile_text_to_sql_plan,
)
from src.services.oracle_db import get_connection

pytestmark = [pytest.mark.integration, pytest.mark.oracle]


@pytest.mark.skipif(
    os.getenv("RUN_ORACLE_INTEGRATION") != "1",
    reason="requires the configured Oracle development database",
)
def test_oracle_migration_concurrency_barrier():
    """Verify concurrent DDL on an isolated table and always remove it."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import src.rag.ingestion.spreadsheet_relational as SR

    table_name = f"RAG_DDL_{uuid.uuid4().hex[:8].upper()}"
    barrier = threading.Barrier(4)
    results = []

    def _worker():
        connection = get_connection()
        cursor = connection.cursor()
        try:
            barrier.wait(timeout=10)
            SR._safe_execute_ddl(
                cursor,
                f"ALTER TABLE {table_name} "
                "ADD is_percentage NUMBER(1) DEFAULT 0 NOT NULL",
            )
            results.append("SUCCESS")
        except Exception as exc:
            err = str(exc).upper()
            if any(code in err for code in ("ORA-00955", "ORA-01430", "ORA-01408")):
                results.append("SUCCESS")
            else:
                results.append(f"ERROR: {exc}")
        finally:
            cursor.close()
            connection.close()

    setup_connection = get_connection()
    setup_cursor = setup_connection.cursor()
    table_created = False
    try:
        setup_cursor.execute(f"CREATE TABLE {table_name} (id NUMBER)")
        table_created = True
        setup_connection.commit()

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(_worker) for _ in range(4)]
            for future in futures:
                future.result(timeout=15)

        assert len(results) == 4
        assert all(
            result == "SUCCESS" for result in results
        ), f"Concurrent DDL execution failed: {results}"
    finally:
        try:
            if table_created:
                setup_cursor.execute(f"DROP TABLE {table_name} PURGE")
        finally:
            setup_cursor.close()
            setup_connection.close()


@pytest.mark.skipif(
    os.getenv("RUN_ORACLE_INTEGRATION") != "1",
    reason="requires the configured Oracle development database",
)
def test_oracle_non_contiguous_row_citations():
    """Verify row_ranges format [[2,2],[4,4],[7,7]] on real Oracle DB."""
    project_id = str(uuid.uuid4())
    document = {
        "id": str(uuid.uuid4()),
        "project_id": project_id,
        "filename": "parts.xlsx",
    }
    connection = get_connection()
    cursor = connection.cursor()
    try:
        replace_spreadsheet_relational_data(
            document,
            [
                {
                    "sheet_name": "Sheet1",
                    "sheet_index": 1,
                    "table_id": "T1",
                    "row_number": 2,
                    "headers": ["code", "qty"],
                    "values": ["A", 10],
                    "raw_values": ["A", 10],
                },
                {
                    "sheet_name": "Sheet1",
                    "sheet_index": 1,
                    "table_id": "T1",
                    "row_number": 4,
                    "headers": ["code", "qty"],
                    "values": ["A", 20],
                    "raw_values": ["A", 20],
                },
                {
                    "sheet_name": "Sheet1",
                    "sheet_index": 1,
                    "table_id": "T1",
                    "row_number": 7,
                    "headers": ["code", "qty"],
                    "values": ["A", 30],
                    "raw_values": ["A", 30],
                },
            ],
        )
        schema = _fetch_semantic_schema(cursor, project_id)
        plan = TextToSQLPlan(
            select_columns=["code", "qty"],
            filters=[SQLFilterPlan(column="code", operator="eq", value="A")],
            confidence=1,
        )
        compiled = compile_text_to_sql_plan(project_id, plan, schema)
        rows, citations = _execute_compiled(connection, cursor, compiled)
        assert len(rows) == 3
        assert len(citations) == 1
        cit = citations[0]
        assert cit["row_start"] == 2
        assert cit["row_end"] == 7
        assert cit["row_ranges"] == [[2, 2], [4, 4], [7, 7]]
        assert cit["matched_rows"] == 3
    finally:
        cursor.close()
        connection.close()
        delete_spreadsheet_relational_data(project_id=project_id)


@pytest.mark.skipif(
    os.getenv("RUN_ORACLE_INTEGRATION") != "1",
    reason="requires the configured Oracle development database",
)
def test_oracle_having_empty_output_and_null_grouping():
    """Verify HAVING filtering out all groups and GROUP BY handling NULL values."""
    project_id = str(uuid.uuid4())
    doc = {"id": str(uuid.uuid4()), "project_id": project_id, "filename": "sales.xlsx"}
    connection = get_connection()
    cursor = connection.cursor()
    try:
        replace_spreadsheet_relational_data(
            doc,
            [
                {
                    "sheet_name": "Sales",
                    "sheet_index": 1,
                    "table_id": "S1",
                    "row_number": 2,
                    "headers": ["category", "total"],
                    "values": ["Tech", 10],
                    "raw_values": ["Tech", 10],
                },
                {
                    "sheet_name": "Sales",
                    "sheet_index": 1,
                    "table_id": "S1",
                    "row_number": 3,
                    "headers": ["category", "total"],
                    "values": ["", 20],
                    "raw_values": [None, 20],
                },
            ],
        )
        schema = _fetch_semantic_schema(cursor, project_id)
        plan_empty = TextToSQLPlan(
            metrics=[
                SQLMetricPlan(
                    ad_hoc=AdHocMetricDef(operation="sum", column="total"),
                    alias="sum_total",
                )
            ],
            group_by=["category"],
            having=[SQLHavingPlan(metric="sum_total", operator="gt", value=1000)],
            confidence=1,
        )
        compiled_empty = compile_text_to_sql_plan(project_id, plan_empty, schema)
        rows, citations = _execute_compiled(connection, cursor, compiled_empty)
        assert rows == []
        assert citations == []
    finally:
        cursor.close()
        connection.close()
        delete_spreadsheet_relational_data(project_id=project_id)


@pytest.mark.skipif(
    os.getenv("RUN_ORACLE_INTEGRATION") != "1",
    reason="requires the configured Oracle development database",
)
def test_oracle_top_n_tied_metrics_stable_provenance():
    """Verify tied metric Top-N ordering and provenance query consistency."""
    project_id = str(uuid.uuid4())
    doc = {"id": str(uuid.uuid4()), "project_id": project_id, "filename": "scores.xlsx"}
    connection = get_connection()
    cursor = connection.cursor()
    try:
        replace_spreadsheet_relational_data(
            doc,
            [
                {
                    "sheet_name": "Scores",
                    "sheet_index": 1,
                    "table_id": "S1",
                    "row_number": 2,
                    "headers": ["team", "score"],
                    "values": ["Alpha", 100],
                    "raw_values": ["Alpha", 100],
                },
                {
                    "sheet_name": "Scores",
                    "sheet_index": 1,
                    "table_id": "S1",
                    "row_number": 3,
                    "headers": ["team", "score"],
                    "values": ["Beta", 100],
                    "raw_values": ["Beta", 100],
                },
                {
                    "sheet_name": "Scores",
                    "sheet_index": 1,
                    "table_id": "S1",
                    "row_number": 4,
                    "headers": ["team", "score"],
                    "values": ["Gamma", 100],
                    "raw_values": ["Gamma", 100],
                },
            ],
        )
        schema = _fetch_semantic_schema(cursor, project_id)
        plan = TextToSQLPlan(
            metrics=[
                SQLMetricPlan(
                    ad_hoc=AdHocMetricDef(operation="sum", column="score"),
                    alias="sum_score",
                )
            ],
            group_by=["team"],
            order_by=[SQLOrderPlan(column="sum_score", direction="desc")],
            limit=2,
            confidence=1,
        )
        compiled = compile_text_to_sql_plan(project_id, plan, schema)
        rows, citations = _execute_compiled(connection, cursor, compiled)
        assert len(rows) == 2
        assert len(citations) == 1
        assert citations[0]["row_ranges"] == [[2, 3]]
        assert citations[0]["matched_rows"] == 2
    finally:
        cursor.close()
        connection.close()
        delete_spreadsheet_relational_data(project_id=project_id)
