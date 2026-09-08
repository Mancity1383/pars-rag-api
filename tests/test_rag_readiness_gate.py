from __future__ import annotations

from src.rag.ingestion import spreadsheet_query
from src.rag.retrieval.project_data import (
    get_project_document_ids,
    get_project_documents,
)
from src.rag.retrieval.text_to_sql.compiler_primitives import _build_pivot_cte
from src.rag.retrieval.text_to_sql.models import SchemaColumn, SpreadsheetSource


class _Result:
    def __init__(self, data):
        self.data = data


class _Query:
    def __init__(self, rows):
        self.rows = rows
        self.filters = {}

    def select(self, _columns):
        return self

    def eq(self, column, value):
        self.filters[column] = value
        return self

    def execute(self):
        return _Result(
            [
                row
                for row in self.rows
                if all(row.get(key) == value for key, value in self.filters.items())
            ]
        )


class _Database:
    def __init__(self, rows):
        self.rows = rows

    def table(self, name):
        assert name == "project_documents"
        return _Query(self.rows)


def test_project_retrieval_loads_only_completed_documents():
    database = _Database(
        [
            {
                "id": "ready",
                "project_id": "project-1",
                "processing_status": "completed",
            },
            {
                "id": "failed",
                "project_id": "project-1",
                "processing_status": "failed",
            },
            {
                "id": "running",
                "project_id": "project-1",
                "processing_status": "vectorization",
            },
        ]
    )

    assert get_project_document_ids("project-1", database=database) == ["ready"]
    assert [
        row["id"] for row in get_project_documents("project-1", database=database)
    ] == ["ready"]


def test_text_to_sql_pivot_requires_completed_document():
    column = SchemaColumn(normalized="amount", name="Amount", numeric_count=1)
    source = SpreadsheetSource(
        key="source-1",
        document_id="doc-1",
        filename="report.xlsx",
        sheet_name="Sheet1",
        table_id="table-1",
        columns={"amount"},
        profiles={"amount": column},
    )

    sql, _refs, _next_index = _build_pivot_cte(
        cte_name="source_rows",
        columns=[column],
        binds={},
        project_id="project-1",
        sources=[source],
        source_bind_start=0,
        column_bind_prefix="source",
    )

    assert "JOIN project_documents d" in sql
    assert "d.processing_status" in sql
    assert "'completed'" in sql


class _FallbackCursor:
    def __init__(self):
        self.closed = False
        self.executed = []

    def execute(self, sql, params=None):
        self.executed.append((sql, params or {}))

    def fetchall(self):
        return []

    def close(self):
        self.closed = True


class _FallbackConnection:
    def __init__(self):
        self.cursor_instance = _FallbackCursor()
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def close(self):
        self.closed = True


def test_legacy_relational_fallback_scopes_ready_documents_inside_sql(monkeypatch):
    connection = _FallbackConnection()
    monkeypatch.setattr(spreadsheet_query, "ensure_spreadsheet_schema", lambda: None)
    monkeypatch.setattr(spreadsheet_query, "get_connection", lambda: connection)

    chunks = spreadsheet_query.retrieve_spreadsheet_relational_chunks(
        "project-1",
        "count rows",
        ["ready"],
    )

    assert chunks == []
    schema_sql, schema_binds = connection.cursor_instance.executed[1]
    assert "processing_status" in schema_sql
    assert "c.document_id IN" in schema_sql
    assert "ready" in schema_binds.values()
    assert connection.cursor_instance.closed
    assert connection.closed
