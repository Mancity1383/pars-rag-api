from __future__ import annotations

import pytest

from src.services import oracle_db

pytestmark = [pytest.mark.unit, pytest.mark.contract]


class SearchCursor:
    def __init__(self):
        self.executions = []
        self.closed = False
        self.description = [
            ("ID",),
            ("DOCUMENT_ID",),
            ("CONTENT",),
            ("CHUNK_INDEX",),
            ("CREATED_AT",),
            ("PAGE_NUMBER",),
            ("CHAR_COUNT",),
            ("TYPE",),
            ("ORIGINAL_CONTENT",),
            ("EMBEDDING",),
            ("SECTION_ID",),
            ("SECTION_PATH",),
            ("PARENT_CHUNK_ID",),
            ("GENERATION_ID",),
        ]

    def execute(self, sql, params=None):
        self.executions.append((" ".join(sql.split()), params or {}))

    def fetchall(self):
        return [
            (
                "chunk-1",
                "doc-1",
                "متن فعال",
                0,
                None,
                1,
                8,
                '["text"]',
                "{}",
                "[1.0, 0.0]",
                "section-1",
                "بخش یک",
                None,
                "generation-2",
            )
        ]

    def close(self):
        self.closed = True


class SearchConnection:
    def __init__(self):
        self.cursor_instance = SearchCursor()
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def close(self):
        self.closed = True


def test_repository_only_loads_active_generation_without_search_sql(monkeypatch):
    connection = SearchConnection()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    rows = oracle_db.fetch_active_document_chunks(["doc-1", "doc-1"])

    assert len(rows) == 1
    assert rows[0]["generation_id"] == "generation-2"
    sql, params = connection.cursor_instance.executions[0]
    assert "pd.active_generation_id" in sql
    assert "pd.processing_status" in sql
    assert "VECTOR_DISTANCE" not in sql
    assert "CONTAINS(" not in sql
    assert list(params.values()) == ["doc-1"]
    assert connection.cursor_instance.closed
    assert connection.closed


def test_query_builder_rejects_dynamic_identifier_injection():
    with pytest.raises(ValueError):
        oracle_db.OracleQueryBuilder("users; DROP TABLE users")
    with pytest.raises(ValueError):
        oracle_db.OracleQueryBuilder("users").select("id, password FROM users")
    with pytest.raises(ValueError):
        oracle_db.OracleQueryBuilder("users").eq("id OR 1=1", "x")
    with pytest.raises(ValueError):
        oracle_db.OracleQueryBuilder("users").order("created_at DESC NULLS LAST")


def test_query_builder_rejects_unbounded_mutations():
    with pytest.raises(ValueError, match="unbounded Oracle update"):
        oracle_db.OracleQueryBuilder("users").update({"clerk_id": "x"}).execute()
    with pytest.raises(ValueError, match="unbounded Oracle delete"):
        oracle_db.OracleQueryBuilder("users").delete().execute()
