import pytest

from src.services import oracle_db

pytestmark = [pytest.mark.unit, pytest.mark.oracle]


class _SchemaCursor:
    def __init__(self, *, column, index):
        self.column = column
        self.index = index
        self.executions = []
        self._row = None
        self.closed = False

    def execute(self, sql, params=None):
        normalized = " ".join(sql.split()).upper()
        self.executions.append((normalized, params or {}))
        if "COUNT(*) FROM USER_TABLES" in normalized:
            self._row = (1,)
        elif "FROM USER_TAB_COLUMNS" in normalized:
            self._row = self.column
        elif "FROM USER_INDEXES" in normalized:
            self._row = self.index
        elif normalized.startswith("DROP INDEX"):
            self.index = None
            self._row = None
        elif normalized.startswith("ALTER TABLE DOCUMENT_CHUNKS DROP COLUMN"):
            self.column = None
            self._row = None
        elif normalized.startswith("ALTER TABLE DOCUMENT_CHUNKS ADD"):
            self.column = ("VECTOR", "VECTOR(1024,FLOAT32,DENSE)")
            self._row = None
        elif normalized.startswith("CREATE VECTOR INDEX"):
            self.index = ("VECTOR", "INMEMORY_NEIGHBOR_GRAPH_HNSW", "VALID")
            self._row = None
        else:
            self._row = None
        return self

    def fetchone(self):
        return self._row

    def close(self):
        self.closed = True


class _SchemaConnection:
    def __init__(self, *, column, index):
        self.cursor_instance = _SchemaCursor(column=column, index=index)
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


def test_fresh_document_chunks_ddl_uses_fixed_native_vector(monkeypatch):
    monkeypatch.setitem(oracle_db.appConfig, "embedding_dimension", 1024)

    ddl = " ".join(oracle_db._document_chunks_table_ddl().split()).upper()

    assert "EMBEDDING VECTOR(1024, FLOAT32)" in ddl
    assert "EMBEDDING CLOB" not in ddl


def test_reset_vector_schema_is_noop_when_column_and_hnsw_are_current(monkeypatch):
    connection = _SchemaConnection(
        column=("VECTOR", "VECTOR(1024,FLOAT32,DENSE)"),
        index=("VECTOR", "INMEMORY_NEIGHBOR_GRAPH_HNSW", "VALID"),
    )
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)
    monkeypatch.setitem(oracle_db.appConfig, "embedding_dimension", 1024)

    result = oracle_db.reset_document_chunks_vector_schema(create_hnsw=True)

    assert result["column_reset"] is False
    assert result["index_created"] is False
    assert result["index_status"] == "valid"
    assert connection.commits == 0
    assert connection.rollbacks == 0
    assert connection.closed
    assert connection.cursor_instance.closed


def test_reset_vector_schema_replaces_clob_and_creates_hnsw(monkeypatch):
    connection = _SchemaConnection(column=("CLOB", None), index=None)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)
    monkeypatch.setitem(oracle_db.appConfig, "embedding_dimension", 1024)

    result = oracle_db.reset_document_chunks_vector_schema(create_hnsw=True)
    statements = [sql for sql, _params in connection.cursor_instance.executions]

    assert result["column_reset"] is True
    assert result["index_created"] is True
    assert result["index_status"] == "created"
    assert any("DROP COLUMN EMBEDDING" in sql for sql in statements)
    assert any("ADD (EMBEDDING VECTOR(1024, FLOAT32))" in sql for sql in statements)
    assert any(sql.startswith("CREATE VECTOR INDEX") for sql in statements)
    assert connection.commits == 2
    assert connection.rollbacks == 0
