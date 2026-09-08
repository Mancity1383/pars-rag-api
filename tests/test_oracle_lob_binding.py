import array

import pytest

from src.services import oracle_db

pytestmark = [pytest.mark.unit, pytest.mark.contract]


class FakeCursor:
    def __init__(self, fail_insert=False):
        self.fail_insert = fail_insert
        self.executions = []
        self.input_sizes = {}
        self._rows = []

    def execute(self, sql, params=None):
        normalized = " ".join(sql.split()).upper()
        self.executions.append((normalized, params or {}))
        if "FROM USER_TAB_COLUMNS" in normalized:
            self._rows = [
                ("ID", "VARCHAR2"),
                ("DOCUMENT_ID", "VARCHAR2"),
                ("PAGE_NUMBER", "NUMBER"),
                ("CHAR_COUNT", "NUMBER"),
                ("CHUNK_INDEX", "NUMBER"),
                ("CONTENT", "CLOB"),
                ("TYPE", "CLOB"),
                ("ORIGINAL_CONTENT", "CLOB"),
                ("EMBEDDING", "VECTOR"),
            ]
        elif normalized.startswith("INSERT"):
            assert self.input_sizes, "LOB types must be explicit before INSERT"
            if self.fail_insert:
                raise RuntimeError("simulated insert failure")
        elif normalized.startswith("MERGE"):
            assert self.input_sizes, "LOB types must be explicit before MERGE"
            if self.fail_insert:
                raise RuntimeError("simulated insert failure")
        return self

    def fetchall(self):
        return self._rows

    def setinputsizes(self, **kwargs):
        self.input_sizes = kwargs

    def close(self):
        pass


class FakeConnection:
    def __init__(self, fail_insert=False):
        self.cursor_instance = FakeCursor(fail_insert=fail_insert)
        self.commits = 0
        self.rollbacks = 0

    def cursor(self):
        return self.cursor_instance

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        pass


def _large_chunk():
    return {
        "content": "متن فارسی " * 10_000,
        "document_id": "doc-1",
        "chunk_index": 0,
        "page_number": 1,
        "char_count": 90_000,
        "type": ["text"],
        "original_content": {"text": "اصل متن " * 10_000},
        "embedding": [0.01] * 1024,
    }


def test_insert_explicitly_binds_lobs_and_orders_them_last(monkeypatch):
    connection = FakeConnection()
    oracle_db._SPECIAL_COLUMN_CACHE.clear()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    result = (
        oracle_db.OracleQueryBuilder("document_chunks").insert(_large_chunk()).execute()
    )

    insert_sql, insert_params = next(
        execution
        for execution in connection.cursor_instance.executions
        if execution[0].startswith("INSERT")
    )
    assert insert_sql.index("DOCUMENT_ID") < insert_sql.index("CONTENT")
    assert len(connection.cursor_instance.input_sizes) == 3
    assert all(
        data_type == oracle_db.oracledb.DB_TYPE_CLOB
        for data_type in connection.cursor_instance.input_sizes.values()
    )
    assert any(
        isinstance(value, str) and len(value) > 32_767
        for value in insert_params.values()
    )
    vector = next(
        value for value in insert_params.values() if isinstance(value, array.array)
    )
    assert vector.typecode == "f"
    assert len(vector) == 1024
    assert connection.commits == 1
    assert connection.rollbacks == 0
    assert len(result.data) == 1


def test_insert_rolls_back_the_whole_batch_on_failure(monkeypatch):
    connection = FakeConnection(fail_insert=True)
    oracle_db._SPECIAL_COLUMN_CACHE.clear()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    try:
        oracle_db.OracleQueryBuilder("document_chunks").insert(_large_chunk()).execute()
    except RuntimeError as exc:
        assert "simulated insert failure" in str(exc)
    else:
        raise AssertionError("The insert error must propagate")

    assert connection.commits == 0
    assert connection.rollbacks == 1


def test_upsert_uses_atomic_oracle_merge_with_id_conflict(monkeypatch):
    connection = FakeConnection()
    oracle_db._SPECIAL_COLUMN_CACHE.clear()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    row = {"id": "chunk-1", **_large_chunk()}
    result = (
        oracle_db.OracleQueryBuilder("document_chunks")
        .upsert([row], on_conflict="id")
        .execute()
    )

    merge_sql, _params = next(
        execution
        for execution in connection.cursor_instance.executions
        if execution[0].startswith("MERGE")
    )
    assert "ON (TARGET.ID = SOURCE.ID)" in merge_sql
    assert "WHEN MATCHED THEN UPDATE" in merge_sql
    assert "WHEN NOT MATCHED THEN INSERT" in merge_sql
    assert "TARGET.ID = SOURCE.ID" not in merge_sql.split("UPDATE SET", 1)[1]
    assert connection.commits == 1
    assert connection.rollbacks == 0
    assert result.data[0]["id"] == "chunk-1"
