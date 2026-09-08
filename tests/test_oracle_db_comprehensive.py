import array
import datetime
import json
import threading

import pytest

from src.services import oracle_db

pytestmark = [pytest.mark.unit]


# =====================================================================
# FAKE DATABASE OBJECTS FOR TESTING
# =====================================================================


class FakeCursor:
    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.executions = []
        self.input_sizes = {}
        self.closed = False
        self._rows = []
        self._description = [("ID",), ("DOCUMENT_ID",), ("CONTENT",), ("EMBEDDING",)]

    def execute(self, sql, params=None):
        if self.closed:
            raise RuntimeError("Cannot execute on closed cursor")
        normalized = " ".join(sql.split()).upper()
        self.executions.append((normalized, params or {}))

        if self.fail_on and self.fail_on in normalized:
            raise RuntimeError(f"Simulated error for {self.fail_on}")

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
        elif "FROM USER_TABLES" in normalized:
            self._rows = [("USERS",), ("PROJECTS",)]
        elif normalized.startswith("SELECT"):
            self._rows = [
                ("id-1", "doc-1", "متن آزمایش جهت تست RAG", json.dumps([0.1, 0.2, 0.3]))
            ]
        return self

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    @property
    def description(self):
        return self._description

    def setinputsizes(self, **kwargs):
        self.input_sizes = kwargs

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, fail_on=None):
        self.cursor_instance = FakeCursor(fail_on=fail_on)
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


class FakeLOB:
    def __init__(self, data: str):
        self.data = data

    def read(self):
        return self.data


# =====================================================================
# 1. TEST SANITIZATION & SERIALIZATION
# =====================================================================


def test_sanitize_db_value():
    assert oracle_db.sanitize_db_value(None) is None
    assert oracle_db.sanitize_db_value(FakeLOB("hello lob")) == "hello lob"
    assert oracle_db.sanitize_db_value(b"hello bytes") == "hello bytes"
    assert oracle_db.sanitize_db_value((1, 2, 3)) == [1, 2, 3]

    now = datetime.datetime.now()
    assert oracle_db.sanitize_db_value(now) == now.isoformat()

    json_str = '{"key": "value", "num": 10}'
    sanitized_json = oracle_db.sanitize_db_value(json_str)
    assert sanitized_json == {"key": "value", "num": 10}

    nested_dict = {"a": b"bytes_val", "b": (1, 2)}
    assert oracle_db.sanitize_db_value(nested_dict) == {"a": "bytes_val", "b": [1, 2]}


def test_serialize_bind_value():
    assert oracle_db._serialize_bind_value(None, column_type="VECTOR") is None

    vec_arr = oracle_db._serialize_bind_value([1.0, 2.5], column_type="VECTOR")
    assert isinstance(vec_arr, array.array)
    assert vec_arr.typecode == "f"
    assert list(vec_arr) == [1.0, 2.5]

    with pytest.raises(TypeError):
        oracle_db._serialize_bind_value("not_a_vector", column_type="VECTOR")

    dict_val = oracle_db._serialize_bind_value({"a": 1})
    assert json.loads(dict_val) == {"a": 1}

    assert oracle_db._serialize_bind_value(True) == 1
    assert oracle_db._serialize_bind_value(False) == 0
    assert oracle_db._serialize_bind_value("regular_str") == "regular_str"


# =====================================================================
# 2. TEST COSINE SIMILARITY
# =====================================================================


def test_cosine_similarity():
    # Identical
    assert abs(oracle_db.cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-5
    # Orthogonal
    assert abs(oracle_db.cosine_similarity([1.0, 0.0], [0.0, 1.0]) - 0.0) < 1e-5
    # Opposite
    assert abs(oracle_db.cosine_similarity([1.0, 0.0], [-1.0, 0.0]) - (-1.0)) < 1e-5
    # Zero vector
    assert oracle_db.cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0
    # Length mismatch
    assert oracle_db.cosine_similarity([1.0], [1.0, 2.0]) == 0.0


# =====================================================================
# 3. TEST NEIGHBOR CHUNK SELECTION
# =====================================================================


def test_is_meaningful_neighbor_chunk():
    parent_chunk = {
        "original_content": {"is_parent_chunk": True},
        "content": "valid content here",
    }
    assert not oracle_db.is_meaningful_neighbor_chunk(parent_chunk)

    empty_chunk = {"content": "   "}
    assert not oracle_db.is_meaningful_neighbor_chunk(empty_chunk)

    ocr_noise = {"type": ["image"], "content": "1 2 A"}
    assert not oracle_db.is_meaningful_neighbor_chunk(ocr_noise)

    valid_chunk = {
        "type": ["text"],
        "content": "این یک تکه متن کاملاً معتبر برای تست است.",
    }
    assert oracle_db.is_meaningful_neighbor_chunk(valid_chunk)


def test_select_logical_neighbors():
    rows = [
        {
            "chunk_index": 0,
            "page_number": 1,
            "content": "تکه شماره صفر برای بررسی سیستم RAG",
        },
        {
            "chunk_index": 1,
            "page_number": 1,
            "content": "تکه شماره یک برای بررسی سیستم RAG",
        },
        {"chunk_index": 2, "page_number": 1, "content": "تکه هدف شماره دو در سند RAG"},
        {
            "chunk_index": 3,
            "page_number": 1,
            "content": "تکه شماره سه بعد از هدف در سند RAG",
        },
        {
            "chunk_index": 4,
            "page_number": 1,
            "content": "تکه شماره چهار بعد از هدف در سند RAG",
        },
    ]
    neighbors = oracle_db.select_logical_neighbors(
        rows, target_index=2, target_page=1, radius=1
    )
    indexes = [r["chunk_index"] for r in neighbors]
    assert indexes == [1, 3]


# =====================================================================
# 4. TEST QUERY BUILDER (SELECT, INSERT, UPSERT, UPDATE, DELETE)
# =====================================================================


def test_query_builder_select(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    qb = oracle_db.OracleQueryBuilder("projects")
    result = (
        qb.select("id, name")
        .eq("clerk_id", "user_123")
        .order("name", desc=True)
        .execute()
    )

    assert len(result.data) > 0
    sql, params = connection.cursor_instance.executions[-1]
    assert (
        "SELECT ID, NAME FROM PROJECTS WHERE CLERK_ID = :P1 ORDER BY NAME DESC" in sql
    )
    assert params["p1"] == "user_123"
    assert connection.cursor_instance.closed
    assert connection.closed


def test_query_builder_insert(monkeypatch):
    connection = FakeConnection()
    oracle_db._SPECIAL_COLUMN_CACHE.clear()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    data = {
        "name": "Test Project",
        "description": "LOB Description",
        "clerk_id": "user_1",
    }
    result = oracle_db.OracleQueryBuilder("projects").insert(data).execute()

    assert len(result.data) == 1
    assert "id" in result.data[0]
    sql, _params = connection.cursor_instance.executions[-1]
    assert sql.startswith("INSERT INTO PROJECTS")
    assert connection.commits == 1
    assert connection.closed


def test_context_group_cleanup_deletes_members_before_groups(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    oracle_db.OracleClient().delete_context_groups_for_documents(["doc-1", "doc-2"])

    delete_statements = [
        sql
        for sql, _params in connection.cursor_instance.executions
        if sql.startswith("DELETE")
    ]
    assert len(delete_statements) == 2
    assert delete_statements[0].startswith("DELETE FROM CONTEXT_GROUP_MEMBERS")
    assert delete_statements[1].startswith("DELETE FROM CONTEXT_GROUPS")
    assert connection.commits == 1
    assert connection.rollbacks == 0


def test_context_group_cleanup_rolls_back_as_one_transaction(monkeypatch):
    connection = FakeConnection(fail_on="DELETE FROM CONTEXT_GROUPS")
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    with pytest.raises(RuntimeError, match="Simulated error"):
        oracle_db.OracleClient().delete_context_groups_for_documents(["doc-1"])

    assert connection.commits == 0
    assert connection.rollbacks == 1


def test_query_builder_upsert(monkeypatch):
    connection = FakeConnection()
    oracle_db._SPECIAL_COLUMN_CACHE.clear()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    data = {"id": "proj-1", "name": "Updated Proj", "clerk_id": "user_1"}
    result = (
        oracle_db.OracleQueryBuilder("projects")
        .upsert(data, on_conflict="id")
        .execute()
    )

    sql, _params = connection.cursor_instance.executions[-1]
    assert "MERGE INTO PROJECTS TARGET" in sql
    assert "ON (TARGET.ID = SOURCE.ID)" in sql
    assert connection.commits == 1
    assert result.data[0]["id"] == "proj-1"

    # Test invalid on_conflict column name for SQL injection prevention
    with pytest.raises(ValueError):
        oracle_db.OracleQueryBuilder("projects").upsert(
            data, on_conflict="id; DROP TABLE users;"
        )


def test_query_builder_update_and_delete(monkeypatch):
    conn_update = FakeConnection()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: conn_update)

    # Test Update
    oracle_db.OracleQueryBuilder("projects").update({"name": "New Name"}).eq(
        "id", "proj-1"
    ).execute()
    update_sql, _ = conn_update.cursor_instance.executions[-2]
    assert "UPDATE PROJECTS SET NAME = :UPD_0 WHERE ID = :P1" in update_sql
    assert conn_update.closed

    # Test Delete
    conn_delete = FakeConnection()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: conn_delete)

    oracle_db.OracleQueryBuilder("projects").delete().eq("id", "proj-1").execute()
    delete_sql, _ = conn_delete.cursor_instance.executions[-1]
    assert "DELETE FROM PROJECTS WHERE ID = :P1" in delete_sql
    assert conn_delete.closed


# =====================================================================
# 5. TEST RPC QUERY BUILDER (VECTOR, KEYWORD, NEIGHBORS)
# =====================================================================


def test_rpc_vector_search(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    rpc = oracle_db.OracleClient().rpc(
        "vector_search_document_chunks",
        {
            "query_embedding": [0.1, 0.2, 0.3],
            "filter_document_ids": ["doc-1"],
            "match_threshold": 0.0,
            "chunks_per_search": 5,
        },
    )
    res = rpc.execute()
    assert isinstance(res.data, list)
    assert connection.cursor_instance.closed


def test_rpc_keyword_search(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    rpc = oracle_db.OracleClient().rpc(
        "keyword_search_document_chunks",
        {
            "query_text": "آزمایش",
            "filter_document_ids": ["doc-1"],
            "chunks_per_search": 5,
        },
    )
    res = rpc.execute()
    assert isinstance(res.data, list)
    assert connection.cursor_instance.closed


def test_rpc_unknown_function():
    rpc = oracle_db.OracleClient().rpc("unknown_fn", {})
    res = rpc.execute()
    assert res.data == []


# =====================================================================
# 6. TEST CONNECTION POOLING & THREAD SAFETY
# =====================================================================


def test_pool_thread_safety(monkeypatch):
    connection = FakeConnection()

    class FakePool:
        def __init__(self):
            self.acquired = 0

        def acquire(self):
            self.acquired += 1
            return connection

    fake_pool = FakePool()
    monkeypatch.setattr(oracle_db, "_POOL", fake_pool)

    def worker():
        conn = oracle_db.get_connection()
        assert conn is connection

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert fake_pool.acquired == 10


def test_pool_failure_falls_back_to_direct_connection(monkeypatch):
    class FailingPool:
        def acquire(self):
            raise RuntimeError("Pool busy")

    fallback_connection = FakeConnection()
    monkeypatch.setattr(oracle_db, "_POOL", FailingPool())
    monkeypatch.setattr(
        oracle_db.oracledb,
        "connect",
        lambda **_kwargs: fallback_connection,
    )

    assert oracle_db.get_connection() is fallback_connection


# =====================================================================
# 7. TEST TABLE INITIALIZATION
# =====================================================================


def test_init_tables(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    oracle_db.init_tables()
    assert connection.commits > 0
    assert connection.closed
