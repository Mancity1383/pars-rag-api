from __future__ import annotations

import json

import pytest

from src.services import oracle_db

pytestmark = [pytest.mark.unit, pytest.mark.contract]


class AtomicCursor:
    def __init__(
        self,
        *,
        fail_audit: bool = False,
        stale: bool = False,
        parent_chunk_id: str | None = None,
    ):
        self.fail_audit = fail_audit
        self.stale = stale
        self.parent_chunk_id = parent_chunk_id
        self.executions = []
        self.description = []
        self._row = None
        self._rows = []
        self.rowcount = 0

    def execute(self, sql, params=None):
        normalized = " ".join(sql.split()).upper()
        self.executions.append(normalized)
        if "FROM USER_TAB_COLUMNS" in normalized:
            table = (params or {}).get("table_name")
            self._rows = (
                [("CONTENT", "CLOB"), ("AUTO_METADATA", "CLOB")]
                if table == "DOCUMENT_CHUNK_REVISIONS"
                else [
                    ("CONTENT", "CLOB"),
                    ("ORIGINAL_CONTENT", "CLOB"),
                    ("AUTO_METADATA", "CLOB"),
                    ("EMBEDDING", "VECTOR"),
                ]
            )
        elif (
            normalized.startswith("SELECT * FROM DOCUMENT_CHUNKS")
            and "FOR UPDATE" in normalized
        ):
            self.description = [
                ("ID",),
                ("DOCUMENT_ID",),
                ("CONTENT",),
                ("AUTO_METADATA",),
                ("IS_ENABLED",),
                ("REVISION",),
                ("PARENT_CHUNK_ID",),
            ]
            self._row = (
                None
                if self.stale
                else (
                    "chunk-1",
                    "doc-1",
                    "old content",
                    {"language": "fa"},
                    1,
                    1,
                    self.parent_chunk_id,
                )
            )
        elif normalized.startswith("UPDATE DOCUMENT_CHUNKS"):
            self.rowcount = 1
        elif normalized.startswith("INSERT INTO DOCUMENT_CHUNK_REVISIONS"):
            if self.fail_audit:
                raise RuntimeError("audit insert failed")
        elif normalized.startswith("SELECT DISTINCT GROUPS.ID"):
            self._rows = [("group-1",)]
        elif normalized.startswith("DELETE FROM CONTEXT_GROUP"):
            self._rows = []
        elif normalized.startswith("SELECT * FROM DOCUMENT_CHUNKS"):
            self.description = [
                ("ID",),
                ("DOCUMENT_ID",),
                ("CONTENT",),
                ("REVISION",),
            ]
            self._row = ("chunk-1", "doc-1", "new content", 2)
        return self

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._row

    def setinputsizes(self, **_kwargs):
        return None

    def close(self):
        return None


class AtomicConnection:
    def __init__(self, cursor):
        self.cursor_value = cursor
        self.commits = 0
        self.rollbacks = 0

    def cursor(self):
        return self.cursor_value

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        return None


def _run_atomic_update(monkeypatch, cursor):
    connection = AtomicConnection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)
    monkeypatch.setattr(oracle_db, "_SPECIAL_COLUMN_CACHE", {})
    result = oracle_db.OracleClient().update_chunk_with_revision(
        chunk_id="chunk-1",
        document_id="doc-1",
        expected_revision=1,
        update_values={
            "content": "new content",
            "char_count": 11,
            "embedding": [0.1, 0.2],
            "auto_metadata": {"language": "fa"},
        },
        edited_by="user-1",
        reason="correction",
    )
    return result, connection


def test_atomic_chunk_edit_commits_update_and_audit_together(monkeypatch):
    cursor = AtomicCursor()
    result, connection = _run_atomic_update(monkeypatch, cursor)
    assert result["revision"] == 2
    assert connection.commits == 1
    assert connection.rollbacks == 0
    assert any(sql.startswith("UPDATE DOCUMENT_CHUNKS") for sql in cursor.executions)
    assert any(
        sql.startswith("INSERT INTO DOCUMENT_CHUNK_REVISIONS")
        for sql in cursor.executions
    )
    assert any(
        sql.startswith("DELETE FROM CONTEXT_GROUP_MEMBERS") for sql in cursor.executions
    )
    assert any(
        sql.startswith("DELETE FROM CONTEXT_GROUPS") for sql in cursor.executions
    )


def test_atomic_chunk_edit_rolls_back_both_writes_on_audit_failure(monkeypatch):
    cursor = AtomicCursor(fail_audit=True)
    connection = AtomicConnection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)
    monkeypatch.setattr(oracle_db, "_SPECIAL_COLUMN_CACHE", {})
    with pytest.raises(RuntimeError, match="audit insert failed"):
        oracle_db.OracleClient().update_chunk_with_revision(
            chunk_id="chunk-1",
            document_id="doc-1",
            expected_revision=1,
            update_values={"content": "new content"},
            edited_by="user-1",
        )
    assert connection.commits == 0
    assert connection.rollbacks == 1


def test_atomic_chunk_edit_rejects_stale_revision_without_writes(monkeypatch):
    cursor = AtomicCursor(stale=True)
    connection = AtomicConnection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)
    with pytest.raises(oracle_db.ConcurrentChunkUpdateError):
        oracle_db.OracleClient().update_chunk_with_revision(
            chunk_id="chunk-1",
            document_id="doc-1",
            expected_revision=1,
            update_values={"content": "new content"},
            edited_by="user-1",
        )
    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert not any(sql.startswith("UPDATE ") for sql in cursor.executions)


def test_atomic_child_edit_refreshes_parent_inside_same_transaction(monkeypatch):
    calls = []

    def capture_refresh(cursor, **kwargs):
        calls.append((cursor, kwargs))

    monkeypatch.setattr(oracle_db, "_refresh_parent_chunk_locked", capture_refresh)
    cursor = AtomicCursor(parent_chunk_id="parent-1")
    _result, connection = _run_atomic_update(monkeypatch, cursor)

    assert calls == [
        (
            cursor,
            {
                "parent_chunk_id": "parent-1",
                "document_id": "doc-1",
                "edited_by": "user-1",
            },
        )
    ]
    assert connection.commits == 1


class ParentRefreshCursor:
    def __init__(self, children):
        self.children = children
        self._row = None
        self._rows = []
        self.update_sql = ""
        self.update_params = {}

    def execute(self, sql, params=None):
        normalized = " ".join(sql.split()).upper()
        if normalized.startswith("SELECT ORIGINAL_CONTENT"):
            self._row = ({"is_parent_chunk": True, "child_chunk_ids": ["old"]},)
        elif normalized.startswith("SELECT CHILD.ID"):
            self._rows = list(self.children)
        elif normalized.startswith("UPDATE DOCUMENT_CHUNKS"):
            self.update_sql = normalized
            self.update_params = dict(params or {})
        return self

    def fetchone(self):
        return self._row

    def fetchall(self):
        return self._rows

    def setinputsizes(self, **_kwargs):
        return None


def test_parent_refresh_rebuilds_overlap_free_content_and_provenance(monkeypatch):
    cursor = ParentRefreshCursor(
        [
            ("child-1", "alpha beta", 4),
            ("child-2", "beta gamma", 5),
        ]
    )
    monkeypatch.setattr(
        oracle_db,
        "_SPECIAL_COLUMN_CACHE",
        {"DOCUMENT_CHUNKS": {"content": "CLOB", "original_content": "CLOB"}},
    )

    oracle_db._refresh_parent_chunk_locked(
        cursor,
        parent_chunk_id="parent-1",
        document_id="doc-1",
        edited_by="user-1",
    )

    assert cursor.update_params["content"] == "alpha beta\n\ngamma"
    original = json.loads(cursor.update_params["original_content"])
    assert original["child_chunk_ids"] == ["child-1", "child-2"]
    assert original["child_count"] == 2
    assert original["child_pages"] == [4, 5]
    assert original["page_end"] == 5
    assert "EMBEDDING = NULL" in cursor.update_sql
    assert "LEXICAL_CONTENT = NULL" in cursor.update_sql


def test_parent_refresh_disables_single_child_parent(monkeypatch):
    cursor = ParentRefreshCursor([("child-1", "only child", 4)])
    monkeypatch.setattr(oracle_db, "_SPECIAL_COLUMN_CACHE", {})

    oracle_db._refresh_parent_chunk_locked(
        cursor,
        parent_chunk_id="parent-1",
        document_id="doc-1",
        edited_by="user-1",
    )

    assert "IS_ENABLED = 0" in cursor.update_sql
    assert "EMBEDDING = NULL" in cursor.update_sql
    assert "LEXICAL_CONTENT = NULL" in cursor.update_sql
