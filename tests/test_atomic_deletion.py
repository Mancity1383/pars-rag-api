from __future__ import annotations

import pytest

from src.services import oracle_db

pytestmark = [pytest.mark.unit]


class _Cursor:
    def __init__(
        self,
        *,
        document_row=None,
        project_row=None,
        documents=None,
        chat_row=None,
        owned_chat_row=("chat-1",),
        owned_project_row=("project-1",),
        fail_on: str | None = None,
        final_rowcount: int = 1,
    ):
        self.document_row = document_row
        self.project_row = project_row
        self.documents = list(documents or [])
        self.chat_row = chat_row
        self.owned_chat_row = owned_chat_row
        self.owned_project_row = owned_project_row
        self.fail_on = fail_on
        self.final_rowcount = final_rowcount
        self.description = []
        self.rowcount = 0
        self.executed: list[str] = []
        self._one = None
        self._many = []
        self.closed = False
        self.input_sizes = {}
        self.last_params = None

    def execute(self, statement, _params=None):
        sql = " ".join(str(statement).split())
        self.executed.append(sql)
        self.last_params = _params
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError("injected deletion failure")
        if sql.startswith("SELECT * FROM project_documents"):
            self.description = [("ID",), ("PROJECT_ID",), ("S3_KEY",)]
            self._one = self.document_row
        elif sql.startswith("SELECT * FROM projects"):
            self.description = [("ID",), ("CLERK_ID",), ("NAME",)]
            self._one = self.project_row
        elif sql.startswith("SELECT id, s3_key FROM project_documents"):
            self.description = [("ID",), ("S3_KEY",)]
            self._many = self.documents
        elif sql.startswith("SELECT * FROM chats"):
            self.description = [("ID",), ("CLERK_ID",), ("PROJECT_ID",)]
            self._one = self.chat_row
        elif sql.startswith("SELECT c.id FROM chats c JOIN projects p"):
            self.description = [("ID",)]
            self._one = self.owned_chat_row
        elif sql.startswith("SELECT id FROM projects WHERE id ="):
            self.description = [("ID",)]
            self._one = self.owned_project_row
        if sql.startswith(
            (
                "DELETE FROM project_documents WHERE id =",
                "DELETE FROM projects WHERE id =",
                "DELETE FROM chats WHERE id =",
            )
        ):
            self.rowcount = self.final_rowcount

    def fetchone(self):
        return self._one

    def fetchall(self):
        return self._many

    def setinputsizes(self, **values):
        self.input_sizes.update(values)

    def close(self):
        self.closed = True


class _Connection:
    def __init__(self, cursor):
        self._cursor = cursor
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def cursor(self):
        return self._cursor

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


def test_owned_document_deletion_commits_all_derived_cleanup(monkeypatch):
    cursor = _Cursor(
        document_row=("doc-1", "project-1", "projects/p/documents/d.pdf")
    )
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    deleted = oracle_db.OracleClient().delete_owned_document(
        document_id="doc-1",
        project_id="project-1",
        owner_id="owner-1",
    )

    assert deleted == {
        "id": "doc-1",
        "project_id": "project-1",
        "s3_key": "projects/p/documents/d.pdf",
    }
    assert connection.commits == 1
    assert connection.rollbacks == 0
    assert any("DELETE FROM spreadsheet_cells" in sql for sql in cursor.executed)
    assert any("DELETE FROM document_chunks" in sql for sql in cursor.executed)


def test_owned_document_deletion_rolls_back_everything_on_late_failure(monkeypatch):
    cursor = _Cursor(
        document_row=("doc-1", "project-1", "stored.pdf"),
        final_rowcount=0,
    )
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    with pytest.raises(RuntimeError, match="disappeared"):
        oracle_db.OracleClient().delete_owned_document(
            document_id="doc-1",
            project_id="project-1",
            owner_id="owner-1",
        )

    assert connection.commits == 0
    assert connection.rollbacks == 1


def test_owned_project_deletion_returns_files_and_commits(monkeypatch):
    cursor = _Cursor(
        project_row=("project-1", "owner-1", "Project"),
        documents=[("doc-1", "stored.pdf"), ("doc-2", None)],
    )
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    project, documents = oracle_db.OracleClient().delete_owned_project(
        project_id="project-1",
        owner_id="owner-1",
    )

    assert project == {
        "id": "project-1",
        "clerk_id": "owner-1",
        "name": "Project",
    }
    assert documents == [
        {"id": "doc-1", "s3_key": "stored.pdf"},
        {"id": "doc-2", "s3_key": None},
    ]
    assert connection.commits == 1
    assert connection.rollbacks == 0


def test_owned_project_deletion_is_atomic_on_middle_failure(monkeypatch):
    cursor = _Cursor(
        project_row=("project-1", "owner-1", "Project"),
        documents=[("doc-1", "stored.pdf")],
        fail_on="DELETE FROM messages",
    )
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    with pytest.raises(RuntimeError, match="injected deletion failure"):
        oracle_db.OracleClient().delete_owned_project(
            project_id="project-1",
            owner_id="owner-1",
        )

    assert connection.commits == 0
    assert connection.rollbacks == 1


def test_owned_chat_deletion_rolls_back_messages_on_late_failure(monkeypatch):
    cursor = _Cursor(
        chat_row=("chat-1", "owner-1", "project-1"),
        final_rowcount=0,
    )
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    with pytest.raises(RuntimeError, match="chat disappeared"):
        oracle_db.OracleClient().delete_owned_chat(
            chat_id="chat-1",
            owner_id="owner-1",
        )

    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert any("DELETE FROM messages" in sql for sql in cursor.executed)


def test_owned_message_creation_locks_scope_and_serializes_citations(monkeypatch):
    cursor = _Cursor()
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    message = oracle_db.OracleClient().create_owned_chat_message(
        project_id="project-1",
        chat_id="chat-1",
        owner_id="owner-1",
        content="پاسخ مستند",
        role="assistant",
        citations=[{"source_id": "S1"}],
    )

    assert message is not None
    assert message["citations"] == [{"source_id": "S1"}]
    assert connection.commits == 1
    insert_sql = next(sql for sql in cursor.executed if sql.startswith("INSERT"))
    assert "INSERT INTO messages" in insert_sql
    assert cursor.last_params["citations"] == '[{"source_id": "S1"}]'


def test_owned_message_creation_rejects_missing_scope_without_insert(monkeypatch):
    cursor = _Cursor(owned_chat_row=None)
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    message = oracle_db.OracleClient().create_owned_chat_message(
        project_id="project-1",
        chat_id="chat-1",
        owner_id="attacker",
        content="nope",
        role="user",
    )

    assert message is None
    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert not any(sql.startswith("INSERT") for sql in cursor.executed)


def test_owned_chat_creation_locks_project_before_insert(monkeypatch):
    cursor = _Cursor()
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    chat = oracle_db.OracleClient().create_owned_chat(
        project_id="project-1",
        owner_id="owner-1",
        title="Research",
    )

    assert chat is not None
    assert chat["project_id"] == "project-1"
    assert chat["clerk_id"] == "owner-1"
    assert connection.commits == 1
    assert cursor.executed[0].endswith("FOR UPDATE")
    assert any("INSERT INTO chats" in sql for sql in cursor.executed)


def test_owned_document_creation_locks_project_and_serializes_lobs(monkeypatch):
    cursor = _Cursor()
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    document = oracle_db.OracleClient().create_owned_project_document(
        project_id="project-1",
        owner_id="owner-1",
        values={
            "filename": "https://example.com/report",
            "s3_key": "",
            "file_size": 0,
            "file_type": "text/html",
            "source_type": "url",
            "source_url": "https://example.com/report",
            "auto_metadata": {"language": "fa"},
        },
    )

    assert document is not None
    assert document["project_id"] == "project-1"
    assert connection.commits == 1
    assert cursor.executed[0].endswith("FOR UPDATE")
    assert any("INSERT INTO project_documents" in sql for sql in cursor.executed)
    assert cursor.last_params["auto_metadata"] == '{"language": "fa"}'


def test_owned_document_creation_rejects_deleted_project(monkeypatch):
    cursor = _Cursor(owned_project_row=None)
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    document = oracle_db.OracleClient().create_owned_project_document(
        project_id="deleted-project",
        owner_id="owner-1",
        values={
            "filename": "report.pdf",
            "s3_key": "stored.pdf",
            "file_size": 10,
            "file_type": "application/pdf",
        },
    )

    assert document is None
    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert not any(sql.startswith("INSERT") for sql in cursor.executed)


def test_project_and_settings_creation_commits_once(monkeypatch):
    cursor = _Cursor()
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    project = oracle_db.OracleClient().create_project_with_settings(
        owner_id="owner-1",
        name="Research",
        description="Persian enterprise PDFs",
        settings={
            "embedding_model": "model-a",
            "metadata_filters": {"language": "fa"},
            "cross_language_targets": ["en"],
        },
    )

    assert project["clerk_id"] == "owner-1"
    assert connection.commits == 1
    assert connection.rollbacks == 0
    assert cursor.executed[0].startswith("INSERT INTO projects")
    assert cursor.executed[1].startswith("INSERT INTO project_settings")


def test_project_creation_rolls_back_if_settings_insert_fails(monkeypatch):
    cursor = _Cursor(fail_on="INSERT INTO project_settings")
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_db, "get_connection", lambda: connection)

    with pytest.raises(RuntimeError, match="injected deletion failure"):
        oracle_db.OracleClient().create_project_with_settings(
            owner_id="owner-1",
            name="Research",
            description=None,
            settings={"embedding_model": "model-a"},
        )

    assert connection.commits == 0
    assert connection.rollbacks == 1
