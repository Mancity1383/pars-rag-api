from __future__ import annotations

import pytest

from src.rag.ingestion import spreadsheet_storage


class _MissingDocumentCursor:
    def __init__(self):
        self.executions = []
        self.closed = False

    def execute(self, sql, params=None):
        self.executions.append((" ".join(sql.split()), params or {}))

    def fetchone(self):
        return None

    def close(self):
        self.closed = True


class _Connection:
    def __init__(self):
        self.cursor_instance = _MissingDocumentCursor()
        self.rollbacks = 0
        self.commits = 0
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def rollback(self):
        self.rollbacks += 1

    def commit(self):
        self.commits += 1

    def close(self):
        self.closed = True


def test_relational_replacement_aborts_if_document_was_deleted(monkeypatch):
    connection = _Connection()
    monkeypatch.setattr(spreadsheet_storage, "ensure_spreadsheet_schema", lambda: None)
    monkeypatch.setattr(spreadsheet_storage, "get_connection", lambda: connection)

    with pytest.raises(RuntimeError, match="Document was deleted"):
        spreadsheet_storage.replace_spreadsheet_relational_data(
            {
                "id": "deleted-document",
                "project_id": "project-a",
                "filename": "data.xlsx",
            },
            [],
            require_document_exists=True,
        )

    assert connection.rollbacks == 1
    assert connection.commits == 0
    assert connection.closed
    assert connection.cursor_instance.closed
    assert "FOR UPDATE" in connection.cursor_instance.executions[0][0]


def test_superseded_ingestion_cannot_delete_relational_projection(monkeypatch):
    connection = _Connection()
    monkeypatch.setattr(spreadsheet_storage, "ensure_spreadsheet_schema", lambda: None)
    monkeypatch.setattr(spreadsheet_storage, "get_connection", lambda: connection)

    deleted = spreadsheet_storage.delete_spreadsheet_relational_data(
        document_id="document-1",
        project_id="project-a",
        ingestion_run_id="run-loser",
    )

    assert deleted is False
    assert connection.rollbacks == 1
    assert connection.commits == 0
    assert len(connection.cursor_instance.executions) == 1
    assert "ingestion_run_id" in connection.cursor_instance.executions[0][0]
