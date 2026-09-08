from __future__ import annotations

from src.services import oracle_rpc_query


class _Cursor:
    def __init__(self, row):
        self.row = row
        self.executions = []
        self.closed = False

    def execute(self, sql, params=None):
        self.executions.append((" ".join(sql.split()), params))

    def fetchone(self):
        return self.row

    def close(self):
        self.closed = True


class _Connection:
    def __init__(self, row):
        self.cursor_instance = _Cursor(row)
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


def test_queued_document_is_atomically_claimed(monkeypatch):
    connection = _Connection(("generation-old", None, "queued"))
    monkeypatch.setattr(oracle_rpc_query, "get_connection", lambda: connection)

    result = oracle_rpc_query.OracleRPCQueryBuilder(
        "claim_document_ingestion",
        {
            "p_document_id": "document-1",
            "p_ingestion_run_id": "run-new",
        },
    ).execute()

    assert result.data[0]["claimed"] is True
    assert result.data[0]["current_active_generation_id"] == "generation-old"
    assert connection.commits == 1
    assert connection.rollbacks == 0
    assert "ingestion_run_id = :run_id" in connection.cursor_instance.executions[1][0]


def test_competing_active_ingestion_cannot_take_ownership(monkeypatch):
    connection = _Connection(("generation-old", "run-winner", "chunking"))
    monkeypatch.setattr(oracle_rpc_query, "get_connection", lambda: connection)

    result = oracle_rpc_query.OracleRPCQueryBuilder(
        "claim_document_ingestion",
        {
            "p_document_id": "document-1",
            "p_ingestion_run_id": "run-loser",
        },
    ).execute()

    assert result.data[0]["claimed"] is False
    assert result.data[0]["current_ingestion_run_id"] == "run-winner"
    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert len(connection.cursor_instance.executions) == 1


def test_generation_activation_rejects_superseded_run(monkeypatch):
    connection = _Connection(("generation-old", "run-winner"))
    monkeypatch.setattr(oracle_rpc_query, "get_connection", lambda: connection)

    result = oracle_rpc_query.OracleRPCQueryBuilder(
        "activate_context_groups_and_generation",
        {
            "p_document_id": "document-1",
            "p_new_generation_id": "generation-loser",
            "p_previous_generation_id": "generation-old",
            "p_ingestion_run_id": "run-loser",
        },
    ).execute()

    assert result.data[0]["activated"] is False
    assert result.data[0]["current_ingestion_run_id"] == "run-winner"
    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert len(connection.cursor_instance.executions) == 1
