from __future__ import annotations

import pytest

from src.services import oracle_db

pytestmark = [pytest.mark.unit]


class _Cursor:
    description = [("ID",)]

    def __init__(self):
        self.sql = ""

    def execute(self, sql, _params):
        self.sql = " ".join(sql.split())

    def fetchall(self):
        return [("message-1",)]

    def close(self):
        pass


class _Connection:
    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor

    def close(self):
        pass


def test_query_builder_applies_bounded_limit_after_order(monkeypatch):
    cursor = _Cursor()
    monkeypatch.setattr(
        oracle_db,
        "get_connection",
        lambda: _Connection(cursor),
    )

    result = (
        oracle_db.OracleQueryBuilder("messages")
        .select("id")
        .order("created_at", desc=True)
        .limit(10)
        .execute()
    )

    assert result.data == [{"id": "message-1"}]
    assert cursor.sql.endswith(
        "ORDER BY created_at DESC FETCH FIRST 10 ROWS ONLY"
    )


@pytest.mark.parametrize("value", [0, -1, 10_001])
def test_query_builder_rejects_unsafe_limits(value):
    with pytest.raises(ValueError, match="between 1 and 10000"):
        oracle_db.OracleQueryBuilder("messages").limit(value)
