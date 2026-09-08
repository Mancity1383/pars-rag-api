from __future__ import annotations

import pytest

from src.rag.retrieval import oracle_search

pytestmark = [pytest.mark.unit, pytest.mark.contract, pytest.mark.oracle]


class _Cursor:
    def __init__(self, row, description):
        self.row = row
        self.description = description
        self.executions = []
        self.closed = False

    def execute(self, sql, params=None):
        self.executions.append((" ".join(sql.split()), params or {}))

    def fetchall(self):
        return [self.row]

    def close(self):
        self.closed = True


class _Connection:
    def __init__(self, cursor):
        self.cursor_instance = cursor
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def close(self):
        self.closed = True


def test_exact_vector_search_stays_in_oracle_and_returns_scores(monkeypatch):
    columns = [("ID",), ("DOCUMENT_ID",), ("CONTENT",), ("SIMILARITY",)]
    cursor = _Cursor(("chunk-1", "doc-1", "متن", 0.91), columns)
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_search, "get_connection", lambda: connection)
    monkeypatch.setitem(oracle_search.appConfig, "embedding_dimension", 3)

    results = oracle_search.vector_candidates(
        [1.0, 0.0, 0.0],
        ["doc-1"],
        limit=10,
        backend="oracle_exact",
    )

    sql, params = cursor.executions[0]
    assert "VECTOR_DISTANCE" in sql
    assert "FETCH FIRST 10 ROWS ONLY" in sql
    assert "APPROXIMATE" not in sql
    assert "dc.original_content, dc.section_id" in sql
    assert "pd.processing_status" in sql
    assert params["document_id_0"] == "doc-1"
    assert results[0]["_vector_score"] == pytest.approx(0.91)
    assert results[0]["_retrieval_backend"] == "oracle_exact"
    assert cursor.closed and connection.closed


def test_oracle_text_query_is_bounded_escaped_and_active_generation_only(monkeypatch):
    columns = [
        ("ID",),
        ("DOCUMENT_ID",),
        ("CONTENT",),
        ("ORACLE_TEXT_SCORE",),
    ]
    cursor = _Cursor(("chunk-2", "doc-1", "کد سفارش", 87), columns)
    connection = _Connection(cursor)
    monkeypatch.setattr(oracle_search, "get_connection", lambda: connection)
    monkeypatch.setattr(
        oracle_search,
        "tokenize_for_bm25",
        lambda _query: ["سفارش/1403/25", "پرداخت"],
    )

    results = oracle_search.text_candidates(
        "سفارش/1403/25 پرداخت",
        ["doc-1"],
        limit=50,
    )

    sql, params = cursor.executions[0]
    assert "CONTAINS(dc.lexical_content, :text_query, 1) > 0" in sql
    assert "pd.active_generation_id" in sql
    assert "pd.processing_status" in sql
    assert "FETCH FIRST 50 ROWS ONLY" in sql
    assert params["text_query"] == (
        "{سفارش/1403/25} OR {پرداخت} OR {سفارش} OR {1403} OR {25}"
    )
    assert results[0]["_oracle_text_score"] == 87.0
    assert results[0]["_retrieval_backend"] == "oracle_text_candidates"


@pytest.mark.parametrize(
    "embedding",
    [
        [0.0, 0.0, 0.0],
        [float("nan"), 0.0, 1.0],
        [float("inf"), 0.0, 1.0],
    ],
)
def test_oracle_vector_search_rejects_invalid_query_embeddings(
    monkeypatch,
    embedding,
):
    monkeypatch.setitem(oracle_search.appConfig, "embedding_dimension", 3)

    with pytest.raises(ValueError):
        oracle_search.vector_candidates(
            embedding,
            ["doc-1"],
            limit=10,
            backend="oracle_exact",
        )
