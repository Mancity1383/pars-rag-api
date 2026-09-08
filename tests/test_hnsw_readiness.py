import pytest

from src.rag.retrieval.oracle_search import _assert_hnsw_ready
from src.services import oracle_db


class _Cursor:
    def __init__(self, index):
        self.index = index
        self.sql = None

    def execute(self, sql, params=None):
        self.sql = " ".join(sql.split())

    def fetchone(self):
        return self.index


def test_hnsw_ddl_uses_configured_target_accuracy(monkeypatch):
    monkeypatch.setitem(oracle_db.appConfig, "oracle_vector_target_accuracy", 87)

    ddl = oracle_db._document_chunks_hnsw_ddl()

    assert "ORGANIZATION INMEMORY NEIGHBOR GRAPH" in ddl
    assert "DISTANCE COSINE WITH TARGET ACCURACY 87" in ddl


def test_hnsw_readiness_accepts_only_valid_hnsw_index():
    _assert_hnsw_ready(
        _Cursor(
            (
                "DOCUMENT_CHUNKS",
                "VECTOR",
                "INMEMORY_NEIGHBOR_GRAPH_HNSW",
                "VALID",
            )
        )
    )

    with pytest.raises(RuntimeError, match="requires a valid"):
        _assert_hnsw_ready(_Cursor(None))

    with pytest.raises(RuntimeError, match="requires a valid"):
        _assert_hnsw_ready(_Cursor(("DOCUMENT_CHUNKS", "NORMAL", None, "VALID")))

    with pytest.raises(RuntimeError, match="requires a valid"):
        _assert_hnsw_ready(
            _Cursor(
                (
                    "OTHER_TABLE",
                    "VECTOR",
                    "INMEMORY_NEIGHBOR_GRAPH_HNSW",
                    "VALID",
                )
            )
        )
