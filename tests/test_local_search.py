from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.rag.retrieval import index as retrieval
from src.rag.retrieval.local_search import (
    cosine_similarity,
    lexical_search_text,
    materialized_lexical_search_text,
    rank_keyword_chunks,
    rank_vector_chunks,
)

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def _chunk(
    chunk_id: str,
    content: str,
    embedding,
    *,
    original_content=None,
) -> dict:
    return {
        "id": chunk_id,
        "document_id": "doc-1",
        "chunk_index": int(chunk_id.rsplit("-", 1)[-1]),
        "content": content,
        "embedding": embedding,
        "original_content": original_content or {},
        "type": ["text"],
    }


def test_cosine_similarity_accepts_oracle_and_json_vectors_safely():
    assert cosine_similarity([1.0, 0.0], "[1.0, 0.0]") == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([1.0, float("nan")], [1.0, 0.0]) == 0.0


def test_vector_ranking_preserves_similarity_and_rejects_invalid_chunks():
    chunks = [
        _chunk("chunk-0", "exact", "[1.0, 0.0]"),
        _chunk("chunk-1", "partial", [0.8, 0.2]),
        _chunk("chunk-2", "wrong dimension", [1.0, 0.0, 0.0]),
        _chunk(
            "chunk-3",
            "parent",
            [1.0, 0.0],
            original_content={"is_parent_chunk": True},
        ),
        _chunk(
            "chunk-4",
            "untrusted image placeholder",
            [1.0, 0.0],
            original_content={"retrieval_enrichment": {"should_index": False}},
        ),
    ]

    ranked = rank_vector_chunks(chunks, [1.0, 0.0], limit=10, threshold=0.0)

    assert [chunk["id"] for chunk in ranked] == ["chunk-0", "chunk-1"]
    assert ranked[0]["similarity"] == pytest.approx(1.0)
    assert ranked[1]["similarity"] > 0.9
    assert all("embedding" not in chunk for chunk in ranked)
    assert "similarity" not in chunks[0]


def test_keyword_ranking_uses_grounded_enrichment_without_replacing_content():
    enriched = _chunk(
        "chunk-0",
        "نمودار معماری",
        [1.0, 0.0],
        original_content={
            "retrieval_enrichment": {
                "should_index": True,
                "summary": "این تصویر مؤلفه Sampling را نمایش می‌دهد",
                "literal_search_terms": ["MCP", "Roots"],
            }
        },
    )
    unrelated = _chunk("chunk-1", "متن مربوط به امنیت شبکه", [0.0, 1.0])

    assert "Sampling" in lexical_search_text(enriched)
    ranked = rank_keyword_chunks(
        [unrelated, enriched],
        "Sampling MCP",
        limit=5,
    )

    assert [chunk["id"] for chunk in ranked] == ["chunk-0"]
    assert ranked[0]["content"] == "نمودار معماری"
    assert ranked[0]["_bm25_score"] > 0.0
    assert "embedding" not in ranked[0]


def test_materialized_lexical_text_preserves_raw_and_canonical_persian_forms():
    chunk = _chunk("chunk-0", "کتاب‌ها و پرونده‌های کاربران", [1.0, 0.0])

    materialized = materialized_lexical_search_text(chunk)

    assert "کتاب‌ها" in materialized
    assert len(materialized) >= len(lexical_search_text(chunk))


def test_retrieval_uses_independent_local_search_without_oracle_search_rpc(
    monkeypatch,
):
    rows = [
        _chunk("chunk-0", "MCP client architecture", [1.0, 0.0]),
        _chunk("chunk-1", "unrelated text", [0.0, 1.0]),
    ]

    class Database:
        def __init__(self):
            self.loads = 0

        def fetch_active_document_chunks(self, document_ids):
            assert document_ids == ["doc-1"]
            self.loads += 1
            return rows

        def rpc(self, name, _payload):
            raise AssertionError(f"Search RPC must not be used: {name}")

    database = Database()
    monkeypatch.setattr(retrieval, "oracle", database)
    monkeypatch.setitem(
        retrieval.openAI,
        "embeddings",
        SimpleNamespace(embed_query=lambda _query: [1.0, 0.0]),
    )

    results = retrieval.hybrid_search(
        "MCP client",
        ["doc-1"],
        {
            "chunks_per_search": 5,
            "vector_weight": 0.5,
            "keyword_weight": 0.5,
            "vector_backend": "local",
            "keyword_backend": "local_bm25",
        },
    )

    assert database.loads == 1
    assert results[0]["id"] == "chunk-0"
    assert results[0]["similarity"] == pytest.approx(1.0)


def test_oracle_text_candidates_are_reranked_with_existing_persian_bm25(monkeypatch):
    candidates = [
        _chunk("chunk-0", "امنیت شبکه", [0.0, 1.0]),
        _chunk("chunk-1", "معماری MCP و قابلیت Sampling", [1.0, 0.0]),
    ]
    for rank, candidate in enumerate(candidates):
        candidate["_oracle_text_score"] = float(100 - rank)

    monkeypatch.setattr(
        retrieval,
        "oracle_text_candidates",
        lambda query, document_ids, limit: candidates,
    )

    results = retrieval.keyword_search(
        "Sampling MCP",
        ["doc-1"],
        {"chunks_per_search": 5, "keyword_backend": "oracle_text_hybrid"},
    )

    assert [chunk["id"] for chunk in results] == ["chunk-1"]
    assert results[0]["_bm25_score"] > 0
    assert results[0]["_oracle_text_score"] == 99.0
    assert results[0]["_retrieval_backend"] == "oracle_text_plus_persian_bm25"


def test_empty_oracle_text_candidates_fall_back_to_full_local_bm25(monkeypatch):
    local_candidates = [_chunk("chunk-0", "معماری MCP", [1.0, 0.0])]
    monkeypatch.setattr(retrieval, "oracle_text_candidates", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        retrieval,
        "_load_local_search_candidates",
        lambda _document_ids: local_candidates,
    )

    results = retrieval.keyword_search(
        "MCP",
        ["doc-1"],
        {"chunks_per_search": 5, "keyword_backend": "oracle_text_hybrid"},
    )

    assert results[0]["id"] == "chunk-0"
    assert results[0]["_retrieval_backend"] == "local_zero_candidate_fallback"


def test_chunk_metadata_prefilter_keeps_local_exact_ranking(monkeypatch):
    candidates = [_chunk("chunk-0", "MCP client", [1.0, 0.0])]
    monkeypatch.setattr(
        retrieval,
        "oracle_vector_candidates",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Oracle candidates must not bypass chunk metadata prefilter")
        ),
    )
    monkeypatch.setitem(
        retrieval.openAI,
        "embeddings",
        SimpleNamespace(embed_query=lambda _query: [1.0, 0.0]),
    )

    results = retrieval.vector_search(
        "MCP",
        ["doc-1"],
        {"chunks_per_search": 5, "vector_backend": "oracle_exact"},
        candidates,
    )

    assert results[0]["id"] == "chunk-0"
    assert results[0]["_retrieval_backend"] == "local_metadata_prefilter"
