from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from src.config.index import appConfig
from src.rag.retrieval import bm25s_backend, local_search

pytestmark = [pytest.mark.unit, pytest.mark.contract, pytest.mark.persian]


def _chunks(*, revision: int = 1) -> list[dict]:
    return [
        {
            "id": "chunk-contract",
            "document_id": "doc-1",
            "generation_id": "generation-1",
            "revision": revision,
            "is_enabled": True,
            "chunk_index": 0,
            "content": "قرارداد AB-1403-125 برای واحد شبکه تصویب شد",
        },
        {
            "id": "chunk-guide",
            "document_id": "doc-1",
            "generation_id": "generation-1",
            "revision": revision,
            "is_enabled": True,
            "chunk_index": 1,
            "content": "راهنمای عمومی نگهداری سامانه و پشتیبان‌گیری",
        },
    ]


@pytest.fixture(autouse=True)
def isolated_bm25s_cache():
    bm25s_backend.reset_bm25s_cache_for_tests()
    appConfig.update(
        {
            "keyword_scoring_engine": "bm25s",
            "bm25s_cache_enabled": True,
            "bm25s_cache_max_entries": 4,
            "bm25s_cache_max_mb": 64,
            "bm25s_cache_ttl_seconds": 1800,
            "bm25s_fallback_enabled": True,
        }
    )
    yield
    bm25s_backend.reset_bm25s_cache_for_tests()


def test_cached_bm25s_preserves_exact_identifier_ranking():
    first = local_search.rank_keyword_chunks(
        _chunks(),
        "AB-1403-125",
        cache_namespace="project:doc-1",
    )
    second = local_search.rank_keyword_chunks(
        _chunks(),
        "AB-1403-125",
        cache_namespace="project:doc-1",
    )

    assert [row["id"] for row in first] == ["chunk-contract"]
    assert first[0]["_keyword_engine"] == "bm25s_built"
    assert second[0]["_keyword_engine"] == "bm25s_cached"
    assert second[0]["_bm25_score"] == pytest.approx(first[0]["_bm25_score"])
    assert bm25s_backend.bm25s_cache_info()["builds"] == 1
    assert bm25s_backend.bm25s_cache_info()["hits"] == 1


def test_revision_change_builds_a_new_index_instead_of_serving_stale_content():
    local_search.rank_keyword_chunks(
        _chunks(revision=1), "AB-1403-125", cache_namespace="project:doc-1"
    )
    changed = _chunks(revision=2)
    changed[0]["content"] = "این قرارداد لغو و شناسه آن حذف شد"
    result = local_search.rank_keyword_chunks(
        changed, "AB-1403-125", cache_namespace="project:doc-1"
    )

    assert result == []
    info = bm25s_backend.bm25s_cache_info()
    assert info["builds"] == 2
    assert info["entries"] == 2


def test_document_invalidation_removes_only_affected_indexes():
    local_search.rank_keyword_chunks(
        _chunks(), "AB-1403-125", cache_namespace="project:doc-1"
    )

    assert bm25s_backend.invalidate_bm25s_indexes(["doc-1"]) == 1
    assert bm25s_backend.bm25s_cache_info()["entries"] == 0
    assert bm25s_backend.bm25s_cache_info()["invalidations"] == 1


def test_bm25s_failure_falls_back_to_python_bm25(monkeypatch):
    def fail(**_kwargs):
        raise ImportError("bm25s unavailable")

    monkeypatch.setattr(local_search, "get_or_build_bm25s_index", fail)

    result = local_search.rank_keyword_chunks(_chunks(), "AB-1403-125")

    assert result[0]["id"] == "chunk-contract"
    assert result[0]["_keyword_engine"] == "python_bm25_fallback"


def test_bm25s_failure_is_visible_when_fallback_is_disabled(monkeypatch):
    appConfig["bm25s_fallback_enabled"] = False
    monkeypatch.setattr(
        local_search,
        "get_or_build_bm25s_index",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("build failed")),
    )

    with pytest.raises(RuntimeError, match="build failed"):
        local_search.rank_keyword_chunks(_chunks(), "AB-1403-125")


def test_same_cache_key_uses_single_build_across_concurrent_callers(monkeypatch):
    builds = 0

    def fake_build(documents):
        nonlocal builds
        builds += 1
        return bm25s_backend.BM25SIndex(
            retriever=object(),
            document_count=len(documents),
            estimated_size_bytes=128,
        )

    monkeypatch.setattr(bm25s_backend, "build_bm25s_index", fake_build)

    def get_index(_call_number):
        return bm25s_backend.get_or_build_bm25s_index(
            cache_key="same-corpus",
            document_ids=["doc-1"],
            tokenized_documents_factory=lambda: [["قرارداد"]],
        )[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        indexes = list(pool.map(get_index, range(16)))

    assert builds == 1
    assert all(index is indexes[0] for index in indexes)
    assert bm25s_backend.bm25s_cache_info()["entries"] == 1
