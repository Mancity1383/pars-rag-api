from __future__ import annotations

import pytest

from src.rag.retrieval.text_to_sql import catalog
from src.rag.retrieval.text_to_sql.catalog import CatalogLRUCache

pytestmark = pytest.mark.unit


def test_catalog_cache_is_bounded_and_lru():
    cache = CatalogLRUCache(maxsize=2, ttl_seconds=60)
    cache.put("a", [], [])
    cache.put("b", [], [])
    assert cache.get("a") == ([], [])
    cache.put("c", [], [])
    assert cache.get("b") is None
    assert cache.get("a") == ([], [])
    assert cache.get("c") == ([], [])
    assert len(cache) == 2


def test_catalog_cache_expires_entries_after_ttl(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(catalog.time, "monotonic", lambda: clock["now"])
    cache = CatalogLRUCache(maxsize=2, ttl_seconds=5)

    cache.put("project", [], [])
    clock["now"] += 4.9
    assert cache.get("project") == ([], [])
    clock["now"] += 0.2
    assert cache.get("project") is None
    assert len(cache) == 0
