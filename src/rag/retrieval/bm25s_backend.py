"""Cached bm25s scoring backend with deterministic Python-BM25 fallback hooks."""

from __future__ import annotations

import hashlib
import importlib
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger

logger = get_logger(__name__)


def _deep_size(value: Any, seen: set[int] | None = None) -> int:
    seen = seen or set()
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    size = sys.getsizeof(value)
    if hasattr(value, "nbytes"):
        try:
            return max(size, int(value.nbytes))
        except (TypeError, ValueError, OverflowError):
            pass
    if isinstance(value, dict):
        size += sum(
            _deep_size(key, seen) + _deep_size(item, seen)
            for key, item in value.items()
        )
    elif isinstance(value, (list, tuple, set, frozenset)):
        size += sum(_deep_size(item, seen) for item in value)
    return size


@dataclass(slots=True)
class BM25SIndex:
    """Read-only eager sparse index safe for concurrent retrieval calls."""

    retriever: Any
    document_count: int
    estimated_size_bytes: int

    def rank(self, query_tokens: list[str], *, limit: int) -> list[tuple[int, float]]:
        if not query_tokens or self.document_count == 0 or limit <= 0:
            return []
        result = self.retriever.retrieve(
            [query_tokens],
            k=min(int(limit), self.document_count),
            show_progress=False,
            n_threads=0,
            backend_selection="numpy",
        )
        return [
            (int(index), float(score))
            for index, score in zip(
                result.documents[0],
                result.scores[0],
                strict=True,
            )
        ]


@dataclass(slots=True)
class _CacheEntry:
    index: BM25SIndex
    document_ids: frozenset[str]
    created_at: float
    last_accessed_at: float


_CACHE: OrderedDict[str, _CacheEntry] = OrderedDict()
_BUILD_LOCKS: dict[str, threading.Lock] = {}
_LOCK = threading.RLock()
_STATS = {
    "hits": 0,
    "misses": 0,
    "builds": 0,
    "evictions": 0,
    "invalidations": 0,
}


def _load_bm25s_module():
    return importlib.import_module("bm25s")


def build_bm25s_index(tokenized_documents: list[list[str]]) -> BM25SIndex:
    """Build one Lucene-compatible bm25s index from project-canonical tokens."""

    bm25s = _load_bm25s_module()
    retriever = bm25s.BM25(
        k1=1.5,
        b=0.75,
        method="lucene",
        backend="numpy",
        csc_backend="numpy",
    )
    retriever.index(tokenized_documents, show_progress=False)
    estimated_size = _deep_size(
        {
            "scores": retriever.scores,
            "vocab": retriever.vocab_dict,
        }
    )
    return BM25SIndex(
        retriever=retriever,
        document_count=len(tokenized_documents),
        estimated_size_bytes=estimated_size,
    )


def candidate_index_fingerprint(
    candidates: Sequence[dict[str, Any]],
    *,
    namespace: str,
) -> str:
    """Fingerprint candidate identity/order and every production revision marker."""

    digest = hashlib.blake2b(digest_size=20)
    digest.update(namespace.encode("utf-8", errors="surrogatepass"))
    digest.update(b"\0bm25s-lucene-k1=1.5-b=0.75-tokenizer=v1\0")
    for position, chunk in enumerate(candidates):
        values = (
            position,
            chunk.get("id"),
            chunk.get("document_id"),
            chunk.get("generation_id"),
            chunk.get("revision"),
            chunk.get("is_enabled"),
            chunk.get("chunk_index"),
        )
        digest.update(repr(values).encode("utf-8", errors="surrogatepass"))
        digest.update(b"\0")
        # Production rows always carry id/revision. Test adapters and legacy
        # rows may not, so include lexical fields to prevent stale cache hits.
        if not chunk.get("id") or chunk.get("revision") is None:
            fallback_values = (
                chunk.get("content"),
                chunk.get("section_path"),
                chunk.get("original_content"),
                chunk.get("generated_questions"),
                chunk.get("generated_keywords"),
                chunk.get("toc_path"),
            )
            digest.update(
                repr(fallback_values).encode("utf-8", errors="surrogatepass")
            )
            digest.update(b"\0")
    return digest.hexdigest()


def _cache_limits() -> tuple[int, int, float]:
    max_entries = max(0, int(appConfig.get("bm25s_cache_max_entries", 4)))
    max_bytes = max(0, int(appConfig.get("bm25s_cache_max_mb", 512))) * 1024 * 1024
    ttl_seconds = max(0.0, float(appConfig.get("bm25s_cache_ttl_seconds", 1800)))
    return max_entries, max_bytes, ttl_seconds


def _remove_expired_locked(now: float, ttl_seconds: float) -> None:
    if ttl_seconds <= 0:
        return
    expired = [
        key
        for key, entry in _CACHE.items()
        if now - entry.last_accessed_at >= ttl_seconds
    ]
    for key in expired:
        _CACHE.pop(key, None)
        _STATS["evictions"] += 1


def _insert_locked(key: str, entry: _CacheEntry) -> bool:
    max_entries, max_bytes, ttl_seconds = _cache_limits()
    if max_entries <= 0 or max_bytes <= 0:
        return False
    if entry.index.estimated_size_bytes > max_bytes:
        logger.warning(
            "bm25s_index_exceeds_cache_budget",
            index_mb=round(entry.index.estimated_size_bytes / (1024 * 1024), 2),
            cache_max_mb=round(max_bytes / (1024 * 1024), 2),
        )
        return False
    _remove_expired_locked(time.monotonic(), ttl_seconds)
    _CACHE[key] = entry
    _CACHE.move_to_end(key)
    while _CACHE and (
        len(_CACHE) > max_entries
        or sum(item.index.estimated_size_bytes for item in _CACHE.values())
        > max_bytes
    ):
        _CACHE.popitem(last=False)
        _STATS["evictions"] += 1
    return key in _CACHE


def get_or_build_bm25s_index(
    *,
    cache_key: str | None,
    document_ids: Iterable[str],
    tokenized_documents_factory: Callable[[], list[list[str]]],
) -> tuple[BM25SIndex, bool]:
    """Return an index and whether it came from the bounded in-memory cache."""

    cache_enabled = bool(appConfig.get("bm25s_cache_enabled", True)) and bool(
        cache_key
    )
    if not cache_enabled:
        with _LOCK:
            _STATS["misses"] += 1
        index = build_bm25s_index(tokenized_documents_factory())
        with _LOCK:
            _STATS["builds"] += 1
        return index, False

    assert cache_key is not None
    now = time.monotonic()
    with _LOCK:
        _remove_expired_locked(now, _cache_limits()[2])
        entry = _CACHE.get(cache_key)
        if entry is not None:
            entry.last_accessed_at = now
            _CACHE.move_to_end(cache_key)
            _STATS["hits"] += 1
            return entry.index, True
        _STATS["misses"] += 1
        build_lock = _BUILD_LOCKS.setdefault(cache_key, threading.Lock())

    with build_lock:
        try:
            with _LOCK:
                entry = _CACHE.get(cache_key)
                if entry is not None:
                    entry.last_accessed_at = time.monotonic()
                    _CACHE.move_to_end(cache_key)
                    _STATS["hits"] += 1
                    return entry.index, True
            index = build_bm25s_index(tokenized_documents_factory())
            created_at = time.monotonic()
            entry = _CacheEntry(
                index=index,
                document_ids=frozenset(
                    str(value).strip() for value in document_ids if str(value).strip()
                ),
                created_at=created_at,
                last_accessed_at=created_at,
            )
            with _LOCK:
                _STATS["builds"] += 1
                _insert_locked(cache_key, entry)
            return index, False
        finally:
            with _LOCK:
                if _BUILD_LOCKS.get(cache_key) is build_lock:
                    _BUILD_LOCKS.pop(cache_key, None)


def invalidate_bm25s_indexes(document_ids: Iterable[str] | None = None) -> int:
    """Invalidate all indexes, or only entries touching specified documents."""

    targets = (
        None
        if document_ids is None
        else {
            str(value).strip() for value in document_ids if str(value).strip()
        }
    )
    with _LOCK:
        keys = [
            key
            for key, entry in _CACHE.items()
            if targets is None or bool(entry.document_ids & targets)
        ]
        for key in keys:
            _CACHE.pop(key, None)
        if keys:
            _STATS["invalidations"] += len(keys)
        return len(keys)


def bm25s_cache_info() -> dict[str, int | float]:
    """Return operational cache metrics without exposing corpus data."""

    with _LOCK:
        return {
            **_STATS,
            "entries": len(_CACHE),
            "estimated_mb": round(
                sum(entry.index.estimated_size_bytes for entry in _CACHE.values())
                / (1024 * 1024),
                3,
            ),
        }


def reset_bm25s_cache_for_tests() -> None:
    """Clear process state; intended for deterministic test isolation."""

    with _LOCK:
        _CACHE.clear()
        _BUILD_LOCKS.clear()
        for key in _STATS:
            _STATS[key] = 0
