"""Database-independent vector and lexical ranking for retrieved chunk rows."""

from __future__ import annotations

import json
import math
from array import array
from typing import Any, Iterable

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.retrieval.bm25 import BM25Okapi, tokenize_for_bm25
from src.rag.retrieval.bm25s_backend import (
    candidate_index_fingerprint,
    get_or_build_bm25s_index,
)
from src.rag.retrieval.metadata import json_mapping
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)


def _numeric_vector(value: Any) -> list[float] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return None
    if isinstance(value, array):
        value = list(value)
    elif hasattr(value, "tolist"):
        value = value.tolist()
    elif hasattr(value, "to_list"):
        value = value.to_list()
    elif isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list) or not value:
        return None
    try:
        vector = [float(item) for item in value]
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(item) for item in vector):
        return None
    return vector


def cosine_similarity(left: Any, right: Any) -> float:
    """Return safe cosine similarity for JSON, Oracle and Python vectors."""

    left_vector = _numeric_vector(left)
    right_vector = _numeric_vector(right)
    if not left_vector or not right_vector or len(left_vector) != len(right_vector):
        return 0.0
    dot = sum(a * b for a, b in zip(left_vector, right_vector, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left_vector))
    right_norm = math.sqrt(sum(value * value for value in right_vector))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    similarity = dot / (left_norm * right_norm)
    return max(-1.0, min(1.0, similarity))


def _is_searchable_chunk(chunk: dict[str, Any]) -> bool:
    if chunk.get("is_enabled") is False or chunk.get("is_enabled") == 0:
        return False
    original = json_mapping(chunk.get("original_content"))
    if original.get("is_parent_chunk"):
        return False
    enrichment = json_mapping(original.get("retrieval_enrichment"))
    if enrichment.get("should_index") is False:
        return False
    return bool(str(chunk.get("content") or "").strip())


def _list_values(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def lexical_search_text(chunk: dict[str, Any]) -> str:
    """Build BM25 text from canonical content and grounded persisted metadata."""

    original = json_mapping(chunk.get("original_content"))
    enrichment = json_mapping(original.get("retrieval_enrichment"))
    facts = enrichment.get("key_facts") or []
    fact_text = [
        str(fact.get("fact"))
        for fact in facts
        if isinstance(fact, dict) and fact.get("fact")
    ]
    values: Iterable[Any] = (
        chunk.get("section_path"),
        original.get("section_title"),
        chunk.get("content"),
        enrichment.get("contextual_prefix"),
        enrichment.get("summary"),
        enrichment.get("visible_text"),
        *_list_values(enrichment.get("captions")),
        *fact_text,
        *_list_values(enrichment.get("hypothetical_questions")),
        *_list_values(enrichment.get("entities")),
        *_list_values(enrichment.get("literal_search_terms")),
        *_list_values(chunk.get("generated_questions")),
        *_list_values(chunk.get("generated_keywords")),
        *_list_values(chunk.get("toc_path")),
    )
    unique_parts: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = normalize_persian_text(str(value or "")).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            unique_parts.append(text)
    return "\n".join(unique_parts)


def materialized_lexical_search_text(chunk: dict[str, Any]) -> str:
    """Build Oracle Text content containing both raw and BM25-canonical forms."""

    lexical_text = lexical_search_text(chunk)
    canonical_tokens = tokenize_for_bm25(lexical_text)
    canonical_text = " ".join(canonical_tokens)
    if not canonical_text or canonical_text.casefold() == lexical_text.casefold():
        return lexical_text
    return f"{lexical_text}\n{canonical_text}"


def rank_vector_chunks(
    chunks: Iterable[dict[str, Any]],
    query_embedding: Any,
    *,
    limit: int = 20,
    threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """Rank active chunk rows locally while preserving exact cosine scores."""

    query_vector = _numeric_vector(query_embedding)
    safe_limit = max(0, min(200, int(limit)))
    if not query_vector or safe_limit == 0:
        return []
    safe_threshold = max(-1.0, min(1.0, float(threshold)))

    valid_candidates: list[tuple[int, dict[str, Any], list[float]]] = []
    for source_rank, source_chunk in enumerate(chunks):
        if not _is_searchable_chunk(source_chunk):
            continue
        embedding = _numeric_vector(source_chunk.get("embedding"))
        if not embedding or len(embedding) != len(query_vector):
            continue
        valid_candidates.append((source_rank, source_chunk, embedding))

    ranked: list[tuple[float, int, dict[str, Any]]] = []
    try:
        import numpy as np

        query_array = np.asarray(query_vector, dtype=np.float32)
        query_norm = float(np.linalg.norm(query_array))
        if not math.isfinite(query_norm) or query_norm <= 0.0:
            return []
        # Batching avoids a second full-corpus matrix allocation for large
        # projects while keeping cosine computation in optimized native code.
        for start in range(0, len(valid_candidates), 1024):
            batch = valid_candidates[start : start + 1024]
            matrix = np.asarray([item[2] for item in batch], dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1)
            scores = np.divide(
                matrix @ query_array,
                norms * query_norm,
                out=np.zeros(len(batch), dtype=np.float32),
                where=norms > 0.0,
            )
            for score, (source_rank, source_chunk, _) in zip(
                scores.tolist(), batch, strict=True
            ):
                similarity = max(-1.0, min(1.0, float(score)))
                if not math.isfinite(similarity) or similarity < safe_threshold:
                    continue
                chunk = dict(source_chunk)
                chunk.pop("embedding", None)
                chunk["similarity"] = similarity
                chunk["_vector_score"] = similarity
                ranked.append((similarity, source_rank, chunk))
    except (ImportError, MemoryError, ValueError, TypeError):
        ranked.clear()
        for source_rank, source_chunk, embedding in valid_candidates:
            similarity = cosine_similarity(query_vector, embedding)
            if similarity < safe_threshold:
                continue
            chunk = dict(source_chunk)
            chunk.pop("embedding", None)
            chunk["similarity"] = similarity
            chunk["_vector_score"] = similarity
            ranked.append((similarity, source_rank, chunk))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _, _, chunk in ranked[:safe_limit]]


def rank_keyword_chunks(
    chunks: Iterable[dict[str, Any]],
    query_text: str,
    *,
    limit: int = 20,
    cache_namespace: str | None = None,
) -> list[dict[str, Any]]:
    """Rank chunks with canonical tokens and cached bm25s when configured."""

    safe_limit = max(0, min(200, int(limit)))
    normalized_query = normalize_persian_text(query_text or "").strip()
    if not normalized_query or safe_limit == 0:
        return []

    candidates = [dict(chunk) for chunk in chunks if _is_searchable_chunk(chunk)]
    if not candidates:
        return []

    engine = str(appConfig.get("keyword_scoring_engine", "bm25s")).lower()
    if engine == "bm25s":
        try:
            query_tokens = tokenize_for_bm25(normalized_query)
            if not query_tokens:
                return []

            def tokenized_documents() -> list[list[str]]:
                return [
                    tokenize_for_bm25(lexical_search_text(chunk))
                    for chunk in candidates
                ]

            cache_key = (
                candidate_index_fingerprint(candidates, namespace=cache_namespace)
                if cache_namespace
                else None
            )
            index, cache_hit = get_or_build_bm25s_index(
                cache_key=cache_key,
                document_ids=(chunk.get("document_id") for chunk in candidates),
                tokenized_documents_factory=tokenized_documents,
            )
            results: list[dict[str, Any]] = []
            for row_index, score in index.rank(query_tokens, limit=safe_limit):
                if not math.isfinite(score) or score <= 0.0:
                    continue
                chunk = candidates[row_index]
                chunk.pop("embedding", None)
                chunk["_bm25_score"] = float(score)
                chunk["_keyword_engine"] = (
                    "bm25s_cached"
                    if cache_hit
                    else "bm25s_built"
                    if cache_namespace
                    else "bm25s_transient"
                )
                results.append(chunk)
            return results
        except Exception as exc:
            if not appConfig.get("bm25s_fallback_enabled", True):
                raise
            logger.warning(
                "bm25s_scoring_fallback",
                error_type=type(exc).__name__,
                error=str(exc),
                candidate_count=len(candidates),
            )

    documents = [lexical_search_text(chunk) for chunk in candidates]
    index = BM25Okapi(documents)
    results: list[dict[str, Any]] = []
    for row_index, score in index.rank(normalized_query, limit=safe_limit):
        if not math.isfinite(score) or score <= 0.0:
            continue
        chunk = candidates[row_index]
        chunk.pop("embedding", None)
        chunk["_bm25_score"] = float(score)
        chunk["_keyword_engine"] = (
            "python_bm25_fallback" if engine == "bm25s" else "python_bm25"
        )
        results.append(chunk)
    return results
