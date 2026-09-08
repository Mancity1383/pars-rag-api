"""Oracle-native candidate retrieval with application-owned ranking semantics.

Oracle performs bounded vector/text candidate generation. Persian normalization,
BM25, fusion, metadata policy, source priority, and cross-encoder reranking remain in
the retrieval layer.
"""

from __future__ import annotations

import array
import math
import re
from time import perf_counter
from typing import Any, Iterable

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.retrieval.bm25 import tokenize_for_bm25
from src.services.oracle_contracts import DOCUMENT_CHUNKS_VECTOR_INDEX
from src.services.oracle_db import get_connection, sanitize_db_value
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)

_MAX_DOCUMENT_IDS_PER_IN = 900
_MAX_SEARCH_LIMIT = 500
_RESULT_COLUMNS = (
    "dc.id, dc.document_id, dc.content, dc.chunk_index, dc.created_at, "
    "dc.page_number, dc.char_count, dc.type, dc.original_content, "
    "dc.section_id, dc.section_path, dc.parent_chunk_id, dc.generation_id, "
    "dc.is_enabled, dc.revision, dc.edited_at, dc.edited_by, dc.auto_metadata, "
    "dc.generated_questions, dc.generated_keywords, dc.toc_path, dc.toc_depth, "
    "dc.toc_parent_path"
)


def _bounded_limit(value: Any) -> int:
    return max(1, min(_MAX_SEARCH_LIMIT, int(value)))


def _document_filter(
    document_ids: Iterable[str], params: dict[str, Any]
) -> str:
    unique_ids = list(dict.fromkeys(str(value) for value in document_ids if value))
    if not unique_ids:
        return "1 = 0"
    groups: list[str] = []
    for group_start in range(0, len(unique_ids), _MAX_DOCUMENT_IDS_PER_IN):
        placeholders: list[str] = []
        for offset, document_id in enumerate(
            unique_ids[group_start : group_start + _MAX_DOCUMENT_IDS_PER_IN]
        ):
            name = f"document_id_{group_start + offset}"
            params[name] = document_id
            placeholders.append(f":{name}")
        groups.append(f"dc.document_id IN ({', '.join(placeholders)})")
    return "(" + " OR ".join(groups) + ")"


def _rows(cursor) -> list[dict[str, Any]]:
    columns = [description[0].lower() for description in cursor.description]
    return [
        {
            column: sanitize_db_value(value)
            for column, value in zip(columns, row, strict=True)
        }
        for row in cursor.fetchall()
    ]


def _assert_hnsw_ready(cursor) -> None:
    """Fail closed instead of silently running an exact scan in HNSW mode."""

    cursor.execute(
        "SELECT table_name, index_type, index_subtype, status FROM user_indexes "
        "WHERE index_name = :index_name",
        {"index_name": DOCUMENT_CHUNKS_VECTOR_INDEX},
    )
    index = cursor.fetchone()
    valid = bool(
        index
        and str(index[0]).upper() == "DOCUMENT_CHUNKS"
        and str(index[1]).upper() == "VECTOR"
        and str(index[2]).upper() == "INMEMORY_NEIGHBOR_GRAPH_HNSW"
        and str(index[3]).upper() == "VALID"
    )
    if not valid:
        raise RuntimeError(
            "RETRIEVAL_VECTOR_BACKEND=oracle_hnsw requires a valid "
            "IDX_DOC_CHUNKS_VEC HNSW index; run the vector schema check/setup first"
        )


def vector_candidates(
    query_embedding: Iterable[float],
    document_ids: Iterable[str],
    *,
    limit: int,
    backend: str = "oracle_exact",
    threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """Return Oracle-ranked vector candidates without application-wide vector loads."""

    vector = array.array("f", (float(value) for value in query_embedding))
    expected_dimension = int(appConfig["embedding_dimension"])
    if len(vector) != expected_dimension:
        raise ValueError(
            f"Query embedding has {len(vector)} dimensions; expected {expected_dimension}"
        )
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("Query embedding contains non-finite values")
    if math.sqrt(sum(float(value) ** 2 for value in vector)) <= 0.0:
        raise ValueError("Query embedding must have a positive norm")
    safe_limit = _bounded_limit(limit)
    safe_threshold = max(-1.0, min(1.0, float(threshold)))
    mode = str(backend or "oracle_exact").strip().lower()
    if mode not in {"oracle_exact", "oracle_hnsw"}:
        raise ValueError(f"Unsupported Oracle vector backend: {backend}")

    params: dict[str, Any] = {
        "query_embedding": vector,
        "maximum_distance": 1.0 - safe_threshold,
    }
    document_predicate = _document_filter(document_ids, params)
    accuracy = max(
        1, min(100, int(appConfig.get("oracle_vector_target_accuracy", 95)))
    )
    row_limit = (
        f"FETCH APPROXIMATE FIRST {safe_limit} ROWS ONLY "
        f"WITH TARGET ACCURACY {accuracy}"
        if mode == "oracle_hnsw"
        else f"FETCH FIRST {safe_limit} ROWS ONLY"
    )
    sql = f"""
        SELECT {_RESULT_COLUMNS},
               1 - VECTOR_DISTANCE(dc.embedding, :query_embedding, COSINE)
                   AS similarity
        FROM document_chunks dc
        JOIN project_documents pd ON pd.id = dc.document_id
        WHERE {document_predicate}
          AND LOWER(NVL(pd.processing_status, 'failed')) = 'completed'
          AND dc.embedding IS NOT NULL
          AND NVL(dc.is_enabled, 1) = 1
          AND (
                dc.generation_id = pd.active_generation_id
                OR (dc.generation_id IS NULL AND pd.active_generation_id IS NULL)
              )
          AND VECTOR_DISTANCE(dc.embedding, :query_embedding, COSINE)
              <= :maximum_distance
        ORDER BY VECTOR_DISTANCE(dc.embedding, :query_embedding, COSINE)
        {row_limit}
    """

    started_at = perf_counter()
    conn = get_connection()
    try:
        cursor = conn.cursor()
        try:
            if mode == "oracle_hnsw":
                _assert_hnsw_ready(cursor)
            cursor.execute(sql, params)
            results = _rows(cursor)
        finally:
            cursor.close()
    finally:
        conn.close()
    for chunk in results:
        score = float(chunk.get("similarity") or 0.0)
        chunk["similarity"] = score
        chunk["_vector_score"] = score
        chunk["_retrieval_backend"] = mode
    logger.info(
        "oracle_vector_candidates_retrieved",
        backend=mode,
        candidate_count=len(results),
        elapsed_ms=round((perf_counter() - started_at) * 1000, 2),
    )
    return results


def _oracle_text_query(query: str) -> str:
    """Build a bounded OR query with Oracle Text reserved characters escaped."""

    canonical_tokens = tokenize_for_bm25(query)
    raw_tokens = re.findall(r"[\w\u0600-\u06ff]+", normalize_persian_text(query))
    tokens = list(dict.fromkeys([*canonical_tokens, *raw_tokens]))[:32]
    escaped: list[str] = []
    for token in tokens:
        value = str(token).strip().replace("{", "").replace("}", "")
        if value:
            escaped.append("{" + value + "}")
    return " OR ".join(escaped)


def text_candidates(
    query: str,
    document_ids: Iterable[str],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    """Return high-recall Oracle Text candidates for application BM25 reranking."""

    oracle_query = _oracle_text_query(query)
    if not oracle_query:
        return []
    safe_limit = _bounded_limit(limit)
    params: dict[str, Any] = {"text_query": oracle_query}
    document_predicate = _document_filter(document_ids, params)
    sql = f"""
        SELECT {_RESULT_COLUMNS}, SCORE(1) AS oracle_text_score
        FROM document_chunks dc
        JOIN project_documents pd ON pd.id = dc.document_id
        WHERE {document_predicate}
          AND LOWER(NVL(pd.processing_status, 'failed')) = 'completed'
          AND dc.lexical_content IS NOT NULL
          AND NVL(dc.is_enabled, 1) = 1
          AND (
                dc.generation_id = pd.active_generation_id
                OR (dc.generation_id IS NULL AND pd.active_generation_id IS NULL)
              )
          AND CONTAINS(dc.lexical_content, :text_query, 1) > 0
        ORDER BY SCORE(1) DESC, dc.id
        FETCH FIRST {safe_limit} ROWS ONLY
    """

    started_at = perf_counter()
    conn = get_connection()
    try:
        cursor = conn.cursor()
        try:
            cursor.execute(sql, params)
            results = _rows(cursor)
        finally:
            cursor.close()
    finally:
        conn.close()
    for chunk in results:
        chunk["_oracle_text_score"] = float(
            chunk.pop("oracle_text_score", 0.0) or 0.0
        )
        chunk["_retrieval_backend"] = "oracle_text_candidates"
    logger.info(
        "oracle_text_candidates_retrieved",
        candidate_count=len(results),
        elapsed_ms=round((perf_counter() - started_at) * 1000, 2),
    )
    return results
