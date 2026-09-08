"""Vector, lexical, hybrid, and multi-query retrieval backends."""

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.parent_child import json_mapping
from src.rag.retrieval.context_policy import fusion_weights as _fusion_weights
from src.rag.retrieval.context_policy import (
    similarity_threshold as _similarity_threshold,
)
from src.rag.retrieval.expansion import _LOCAL_SEARCH_UNSET
from src.rag.retrieval.fusion import rrf_rank_and_fuse
from src.rag.retrieval.local_search import rank_keyword_chunks, rank_vector_chunks
from src.rag.retrieval.oracle_search import text_candidates as oracle_text_candidates
from src.rag.retrieval.oracle_search import (
    vector_candidates as oracle_vector_candidates,
)
from src.rag.retrieval.query_expansion import generate_query_variations
from src.services.llm import openAI
from src.services.oracle_db import oracle
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)


def _vector_backend(settings: dict) -> str:
    value = str(
        settings.get("vector_backend")
        or appConfig.get("retrieval_vector_backend", "local")
    ).lower()
    return value if value in {"local", "oracle_exact", "oracle_hnsw"} else "local"


def _keyword_backend(settings: dict) -> str:
    value = str(
        settings.get("keyword_backend")
        or appConfig.get("retrieval_keyword_backend", "local_bm25")
    ).lower()
    return value if value in {"local_bm25", "oracle_text_hybrid"} else "local_bm25"


def _has_chunk_level_metadata_filters(filters: dict) -> bool:
    """Keep exact pre-ranking semantics for filters not safely pushed into SQL."""

    return any(
        filters.get(key) for key in ("languages", "content_types", "section_prefix")
    )


def _mark_backend(chunks: list[dict], backend: str) -> list[dict]:
    for chunk in chunks:
        chunk["_retrieval_backend"] = backend
    return chunks


def _load_local_search_candidates(document_ids: List[str]) -> list[dict] | None:
    """Return active Oracle rows, or None when the backend owns its own RPC search."""

    loader = getattr(oracle, "fetch_active_document_chunks", None)
    if not callable(loader):
        return None
    rows = loader(document_ids)
    logger.debug(
        "local_search_candidates_loaded",
        document_count=len(document_ids),
        chunk_count=len(rows),
    )
    return list(rows)


def _search_with_optional_candidates(
    search_function,
    query,
    document_ids,
    settings,
    candidate_chunks,
):
    if candidate_chunks is None or candidate_chunks is _LOCAL_SEARCH_UNSET:
        return search_function(query, document_ids, settings)
    return search_function(query, document_ids, settings, candidate_chunks)


def vector_search(
    user_query,
    document_ids,
    project_settings,
    candidate_chunks=_LOCAL_SEARCH_UNSET,
):
    normalized_query = normalize_persian_text(user_query)
    user_query_embedding = openAI["embeddings"].embed_query(normalized_query)
    backend = _vector_backend(project_settings)
    similarity_threshold = _similarity_threshold(project_settings)
    supplied_candidates = candidate_chunks is not _LOCAL_SEARCH_UNSET
    if candidate_chunks is _LOCAL_SEARCH_UNSET and backend != "local":
        try:
            return oracle_vector_candidates(
                user_query_embedding,
                document_ids,
                limit=project_settings.get("chunks_per_search", 20),
                backend=backend,
                threshold=similarity_threshold,
            )
        except Exception as exc:
            if not appConfig.get("oracle_search_fallback_enabled", True):
                raise
            logger.warning(
                "oracle_vector_search_fallback",
                backend=backend,
                error=str(exc),
            )
            candidate_chunks = _load_local_search_candidates(document_ids)
            backend = "local_fallback"
    elif candidate_chunks is _LOCAL_SEARCH_UNSET:
        candidate_chunks = _load_local_search_candidates(document_ids)
    elif supplied_candidates:
        backend = "local_metadata_prefilter"
    if candidate_chunks is not None:
        return _mark_backend(
            rank_vector_chunks(
                candidate_chunks,
                user_query_embedding,
                limit=project_settings.get("chunks_per_search", 20),
                threshold=similarity_threshold,
            ),
            backend if backend != "local" else "local_vector",
        )

    # Non-Oracle backends may provide their own server-side RPC implementation.
    metadata_filters = json_mapping(project_settings.get("metadata_filters"))
    rpc_name = (
        "vector_search_document_chunks_filtered"
        if metadata_filters
        else "vector_search_document_chunks"
    )
    rpc_params = {
        "query_embedding": user_query_embedding,
        "filter_document_ids": document_ids,
        "match_threshold": similarity_threshold,
        "chunks_per_search": project_settings.get("chunks_per_search", 20),
    }
    if metadata_filters:
        rpc_params["metadata_filters"] = metadata_filters
    vector_search_result_chunks = oracle.rpc(rpc_name, rpc_params).execute()
    return vector_search_result_chunks.data if vector_search_result_chunks.data else []


def _local_keyword_cache_namespace(document_ids) -> str:
    """Return a stable, non-query namespace for one local candidate corpus."""

    normalized_ids = sorted(
        {
            str(document_id).strip()
            for document_id in (document_ids or [])
            if document_id
        }
    )
    return "local-document-corpus:" + "|".join(normalized_ids)


def keyword_search(
    query,
    document_ids,
    settings,
    candidate_chunks=_LOCAL_SEARCH_UNSET,
):
    normalized_query = normalize_persian_text(query)
    backend = _keyword_backend(settings)
    supplied_candidates = candidate_chunks is not _LOCAL_SEARCH_UNSET
    cache_namespace: str | None = None
    if candidate_chunks is _LOCAL_SEARCH_UNSET and backend == "oracle_text_hybrid":
        final_limit = max(1, int(settings.get("chunks_per_search") or 20))
        candidate_limit = min(
            int(appConfig.get("oracle_text_max_candidates", 300)),
            final_limit * int(appConfig.get("oracle_text_candidate_multiplier", 5)),
        )
        try:
            oracle_candidates = oracle_text_candidates(
                normalized_query,
                document_ids,
                limit=candidate_limit,
            )
            if not oracle_candidates and appConfig.get(
                "oracle_search_fallback_enabled", True
            ):
                candidate_chunks = _load_local_search_candidates(document_ids)
                backend = "local_zero_candidate_fallback"
                cache_namespace = _local_keyword_cache_namespace(document_ids)
            else:
                return _mark_backend(
                    rank_keyword_chunks(
                        oracle_candidates,
                        normalized_query,
                        limit=final_limit,
                    ),
                    "oracle_text_plus_persian_bm25",
                )
        except Exception as exc:
            if not appConfig.get("oracle_search_fallback_enabled", True):
                raise
            logger.warning("oracle_text_search_fallback", error=str(exc))
            candidate_chunks = _load_local_search_candidates(document_ids)
            backend = "local_fallback"
            cache_namespace = _local_keyword_cache_namespace(document_ids)
    elif candidate_chunks is _LOCAL_SEARCH_UNSET:
        candidate_chunks = _load_local_search_candidates(document_ids)
        cache_namespace = _local_keyword_cache_namespace(document_ids)
    elif supplied_candidates:
        backend = "local_metadata_prefilter"
        cache_namespace = _local_keyword_cache_namespace(document_ids)
    if candidate_chunks is not None:
        return _mark_backend(
            rank_keyword_chunks(
                candidate_chunks,
                normalized_query,
                limit=settings.get("chunks_per_search", 20),
                cache_namespace=cache_namespace,
            ),
            backend if backend != "local_bm25" else "local_bm25",
        )

    metadata_filters = json_mapping(settings.get("metadata_filters"))
    rpc_name = (
        "keyword_search_document_chunks_filtered"
        if metadata_filters
        else "keyword_search_document_chunks"
    )
    rpc_params = {
        "query_text": normalized_query,
        "filter_document_ids": document_ids,
        "chunks_per_search": settings.get("chunks_per_search", 20),
    }
    if metadata_filters:
        rpc_params["metadata_filters"] = metadata_filters
    keyword_search_result_chunks = oracle.rpc(rpc_name, rpc_params).execute()

    return (
        keyword_search_result_chunks.data if keyword_search_result_chunks.data else []
    )


def hybrid_search(
    query: str,
    document_ids: List[str],
    settings: dict,
    candidate_chunks=_LOCAL_SEARCH_UNSET,
) -> List[Dict]:
    """Execute hybrid search by combining vector and keyword results"""
    if (
        candidate_chunks is _LOCAL_SEARCH_UNSET
        and _vector_backend(settings) == "local"
        and _keyword_backend(settings) == "local_bm25"
    ):
        candidate_chunks = _load_local_search_candidates(document_ids)
    vector_results = _search_with_optional_candidates(
        vector_search,
        query,
        document_ids,
        settings,
        candidate_chunks,
    )
    keyword_results = _search_with_optional_candidates(
        keyword_search,
        query,
        document_ids,
        settings,
        candidate_chunks,
    )
    # Adaptive weights: identifier queries (codes/serials) favor BM25, conceptual
    # queries favor embeddings. Project settings take precedence if set.
    v_weight, k_weight = _fusion_weights(query, settings)
    logger.info(
        "hybrid_search_results",
        vector_count=len(vector_results),
        keyword_count=len(keyword_results),
        vector_weight=v_weight,
        keyword_weight=k_weight,
    )
    return rrf_rank_and_fuse([vector_results, keyword_results], [v_weight, k_weight])


def multi_query_vector_search(
    user_query,
    document_ids,
    project_settings,
    seed_queries=None,
    candidate_chunks=_LOCAL_SEARCH_UNSET,
):
    """Execute multi-query vector search using concurrent query variations."""
    num_q = max(1, min(10, int(project_settings.get("number_of_queries") or 3)))
    queries = list(seed_queries or [])
    for query in generate_query_variations(
        user_query,
        num_q,
        llm_registry=openAI,
    ):
        if query not in queries:
            queries.append(query)
    queries = queries[:10]
    logger.info("query_variations_generated", query_count=len(queries))
    if (
        candidate_chunks is _LOCAL_SEARCH_UNSET
        and _vector_backend(project_settings) == "local"
    ):
        candidate_chunks = _load_local_search_candidates(document_ids)

    all_chunks = [[] for _ in queries]
    with ThreadPoolExecutor(max_workers=min(4, len(queries))) as executor:
        future_map = {
            executor.submit(
                _search_with_optional_candidates,
                vector_search,
                query,
                document_ids,
                project_settings,
                candidate_chunks,
            ): i
            for i, query in enumerate(queries)
        }
        for future in future_map:
            i = future_map[future]
            try:
                all_chunks[i] = future.result() or []
            except Exception as exc:
                logger.warning(
                    "multi_query_vector_search_failed", query_index=i, error=str(exc)
                )
                all_chunks[i] = []

    weights = [3.0] + [1.0] * (len(queries) - 1)
    final_chunks = rrf_rank_and_fuse(all_chunks, weights=weights[: len(all_chunks)])
    logger.info("rrf_fusion_completed", final_chunks_count=len(final_chunks))
    return final_chunks


def multi_query_hybrid_search(
    user_query,
    document_ids,
    project_settings,
    seed_queries=None,
    candidate_chunks=_LOCAL_SEARCH_UNSET,
):
    """Execute multi-query hybrid search using concurrent query variations."""
    num_q = max(1, min(10, int(project_settings.get("number_of_queries") or 3)))
    queries = list(seed_queries or [])
    for query in generate_query_variations(
        user_query,
        num_q,
        llm_registry=openAI,
    ):
        if query not in queries:
            queries.append(query)
    queries = queries[:10]
    logger.info("query_variations_generated_hybrid", query_count=len(queries))
    if (
        candidate_chunks is _LOCAL_SEARCH_UNSET
        and _vector_backend(project_settings) == "local"
        and _keyword_backend(project_settings) == "local_bm25"
    ):
        candidate_chunks = _load_local_search_candidates(document_ids)

    all_chunks = [[] for _ in queries]
    with ThreadPoolExecutor(max_workers=min(4, len(queries))) as executor:
        future_map = {
            executor.submit(
                _search_with_optional_candidates,
                hybrid_search,
                query,
                document_ids,
                project_settings,
                candidate_chunks,
            ): i
            for i, query in enumerate(queries)
        }
        for future in future_map:
            i = future_map[future]
            try:
                all_chunks[i] = future.result() or []
            except Exception as exc:
                logger.warning(
                    "multi_query_hybrid_search_failed", query_index=i, error=str(exc)
                )
                all_chunks[i] = []

    weights = [3.0] + [1.0] * (len(queries) - 1)
    final_chunks = rrf_rank_and_fuse(all_chunks, weights=weights[: len(all_chunks)])
    logger.info("rrf_fusion_completed_hybrid", final_chunks_count=len(final_chunks))
    return final_chunks
