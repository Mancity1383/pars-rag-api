from functools import wraps
from time import perf_counter

from fastapi import HTTPException

from src.config.index import appConfig
from src.config.logging import get_logger, set_project_id
from src.rag.ingestion.spreadsheet_relational import (
    retrieve_spreadsheet_relational_chunks,
)
from src.rag.retrieval import expansion as _expansion
from src.rag.retrieval.context_budget import (
    apply_context_token_budget as _apply_context_token_budget,
)
from src.rag.retrieval.context_budget import default_context_token_count
from src.rag.retrieval.context_builder import (
    build_context_from_retrieved_chunks,
)
from src.rag.retrieval.context_policy import fusion_weights as _fusion_weights
from src.rag.retrieval.context_policy import (
    similarity_threshold as _similarity_threshold,
)
from src.rag.retrieval.fusion import rrf_rank_and_fuse
from src.rag.retrieval.local_search import (
    rank_keyword_chunks as rank_keyword_chunks,
)
from src.rag.retrieval.local_search import rank_vector_chunks as rank_vector_chunks
from src.rag.retrieval.metadata import (
    apply_source_priority,
    filter_chunks,
    filter_documents,
    json_list,
    json_mapping,
)
from src.rag.retrieval.oracle_search import (
    text_candidates as oracle_text_candidates,
)
from src.rag.retrieval.oracle_search import (
    vector_candidates as oracle_vector_candidates,
)
from src.rag.retrieval.project_data import (
    get_project_document_ids,
    get_project_documents,
    get_project_settings,
)
from src.rag.retrieval.quality import (
    apply_quality_penalty,
    deduplicate_chunks,
    limit_chunks_per_source,
    rank_chunks_by_quality,
)
from src.rag.retrieval.query_expansion import (
    generate_cross_language_queries,
)
from src.rag.retrieval.query_expansion import (
    generate_query_variations as generate_query_variations,
)
from src.rag.retrieval.reranker import rerank_chunks
from src.rag.retrieval.text_to_sql import retrieve_text_to_sql_chunks
from src.services.llm import openAI
from src.services.oracle_db import oracle
from src.utils.persian_normalizer import (
    normalize_persian_text as normalize_persian_text,
)

logger = get_logger(__name__)

# Backward-compatible aliases retained for existing callers and diagnostics.
_default_context_token_count = default_context_token_count
_LOCAL_SEARCH_UNSET = _expansion._LOCAL_SEARCH_UNSET


def _validate_embedding_index_compatibility(documents: list[dict]) -> None:
    """Fail closed before comparing query vectors with incompatible indexes.

    Legacy documents did not persist an embedding signature. They are only
    compatible with the historical ``plain`` profile. Any asymmetric profile
    change requires every active document to be re-indexed.
    """

    expected = str(appConfig.get("embedding_index_signature") or "").strip()
    profile = str(appConfig.get("embedding_profile") or "plain").strip().lower()
    if not expected:
        raise HTTPException(
            status_code=500,
            detail="The embedding index signature is not configured.",
        )
    mismatches: list[dict[str, str]] = []
    for document in documents:
        # Queued documents without an active generation have no searchable
        # vectors and therefore do not participate in compatibility checks.
        if not document.get("active_generation_id") and str(
            document.get("processing_status") or ""
        ).casefold() not in {"completed", "vectorization", "summarising"}:
            continue
        details = json_mapping(document.get("processing_details"))
        embedding_details = json_mapping(details.get("embedding_index"))
        actual = str(embedding_details.get("signature") or "").strip()
        if not actual and profile == "plain":
            # Backward-compatible interpretation for indexes created before
            # signatures were recorded. Non-plain profiles never get this pass.
            actual = expected
        if actual != expected:
            mismatches.append(
                {
                    "document_id": str(document.get("id") or "unknown"),
                    "actual": actual or "legacy/unknown",
                }
            )
    if mismatches:
        logger.error(
            "embedding_index_signature_mismatch",
            expected=expected,
            profile=profile,
            mismatches=mismatches[:20],
            mismatch_count=len(mismatches),
        )
        raise HTTPException(
            status_code=409,
            detail=(
                "Embedding profile/model changed after indexing. Re-index every "
                f"active project document with signature '{expected}' before retrieval."
            ),
        )


from src.rag.retrieval.diagnostics import (
    _PLAYGROUND_SETTING_KEYS as _PLAYGROUND_SETTING_KEYS,
)
from src.rag.retrieval.diagnostics import (
    STAGE_DIAGNOSTICS as STAGE_DIAGNOSTICS,
)


def _debug_chunks(chunks: list[dict], limit: int = 50) -> list[dict]:
    fields = (
        "id",
        "document_id",
        "chunk_index",
        "page_number",
        "section_path",
        "content",
        "similarity",
        "_vector_score",
        "_bm25_score",
        "_rrf_score",
        "_reranker_score",
        "_quality_score",
        "_source_priority",
        "_source_priority_multiplier",
        "_priority_adjusted_score",
        "_oracle_text_score",
        "_retrieval_backend",
        "_fusion_paths",
        "_parent_hit_count",
        "_parent_child_count",
        "_parent_match_ratio",
        "_context_token_count",
    )
    return [
        {key: chunk.get(key) for key in fields if chunk.get(key) is not None}
        for chunk in chunks[:limit]
    ]


def retrieve_context(
    project_id,
    user_query,
    stage_callback=None,
    *,
    settings_override: dict | None = None,
    include_debug: bool = False,
    skip_relational: bool = False,
):
    set_project_id(project_id)
    started_at = perf_counter()
    debug: dict = {"stages": [], "snapshots": {}}
    active_debug_stage: dict[str, int | float | None] = {
        "index": None,
        "started_at": started_at,
    }

    def finalize_debug_stage(now: float | None = None) -> None:
        if not include_debug or active_debug_stage["index"] is None:
            return
        finished_at = now if now is not None else perf_counter()
        stage_index = int(active_debug_stage["index"])
        stage_started_at = float(active_debug_stage["started_at"] or started_at)
        debug["stages"][stage_index]["duration_ms"] = round(
            (finished_at - stage_started_at) * 1000,
            2,
        )
        debug["stages"][stage_index]["finished_at_ms"] = round(
            (finished_at - started_at) * 1000,
            2,
        )

    def notify_stage(stage_id: str, label: str, details: dict = None):
        stage_started_at = perf_counter()
        finalize_debug_stage(stage_started_at)
        stage_details = {
            **STAGE_DIAGNOSTICS.get(stage_id, {}),
            **(details or {}),
            "elapsed_ms": round((stage_started_at - started_at) * 1000, 2),
        }
        if include_debug:
            debug["stages"].append(
                {
                    "stage_id": stage_id,
                    "label": label,
                    "started_at_ms": stage_details["elapsed_ms"],
                    "duration_ms": None,
                    **stage_details,
                }
            )
            active_debug_stage["index"] = len(debug["stages"]) - 1
            active_debug_stage["started_at"] = stage_started_at
        if stage_callback:
            try:
                stage_callback(stage_id, label, stage_details)
            except Exception as e:
                logger.warning("stage_callback_failed", stage_id=stage_id, error=str(e))

    try:
        """
        RAG Retrieval Pipeline Steps:
        * Step 1: Query normalization
        * Step 2: Text-to-SQL & relational routing
        * Step 3: Vector / Hybrid / Multi-query search
        * Step 4: RRF Rank Fusion
        * Step 5: BGE Cross-Encoder Reranking
        * Step 6: Noise dedup & quality filtering
        * Step 7: Neighbor Expansion
        * Step 8: Context building & citation extraction
        """
        notify_stage("normalization", "Normalizing query text", {"query": user_query})

        # Step 1: Get user's project settings from the database.
        project_settings = get_project_settings(project_id, database=oracle)
        if settings_override:
            project_settings.update(
                {
                    key: value
                    for key, value in settings_override.items()
                    if key in _PLAYGROUND_SETTING_KEYS and value is not None
                }
            )
        project_settings.setdefault(
            "vector_backend",
            appConfig.get("retrieval_vector_backend", "local"),
        )
        project_settings.setdefault(
            "keyword_backend",
            appConfig.get("retrieval_keyword_backend", "local_bm25"),
        )
        strategy = project_settings["rag_strategy"]
        search_settings = dict(project_settings)
        search_settings["chunks_per_search"] = max(
            int(project_settings.get("chunks_per_search") or 20),
            appConfig["reranker_candidate_count"],
        )
        logger.info(
            "project_settings_retrieved",
            strategy=strategy,
            final_context_size=project_settings["final_context_size"],
        )

        # Step 2: Filter document metadata before loading any embeddings.
        metadata_filters = json_mapping(project_settings.get("metadata_filters"))
        document_metadata_loaded = False
        all_project_documents: list[dict] = []
        try:
            all_project_documents = get_project_documents(project_id, database=oracle)
            project_documents = filter_documents(
                all_project_documents, metadata_filters
            )
            document_metadata_loaded = True
            document_ids = [str(document["id"]) for document in project_documents]
        except Exception as exc:
            logger.warning("project_document_metadata_unavailable", error=str(exc))
            if metadata_filters:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Document metadata is unavailable, so the configured "
                        "retrieval filters cannot be applied safely."
                    ),
                ) from exc
            project_documents = []
            document_ids = get_project_document_ids(project_id, database=oracle)
        if (
            not document_metadata_loaded
            and appConfig.get("embedding_profile") != "plain"
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Cannot verify embedding index compatibility for an asymmetric "
                    "profile. Restore project document metadata and re-index first."
                ),
            )
        _validate_embedding_index_compatibility(all_project_documents)
        source_priorities = {
            str(document["id"]): float(document.get("source_priority") or 0.0)
            for document in project_documents
        }
        candidate_chunks = _LOCAL_SEARCH_UNSET
        chunk_level_prefilter = _has_chunk_level_metadata_filters(metadata_filters)
        if chunk_level_prefilter:
            loaded_candidates = _load_local_search_candidates(document_ids)
            if loaded_candidates is not None:
                candidate_chunks = filter_chunks(
                    loaded_candidates,
                    metadata_filters,
                )
                debug["prefiltered_candidate_count"] = len(candidate_chunks)
        debug["settings"] = {
            key: project_settings.get(key) for key in sorted(_PLAYGROUND_SETTING_KEYS)
        }
        debug["document_count"] = len(document_ids)
        logger.info("documents_found", document_count=len(document_ids))

        notify_stage(
            "text_to_sql",
            "Checking Text-to-SQL & relational tables",
            {"document_count": len(document_ids)},
        )
        relational_chunks = (
            []
            if skip_relational
            else retrieve_text_to_sql_chunks(
                project_id,
                user_query,
                allowed_document_ids=document_ids,
            )
        )
        if (
            not skip_relational
            and not relational_chunks
            and appConfig.get("text_to_sql_deterministic_enabled", False)
        ):
            relational_chunks = retrieve_spreadsheet_relational_chunks(
                project_id,
                user_query,
                document_ids,
            )
        has_calculated_result = any(
            chunk.get("_relational_priority", 0) >= 100 for chunk in relational_chunks
        )
        logger.info(
            "relational_routing_completed",
            relational_chunks=len(relational_chunks),
            calculated=has_calculated_result,
        )

        chunks = []
        if has_calculated_result:
            notify_stage(
                "relational_executed",
                "Text-to-SQL query executed successfully",
                {"relational_count": len(relational_chunks)},
            )
            chunks = []
        else:
            retrieval_queries = [user_query]
            if project_settings.get("cross_language_enabled", False):
                notify_stage(
                    "cross_language_expansion",
                    "Expanding query across configured languages",
                    {
                        "target_languages": json_list(
                            project_settings.get("cross_language_targets")
                        )
                    },
                )
                retrieval_queries = generate_cross_language_queries(
                    user_query,
                    [
                        str(value)
                        for value in json_list(
                            project_settings.get("cross_language_targets")
                        )
                    ],
                    llm_registry=openAI,
                )
            debug["queries"] = retrieval_queries
            if "multi-query" in strategy:
                notify_stage(
                    "query_expansion",
                    "Generating query variations with LLM",
                    {"strategy": strategy},
                )

            notify_stage(
                "retrieval",
                f"Executing {strategy.replace('-', ' ').title()} Search",
                {
                    "strategy": strategy,
                    "document_count": len(document_ids),
                    "search_execution": (
                        "local_metadata_prefilter"
                        if chunk_level_prefilter
                        else "hybrid_oracle_application"
                    ),
                    "vector_backend": _vector_backend(search_settings),
                    "keyword_backend": _keyword_backend(search_settings),
                },
            )

            if strategy == "vector":
                result_sets = [
                    _search_with_optional_candidates(
                        vector_search,
                        query,
                        document_ids,
                        search_settings,
                        candidate_chunks,
                    )
                    for query in retrieval_queries
                ]
                chunks = (
                    rrf_rank_and_fuse(
                        result_sets, [3.0] + [1.0] * (len(result_sets) - 1)
                    )
                    if len(result_sets) > 1
                    else result_sets[0]
                )
                logger.info("vector_search_completed", chunks_found=len(chunks))
            elif strategy in {"basic", "hybrid"}:
                result_sets = [
                    _search_with_optional_candidates(
                        hybrid_search,
                        query,
                        document_ids,
                        search_settings,
                        candidate_chunks,
                    )
                    for query in retrieval_queries
                ]
                chunks = (
                    rrf_rank_and_fuse(
                        result_sets, [3.0] + [1.0] * (len(result_sets) - 1)
                    )
                    if len(result_sets) > 1
                    else result_sets[0]
                )
                logger.info("hybrid_search_completed", chunks_found=len(chunks))
            elif strategy == "multi-query-vector":
                chunks = multi_query_vector_search(
                    user_query,
                    document_ids,
                    search_settings,
                    retrieval_queries,
                    candidate_chunks,
                )
                logger.info(
                    "multi_query_vector_search_completed", chunks_found=len(chunks)
                )
            elif strategy == "multi-query-hybrid":
                chunks = multi_query_hybrid_search(
                    user_query,
                    document_ids,
                    search_settings,
                    retrieval_queries,
                    candidate_chunks,
                )
                logger.info(
                    "multi_query_hybrid_search_completed", chunks_found=len(chunks)
                )
            else:
                logger.warning(
                    "unknown_rag_strategy_falling_back_to_hybrid",
                    strategy=strategy,
                )
                chunks = hybrid_search(user_query, document_ids, search_settings)

            notify_stage(
                "retrieval_completed",
                f"Retrieved {len(chunks)} candidate chunks",
                {"candidate_count": len(chunks)},
            )
            debug["snapshots"]["retrieved"] = _debug_chunks(chunks)

        if metadata_filters and chunks:
            notify_stage(
                "metadata_filter",
                "Applying typed metadata filters",
                {"input_candidate_count": len(chunks), "filters": metadata_filters},
            )
            chunks = filter_chunks(chunks, metadata_filters)
            debug["snapshots"]["metadata_filtered"] = _debug_chunks(chunks)

        candidate_count = appConfig["reranker_candidate_count"]
        chunks = chunks[:candidate_count]
        retrieved_candidate_count = len(chunks)
        final_context_size = max(
            1, int(project_settings.get("final_context_size") or 8)
        )
        # Reranking is a mandatory pipeline stage.  A model/runtime failure is
        # handled inside rerank_chunks by preserving the retrieval order; it is
        # never intentionally skipped by project or playground settings.
        reranking_enabled = True
        if chunks:
            notify_stage(
                "reranking",
                "Re-scoring chunks with BGE-Reranker-v2-m3",
                {"candidate_count": len(chunks)},
            )
            chunks = rerank_chunks(user_query, chunks, candidate_count)
        debug["snapshots"]["reranked"] = _debug_chunks(chunks)

        if project_settings.get("source_priority_enabled", True) and chunks:
            notify_stage(
                "source_priority",
                "Applying bounded source-priority scores",
                {"candidate_count": len(chunks), "maximum_effect": 0.15},
            )
        chunks = apply_source_priority(
            chunks,
            source_priorities,
            enabled=bool(project_settings.get("source_priority_enabled", True)),
        )
        if project_settings.get("source_priority_enabled", True) and chunks:
            debug["snapshots"]["prioritized"] = _debug_chunks(chunks)
        # ── Noise robustness: quality scoring, dedup, source limiting ──
        # These stages intentionally operate on the complete reranker candidate
        # pool.  Truncating first prevents lower-ranked unique chunks from
        # backfilling duplicate/noisy slots and silently reduces recall.
        pre_dedup_count = len(chunks)
        if appConfig.get("retrieval_dedup_enabled", True) and chunks:
            notify_stage(
                "quality_filter",
                "Deduplicating & scoring chunk quality",
                {"pre_dedup_count": pre_dedup_count},
            )
            apply_quality_penalty(chunks)
            chunks = rank_chunks_by_quality(chunks)
            chunks, removed = deduplicate_chunks(chunks)
            noisy_count = sum(1 for c in chunks if c.get("_is_noisy"))
            chunks = limit_chunks_per_source(chunks, query=user_query)
            logger.info(
                "retrieval_dedup_completed",
                initial_count=pre_dedup_count,
                after_dedup=len(chunks),
                removed_count=len(removed),
                noisy_count=noisy_count,
                removal_reasons=[r.get("_dedup_reason") for r in removed],
                quality_scores=[c.get("_quality_score") for c in chunks],
            )

        # Select the final semantic parents only after quality, deduplication,
        # and source diversity have had the full candidate pool available for
        # backfill.  Keep relevance order; source/page grouping is presentation
        # logic and must not change prompt attention priority.
        chunks = chunks[:final_context_size]

        if relational_chunks:
            relational_keys = {
                (chunk.get("document_id"), chunk.get("content"))
                for chunk in relational_chunks
            }
            chunks = relational_chunks + [
                chunk
                for chunk in chunks
                if (chunk.get("document_id"), chunk.get("content"))
                not in relational_keys
            ]

        # Expansion helpers protect lower numeric ranks, so assign ranks after
        # relational evidence has been placed at the front of the final pool.
        for retrieval_rank, chunk in enumerate(chunks):
            chunk["_retrieval_rank"] = retrieval_rank

        # ── Neighbor Expansion (Phase 3) ──
        if (
            appConfig.get("neighbor_expansion_enabled", False)
            and appConfig.get("neighbor_expansion_radius", 0) > 0
            and chunks
        ):
            notify_stage(
                "neighbor_expansion",
                "Expanding neighbor chunks within section context",
                {
                    "radius": appConfig["neighbor_expansion_radius"],
                    "maximum_expansion_chunks": appConfig.get(
                        "neighbor_expansion_max_chunks", 2
                    ),
                },
            )
            chunks = _expand_with_neighbors(
                chunks,
                radius=appConfig["neighbor_expansion_radius"],
                max_total_chunks=final_context_size,
            )

        # ── Context Group Expansion (Phase 4) ──
        if chunks and appConfig.get("context_group_expansion_enabled", True):
            notify_stage(
                "context_group_expansion",
                "Expanding related multimodal context chunks",
                {
                    "chunk_count": len(chunks),
                    "minimum_link_score": appConfig.get(
                        "context_group_min_link_score", 0.65
                    ),
                    "maximum_expansion_chunks": appConfig.get(
                        "context_group_max_expansion_chunks", 3
                    ),
                },
            )
            chunks = _expand_with_context_groups(
                chunks,
                max_total_chunks=final_context_size,
            )

        # ── Parent Expansion (Phase 5) ──
        # Search and reranking operate on precise child chunks. Only after all
        # evidence links are resolved do we replace bounded top children with
        # their larger, non-searchable parent context.
        if chunks and appConfig.get("parent_chunk_enabled", False):
            notify_stage(
                "parent_expansion",
                "Resolving larger parent context for retrieved child chunks",
                {
                    "maximum_parent_expansions": appConfig.get(
                        "parent_expansion_max_chunks", 4
                    ),
                    "minimum_child_ratio": appConfig.get(
                        "parent_expansion_min_child_ratio", 0.4
                    ),
                },
            )
            chunks = _expand_with_parents(
                chunks,
                max_total_chunks=final_context_size,
                max_parent_expansions=appConfig.get("parent_expansion_max_chunks", 4),
                min_child_ratio=appConfig.get("parent_expansion_min_child_ratio", 0.4),
            )

        # Parent chunks are intentionally larger than searchable children, so a
        # chunk-count limit alone cannot protect the generation context window.
        chunks = _apply_context_token_budget(
            chunks,
            max_total_chunks=final_context_size,
            token_budget=appConfig.get("final_context_token_budget", 8192),
            framing_token_reserve=appConfig.get(
                "final_context_chunk_overhead_tokens", 128
            ),
            image_token_reserve=appConfig.get(
                "final_context_image_overhead_tokens", 1024
            ),
            safety_factor=appConfig.get("context_token_safety_factor", 1.10),
        )

        logger.info(
            "chunks_finalized",
            candidate_count=retrieved_candidate_count,
            final_chunk_count=len(chunks),
            reranking_enabled=reranking_enabled,
        )

        notify_stage(
            "context_building",
            "Formatting grounded context & citations",
            {"chunk_count": len(chunks)},
        )
        texts, images, tables, citations = build_context_from_retrieved_chunks(
            chunks,
            database=oracle,
        )
        logger.info(
            "retrieval_completed",
            texts_count=len(texts),
            images_count=len(images),
            tables_count=len(tables),
            citations_count=len(citations),
        )

        if include_debug:
            finalize_debug_stage()
            debug["snapshots"]["final"] = _debug_chunks(chunks)
            debug["elapsed_ms"] = round((perf_counter() - started_at) * 1000, 2)
            return texts, images, tables, citations, debug
        return texts, images, tables, citations
    except HTTPException:
        raise
    except Exception as e:
        logger.error("retrieval_failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during retrieval processing.",
        )


def _sync_expansion_runtime() -> None:
    """Propagate facade-level runtime overrides into expansion implementations."""

    _expansion.appConfig = appConfig
    _expansion.logger = logger
    _expansion.oracle = oracle


@wraps(_expansion._expand_with_neighbors)
def _expand_with_neighbors(*args, **kwargs):
    _sync_expansion_runtime()
    return _expansion._expand_with_neighbors(*args, **kwargs)


@wraps(_expansion._expand_with_parents)
def _expand_with_parents(*args, **kwargs):
    _sync_expansion_runtime()
    return _expansion._expand_with_parents(*args, **kwargs)


@wraps(_expansion._expand_with_context_groups)
def _expand_with_context_groups(*args, **kwargs):
    _sync_expansion_runtime()
    return _expansion._expand_with_context_groups(*args, **kwargs)


from src.rag.retrieval import search_backends as _search_backends

_SEARCH_IMPLEMENTATIONS = {
    name: getattr(_search_backends, name)
    for name in (
        "_load_local_search_candidates",
        "vector_search",
        "keyword_search",
        "hybrid_search",
    )
}


def _sync_search_runtime() -> None:
    """Expose facade runtime overrides to the split search implementation."""

    runtime_bindings = {
        "appConfig": appConfig,
        "logger": logger,
        "openAI": openAI,
        "oracle": oracle,
        "oracle_text_candidates": oracle_text_candidates,
        "oracle_vector_candidates": oracle_vector_candidates,
        "rrf_rank_and_fuse": rrf_rank_and_fuse,
        "rank_keyword_chunks": rank_keyword_chunks,
        "rank_vector_chunks": rank_vector_chunks,
        "generate_query_variations": generate_query_variations,
        "normalize_persian_text": normalize_persian_text,
        "json_mapping": json_mapping,
        "_fusion_weights": _fusion_weights,
        "_similarity_threshold": _similarity_threshold,
    }
    for name, value in runtime_bindings.items():
        setattr(_search_backends, name, value)

    for name, implementation in _SEARCH_IMPLEMENTATIONS.items():
        facade_value = globals()[name]
        wrapper = _SEARCH_WRAPPERS[name]
        setattr(
            _search_backends,
            name,
            implementation if facade_value is wrapper else facade_value,
        )


def _search_call(name, *args, **kwargs):
    _sync_search_runtime()
    return _SEARCH_IMPLEMENTATIONS[name](*args, **kwargs)


@wraps(_search_backends._vector_backend)
def _vector_backend(*args, **kwargs):
    _sync_search_runtime()
    return _search_backends._vector_backend(*args, **kwargs)


@wraps(_search_backends._keyword_backend)
def _keyword_backend(*args, **kwargs):
    _sync_search_runtime()
    return _search_backends._keyword_backend(*args, **kwargs)


@wraps(_search_backends._has_chunk_level_metadata_filters)
def _has_chunk_level_metadata_filters(*args, **kwargs):
    _sync_search_runtime()
    return _search_backends._has_chunk_level_metadata_filters(*args, **kwargs)


@wraps(_search_backends._mark_backend)
def _mark_backend(*args, **kwargs):
    _sync_search_runtime()
    return _search_backends._mark_backend(*args, **kwargs)


@wraps(_search_backends._load_local_search_candidates)
def _load_local_search_candidates(*args, **kwargs):
    return _search_call("_load_local_search_candidates", *args, **kwargs)


@wraps(_search_backends._search_with_optional_candidates)
def _search_with_optional_candidates(*args, **kwargs):
    _sync_search_runtime()
    return _search_backends._search_with_optional_candidates(*args, **kwargs)


@wraps(_search_backends.vector_search)
def vector_search(*args, **kwargs):
    return _search_call("vector_search", *args, **kwargs)


@wraps(_search_backends._local_keyword_cache_namespace)
def _local_keyword_cache_namespace(*args, **kwargs):
    _sync_search_runtime()
    return _search_backends._local_keyword_cache_namespace(*args, **kwargs)


@wraps(_search_backends.keyword_search)
def keyword_search(*args, **kwargs):
    return _search_call("keyword_search", *args, **kwargs)


@wraps(_search_backends.hybrid_search)
def hybrid_search(*args, **kwargs):
    return _search_call("hybrid_search", *args, **kwargs)


@wraps(_search_backends.multi_query_vector_search)
def multi_query_vector_search(*args, **kwargs):
    _sync_search_runtime()
    return _search_backends.multi_query_vector_search(*args, **kwargs)


@wraps(_search_backends.multi_query_hybrid_search)
def multi_query_hybrid_search(*args, **kwargs):
    _sync_search_runtime()
    return _search_backends.multi_query_hybrid_search(*args, **kwargs)


_SEARCH_WRAPPERS = {
    "_load_local_search_candidates": _load_local_search_candidates,
    "vector_search": vector_search,
    "keyword_search": keyword_search,
    "hybrid_search": hybrid_search,
}
