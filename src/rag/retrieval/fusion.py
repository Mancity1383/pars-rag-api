"""Pure ranking-fusion algorithms for retrieval candidates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def rrf_rank_and_fuse(
    search_results_list: Sequence[Sequence[dict[str, Any]]],
    weights: Sequence[float] | None = None,
    k: int = 60,
) -> list[dict[str, Any]]:
    """Fuse ranked paths with weighted Reciprocal Rank Fusion."""
    if not search_results_list or not any(search_results_list):
        return []

    path_count = len(search_results_list)
    resolved_weights = (
        list(weights) if weights is not None else [1.0 / path_count] * path_count
    )
    chunk_scores: dict[str, float] = {}
    all_chunks: dict[str, dict[str, Any]] = {}

    for search_index, results in enumerate(search_results_list):
        weight = (
            resolved_weights[search_index]
            if search_index < len(resolved_weights)
            else 1.0 / path_count
        )
        for rank, chunk in enumerate(results):
            if not isinstance(chunk, dict):
                continue
            chunk_id = chunk.get("id")
            if not chunk_id:
                continue
            chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + (
                weight / (k + rank + 1)
            )
            if chunk_id not in all_chunks:
                all_chunks[chunk_id] = dict(chunk)
                all_chunks[chunk_id]["_fusion_paths"] = []
            merged = all_chunks[chunk_id]
            for score_key in (
                "similarity",
                "_vector_score",
                "_bm25_score",
                "_oracle_text_score",
                "_reranker_score",
            ):
                if chunk.get(score_key) is not None:
                    merged[score_key] = chunk[score_key]
            merged["_fusion_paths"].append(
                {
                    "path_index": search_index,
                    "rank": rank + 1,
                    "weight": weight,
                    "backend": chunk.get("_retrieval_backend"),
                }
            )

    fused = []
    for chunk_id in sorted(chunk_scores, key=chunk_scores.get, reverse=True):
        chunk = dict(all_chunks[chunk_id])
        chunk["_rrf_score"] = chunk_scores[chunk_id]
        chunk["rrf_score"] = chunk_scores[chunk_id]
        fused.append(chunk)
    return fused
