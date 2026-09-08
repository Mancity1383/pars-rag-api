"""Pure retrieval-context policy helpers for thresholds and fusion weights."""

from __future__ import annotations

from typing import Any

from src.rag.retrieval.quality import adaptive_fusion_weights


def similarity_threshold(settings: dict[str, Any]) -> float:
    """Return the configured cosine floor, clamped to the public UI contract."""
    try:
        return max(0.0, min(1.0, float(settings.get("similarity_threshold", 0.0))))
    except (TypeError, ValueError):
        return 0.0


def fusion_weights(query: str, settings: dict[str, Any]) -> tuple[float, float]:
    """Resolve non-negative normalized weights while preserving explicit zeros."""
    default_vector, default_keyword = adaptive_fusion_weights(query)
    try:
        raw_vector = settings.get("vector_weight")
        vector = default_vector if raw_vector is None else max(0.0, float(raw_vector))
    except (TypeError, ValueError):
        vector = default_vector
    try:
        raw_keyword = settings.get("keyword_weight")
        keyword = (
            default_keyword if raw_keyword is None else max(0.0, float(raw_keyword))
        )
    except (TypeError, ValueError):
        keyword = default_keyword
    total = vector + keyword
    if total <= 0:
        return default_vector, default_keyword
    return vector / total, keyword / total


__all__ = ["fusion_weights", "similarity_threshold"]
