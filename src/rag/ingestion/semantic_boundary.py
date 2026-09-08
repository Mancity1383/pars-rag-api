"""Semantic boundary detection using embedding cosine similarity.

When structural markers (titles, headers) are absent, this module detects
topic shifts by measuring the cosine similarity between consecutive
paragraph embeddings. A significant drop signals a new semantic section.

This feature is gated behind the SEMANTIC_BOUNDARY_ENABLED flag and only
applies to unstructured narrative text that lacks explicit headings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from src.config.index import appConfig
from src.config.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class SemanticUnit:
    """One embedding-worthy narrative unit in original document order."""

    element_index: int
    text: str
    group_id: int
    page_number: int | None = None
    boundary_eligible: bool = True


@dataclass(slots=True)
class SemanticTransitionPlan:
    """Embedding decisions consumed by the primary chunking pipeline."""

    boundaries: set[int] = field(default_factory=set)
    page_continuations: set[int] = field(default_factory=set)
    similarities: dict[int, float] = field(default_factory=dict)
    embedded_units: int = 0
    calibrated_groups: int = 0
    thresholds_by_group: dict[int, tuple[float, float]] = field(default_factory=dict)
    failure_reason: str | None = None


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_arr = np.array(a, dtype=np.float32)
    b_arr = np.array(b, dtype=np.float32)
    if (
        a_arr.ndim != 1
        or b_arr.ndim != 1
        or a_arr.shape != b_arr.shape
        or a_arr.size == 0
        or not np.all(np.isfinite(a_arr))
        or not np.all(np.isfinite(b_arr))
    ):
        return 0.0
    norm_a = np.linalg.norm(a_arr)
    norm_b = np.linalg.norm(b_arr)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / (norm_a * norm_b))


def _adaptive_group_thresholds(
    similarities: list[float],
    fallback_boundary: float,
    fallback_continuation: float,
) -> tuple[float, float] | None:
    """Calibrate thresholds to one document group without forcing a split."""
    minimum = int(appConfig.get("semantic_boundary_adaptive_min_transitions", 5))
    if len(similarities) < minimum:
        return None
    values = np.sort(np.asarray(similarities, dtype=np.float32))
    if not np.all(np.isfinite(values)):
        return None
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    margin = float(appConfig.get("semantic_boundary_adaptive_margin", 0.08))
    minimum_gap = float(appConfig.get("semantic_boundary_adaptive_min_gap", 0.12))

    gaps = np.diff(values)
    gap_index = int(np.argmax(gaps)) if gaps.size else -1
    largest_gap = float(gaps[gap_index]) if gap_index >= 0 else 0.0
    if largest_gap >= minimum_gap:
        boundary = float((values[gap_index] + values[gap_index + 1]) / 2.0)
    else:
        robust_spread = 1.4826 * mad
        boundary = median - max(margin, 2.5 * robust_spread)

    # Page joining requires stronger evidence than merely avoiding a topic
    # boundary.  Calibrate it from the upper/central similarity mass.
    continuation = max(
        boundary,
        float(np.quantile(values, 0.60)) - (margin / 2.0),
    )
    boundary = max(-1.0, min(1.0, boundary))
    continuation = max(boundary, min(1.0, continuation))

    # Degenerate/noisy calibration falls back to the explicit application SLO.
    if not np.isfinite(boundary) or not np.isfinite(continuation):
        return fallback_boundary, fallback_continuation
    return boundary, continuation


def plan_semantic_transitions(
    units: list[SemanticUnit],
    embed_fn: Callable[[list[str]], list[list[float]]] | None,
    *,
    threshold: float | None = None,
    page_continuity_threshold: float | None = None,
) -> SemanticTransitionPlan:
    """Plan topic boundaries and safe cross-page continuations in one batch.

    ``group_id`` is assigned by structural chunking. Similarity is never used
    across a title, table, image, code block, or explicit section transition.
    Any embedding failure degrades to the existing structural behavior.
    """

    plan = SemanticTransitionPlan()
    if not appConfig.get("semantic_boundary_enabled", False):
        plan.failure_reason = "disabled"
        return plan
    if embed_fn is None:
        plan.failure_reason = "embedding_unavailable"
        return plan
    if len(units) < 2:
        return plan

    boundary_threshold = float(
        appConfig.get("semantic_boundary_threshold", 0.35)
        if threshold is None
        else threshold
    )
    continuation_threshold = float(
        appConfig.get("semantic_page_continuity_threshold", 0.52)
        if page_continuity_threshold is None
        else page_continuity_threshold
    )
    continuation_threshold = max(boundary_threshold, continuation_threshold)

    try:
        embeddings = embed_fn([unit.text for unit in units])
        if len(embeddings) != len(units):
            raise ValueError(
                "semantic embedding count mismatch: "
                f"expected {len(units)}, received {len(embeddings)}"
            )
    except Exception as exc:
        plan.failure_reason = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "semantic_transition_embedding_failed",
            units=len(units),
            error=str(exc),
        )
        return plan

    plan.embedded_units = len(units)
    transitions: list[tuple[int, SemanticUnit, SemanticUnit, float]] = []
    for position in range(1, len(units)):
        previous = units[position - 1]
        current = units[position]
        if previous.group_id != current.group_id:
            continue
        similarity = _cosine_similarity(
            embeddings[position - 1],
            embeddings[position],
        )
        plan.similarities[current.element_index] = similarity
        transitions.append((position, previous, current, similarity))

    group_thresholds: dict[int, tuple[float, float]] = {}
    adaptive_enabled = (
        bool(appConfig.get("semantic_boundary_adaptive_enabled", True))
        and threshold is None
        and page_continuity_threshold is None
    )
    if adaptive_enabled:
        for group_id in {previous.group_id for _, previous, _, _ in transitions}:
            calibrated = _adaptive_group_thresholds(
                [
                    similarity
                    for _, previous, _, similarity in transitions
                    if previous.group_id == group_id
                ],
                boundary_threshold,
                continuation_threshold,
            )
            if calibrated is not None:
                group_thresholds[group_id] = calibrated
    plan.thresholds_by_group = group_thresholds
    plan.calibrated_groups = len(group_thresholds)

    for _position, previous, current, similarity in transitions:
        local_boundary, local_continuation = group_thresholds.get(
            previous.group_id,
            (boundary_threshold, continuation_threshold),
        )
        crosses_page = (
            previous.page_number is not None
            and current.page_number is not None
            and previous.page_number != current.page_number
        )
        if crosses_page:
            if (
                current.page_number == previous.page_number + 1
                and similarity >= local_continuation
            ):
                plan.page_continuations.add(current.element_index)
            elif (
                previous.boundary_eligible
                and current.boundary_eligible
                and similarity < local_boundary
            ):
                # A physical page break must not hide a real topic shift.  The
                # marker is also consumed by parent grouping and retrieval-time
                # neighbour expansion, so later stages cannot reconnect it.
                plan.boundaries.add(current.element_index)
            continue
        if (
            previous.boundary_eligible
            and current.boundary_eligible
            and similarity < local_boundary
        ):
            plan.boundaries.add(current.element_index)

    logger.info(
        "semantic_transition_plan_completed",
        embedded_units=plan.embedded_units,
        boundaries=len(plan.boundaries),
        page_continuations=len(plan.page_continuations),
        calibrated_groups=plan.calibrated_groups,
    )
    return plan


def detect_semantic_boundaries(
    paragraphs: list[str],
    embed_fn,
    *,
    threshold: float = 0.35,
    min_paragraph_length: int = 50,
) -> list[int]:
    """Find paragraph indices where topic shifts occur.

    Parameters
    ----------
    paragraphs : list[str]
        Sequential paragraphs from a document section.
    embed_fn : callable
        A function(list[str]) -> list[list[float]] that returns embeddings.
    threshold : float
        Similarity below this triggers a boundary (default 0.35).
    min_paragraph_length : int
        Skip very short paragraphs for boundary decisions.

    Returns
    -------
    list[int]
        Indices where a new semantic section starts (0 is always implied).
    """
    if not appConfig.get("semantic_boundary_enabled", False):
        return []

    # Filter out too-short paragraphs but keep their indices
    valid_indices = [
        i for i, p in enumerate(paragraphs) if len(p.strip()) >= min_paragraph_length
    ]
    if len(valid_indices) < 2:
        return []

    valid_texts = [paragraphs[i] for i in valid_indices]

    try:
        embeddings = embed_fn(valid_texts)
        if len(embeddings) != len(valid_texts):
            raise ValueError(
                "semantic embedding count mismatch: "
                f"expected {len(valid_texts)}, received {len(embeddings)}"
            )
    except Exception as exc:
        logger.warning(
            "semantic_boundary_embedding_failed",
            error=str(exc),
        )
        return []

    boundaries = []
    for i in range(1, len(embeddings)):
        sim = _cosine_similarity(embeddings[i - 1], embeddings[i])
        if sim < threshold:
            # Map back to original paragraph index
            boundaries.append(valid_indices[i])
            logger.debug(
                "semantic_boundary_detected",
                paragraph_index=valid_indices[i],
                similarity=round(sim, 3),
            )

    logger.info(
        "semantic_boundary_scan_completed",
        total_paragraphs=len(paragraphs),
        boundaries_found=len(boundaries),
    )
    return boundaries
