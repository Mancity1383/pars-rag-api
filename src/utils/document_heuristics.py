"""Backward-compatible document heuristic API.

Structural marker detection and visual classification live in focused modules;
this facade keeps existing ingestion imports stable.
"""

from src.utils.document_structure import (
    is_caption_placeholder,
    is_figure_caption,
    is_toc_heading,
    is_toc_marker,
    normalize_marker_text,
)
from src.utils.visual_classifier import (
    VisualDecision,
    VisualType,
    classify_visual_type,
    detect_visual_type,
)

__all__ = [
    "VisualDecision",
    "VisualType",
    "classify_visual_type",
    "detect_visual_type",
    "is_caption_placeholder",
    "is_figure_caption",
    "is_toc_heading",
    "is_toc_marker",
    "normalize_marker_text",
]
