"""Memory-bounded PDF page rasterization."""

from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger

logger = get_logger(__name__)

__all__ = ["_safe_render_matrix"]


def _safe_render_matrix(page: Any, target_dpi: int) -> Any:
    """Cap rasterization memory for unusually large PDF pages."""
    scale = target_dpi / 72.0
    estimated_pixels = page.rect.width * page.rect.height * (scale**2)
    max_pixels = appConfig["pdf_max_render_pixels"]
    if estimated_pixels > max_pixels:
        scale *= (max_pixels / estimated_pixels) ** 0.5
        logger.warning(
            "pdf_render_scale_reduced",
            page_number=page.number + 1,
            requested_dpi=target_dpi,
            effective_dpi=round(scale * 72),
            max_pixels=max_pixels,
        )
    import fitz

    return fitz.Matrix(scale, scale)
