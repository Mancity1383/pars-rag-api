"""Embedded and vector figure extraction for PDF pages."""

import base64
import hashlib
import io
from collections import Counter
from typing import Any

from unstructured.documents.elements import (
    ElementMetadata,
)
from unstructured.documents.elements import (
    Image as UnstructuredImage,
)

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.ocr_quality import is_usable_visual_ocr_text
from src.rag.ingestion.pdf_page_analysis import (
    _page_margin_ratios,
    _text_quality_score,
)
from src.rag.ingestion.pdf_quality import evaluate_text_quality, page_has_vector_figure
from src.rag.ingestion.pdf_rendering import _safe_render_matrix
from src.rag.ingestion.pdf_text_quality import CRITICAL_NATIVE_TEXT_REASONS
from src.utils.document_heuristics import is_figure_caption
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)

__all__ = [
    "_extract_images",
    "_repeated_image_xrefs",
    "_render_deepdoc_figures",
    "_render_figure",
]


def _repeated_image_xrefs(document: Any, minimum_pages: int = 3) -> set[int]:
    """Return image XRefs reused as document furniture on several pages.

    Repeated logos, backgrounds and translucent watermarks must not become RAG
    image chunks.  Count an XRef at most once per page so a tiled asset cannot
    inflate the document-frequency signal.
    """

    counts: Counter[int] = Counter()
    for page in document:
        try:
            counts.update({int(image[0]) for image in page.get_images(full=True)})
        except Exception:  # noqa: BLE001 - malformed image dictionaries are isolated
            continue
    threshold = max(3, int(minimum_pages))
    return {xref for xref, page_count in counts.items() if page_count >= threshold}


def _usable_native_visual_text(text: str, *, page_native_degraded: bool) -> str:
    """Reject visual labels sourced from a known-broken PDF text layer."""
    normalized = normalize_persian_text(text or "")
    if not normalized or page_native_degraded:
        return ""
    quality = evaluate_text_quality(normalized)
    if CRITICAL_NATIVE_TEXT_REASONS & set(quality.get("reasons", [])):
        return ""
    return normalized if quality["score"] >= 0.55 else ""


def _extract_images(
    document: Any,
    page: Any,
    seen_digests: set[str],
    max_images: int | None = None,
    max_bytes: int | None = None,
    ignored_xrefs: set[int] | None = None,
    ignore_full_page_images: bool = False,
) -> list[UnstructuredImage]:
    """Extract embedded images from page with content hash deduplication and bounding box coordinates."""
    elements = []
    seen_xrefs: set[int] = set()
    ignored_xrefs = ignored_xrefs or set()

    max_images = max_images or appConfig.get("pdf_max_images_per_page", 12)
    max_bytes = max_bytes or appConfig.get("pdf_max_image_bytes", 5_000_000)
    for image_info in page.get_images(full=True)[:max_images]:
        try:
            xref = image_info[0]
            if xref in seen_xrefs or xref in ignored_xrefs:
                continue
            seen_xrefs.add(xref)

            image_rects = page.get_image_rects(xref)
            page_area = max(1.0, float(page.rect.width * page.rect.height))
            largest_coverage = max(
                (float(rect.width * rect.height) / page_area for rect in image_rects),
                default=0.0,
            )
            if ignore_full_page_images and largest_coverage >= 0.82:
                continue

            image = document.extract_image(xref)
            image_bytes = image.get("image", b"")
            width = int(image.get("width", 0) or 0)
            height = int(image.get("height", 0) or 0)

            if (
                not image_bytes
                or len(image_bytes) < 150
                or len(image_bytes) > max_bytes
                or (width > 0 and width < 15)
                or (height > 0 and height < 15)
            ):
                continue

            digest = hashlib.sha256(image_bytes).hexdigest()
            if digest in seen_digests:
                continue
            seen_digests.add(digest)

            ext = image.get("ext", "png").lower()
            if ext in {"jpx", "jp2"}:
                ext = "jpeg"
            mime_type = f"image/{ext}"

            bbox_tuple = tuple(image_rects[0]) if image_rects else None

            metadata = ElementMetadata(
                page_number=page.number + 1,
                image_base64=base64.b64encode(image_bytes).decode("ascii"),
                image_mime_type=mime_type,
            )
            if bbox_tuple:
                metadata.bbox = bbox_tuple

            elements.append(
                UnstructuredImage(
                    text=f"Embedded image on page {page.number + 1}",
                    metadata=metadata,
                )
            )
        except Exception as exc:
            logger.warning(
                "adaptive_pdf_image_extraction_failed",
                page_number=page.number + 1,
                error=str(exc),
            )
    return elements


def _render_figure(
    page: Any,
    native_text: str,
    languages: list[str],
    *,
    caption_ocr,
    page_native_degraded: bool = False,
) -> list[UnstructuredImage]:
    """Preserve vector diagrams as raster previews."""
    # Kept in the compatibility signature used by pdf_partitioning integrations.
    del native_text
    import fitz
    from PIL import Image

    try:
        drawings = page.get_drawings()
        caption_bbox = None
        caption_text = ""
        for block in page.get_text("blocks", sort=True):
            block_text = normalize_persian_text(block[4] or "")
            if (
                len(block_text) <= 250
                and len(block_text.splitlines()) <= 3
                and is_figure_caption(block_text)
            ):
                caption_bbox = fitz.Rect(block[:4])
                caption_text = block_text
                break

        if not page_has_vector_figure(
            page,
            drawings=drawings,
            has_caption=caption_bbox is not None,
        ):
            return []

        top_margin_ratio, bottom_margin_ratio = _page_margin_ratios()
        content_top = page.rect.y0 + page.rect.height * top_margin_ratio
        drawing_bottom = (
            caption_bbox.y0
            if caption_bbox is not None
            else page.rect.y1 - page.rect.height * bottom_margin_ratio
        )
        candidate_rects = []
        page_area = max(1.0, page.rect.width * page.rect.height)
        for drawing in drawings:
            rect = fitz.Rect(drawing["rect"])
            area_ratio = max(0.0, rect.width * rect.height) / page_area
            if (
                rect.y1 > content_top
                and rect.y0 < drawing_bottom
                and rect.width >= 4
                and rect.height >= 4
                and area_ratio <= 0.95
            ):
                candidate_rects.append(rect)
        if not candidate_rects:
            return []

        figure_rect = fitz.Rect(candidate_rects[0])
        for rect in candidate_rects[1:]:
            figure_rect |= rect

        drawing_rect = fitz.Rect(figure_rect)
        for block in page.get_text("blocks", sort=True):
            block_rect = fitz.Rect(block[:4])
            block_text = normalize_persian_text(block[4] or "")
            vertically_related = (
                block_rect.y1 >= drawing_rect.y0 - 5
                and block_rect.y0 <= drawing_rect.y1 + 15
            )
            horizontal_overlap = max(
                0.0,
                min(block_rect.x1, drawing_rect.x1)
                - max(block_rect.x0, drawing_rect.x0),
            )
            horizontal_overlap_ratio = horizontal_overlap / max(
                1.0,
                min(block_rect.width, drawing_rect.width),
            )
            horizontally_related = horizontal_overlap_ratio >= 0.25
            if (
                block_text
                and len(block_text) <= 300
                and vertically_related
                and horizontally_related
            ):
                figure_rect |= block_rect
        if caption_bbox is not None:
            figure_rect |= caption_bbox

        figure_rect = fitz.Rect(
            max(page.rect.x0, figure_rect.x0 - 10),
            max(content_top, figure_rect.y0 - 10),
            min(page.rect.x1, figure_rect.x1 + 10),
            min(
                page.rect.y1 - page.rect.height * bottom_margin_ratio,
                figure_rect.y1 + 10,
            ),
        )
        if figure_rect.width < 100 or figure_rect.height < 100:
            return []

        pixmap = page.get_pixmap(
            matrix=_safe_render_matrix(page, appConfig["figure_ocr_dpi"]),
            alpha=False,
            clip=figure_rect,
        )
        image = Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=84, optimize=True)
        image_bytes = output.getvalue()

        visual_text = caption_ocr(image, languages, page.number + 1)
        if not is_usable_visual_ocr_text(
            visual_text,
            min_confidence=appConfig["figure_ocr_min_confidence"],
        ):
            visual_text = ""
        clean_caption = _usable_native_visual_text(
            caption_text,
            page_native_degraded=page_native_degraded,
        )
        label_parts = [part for part in (clean_caption, visual_text[:2500]) if part]
        label = "\n".join(label_parts) or f"Vector diagram on page {page.number + 1}"
        metadata = ElementMetadata(
            page_number=page.number + 1,
            image_base64=base64.b64encode(image_bytes).decode("ascii"),
            image_mime_type="image/jpeg",
        )
        metadata.bbox = tuple(figure_rect)
        return [UnstructuredImage(text=label, metadata=metadata)]
    except Exception as exc:
        logger.warning(
            "adaptive_pdf_vector_figure_render_failed",
            page_number=page.number + 1,
            error=str(exc),
        )
        return []


def _render_deepdoc_figures(
    page: Any,
    languages: list[str],
    *,
    caption_ocr,
    page_native_degraded: bool = False,
) -> list[UnstructuredImage]:
    """Render coherent figure/equation regions found by optional DeepDoc DLA."""
    from src.rag.ingestion.deepdoc_vision import deepdoc_vision

    if not deepdoc_vision.available("layout"):
        return []

    import fitz
    from PIL import Image

    try:
        preview_matrix = _safe_render_matrix(page, 144)
        preview = page.get_pixmap(matrix=preview_matrix, alpha=False)
        regions = deepdoc_vision.analyze(preview.tobytes("png"), task="layout")
        if not regions:
            return []

        scale_x = page.rect.width / max(1, preview.width)
        scale_y = page.rect.height / max(1, preview.height)
        figure_regions = [
            region for region in regions if region.get("type") in {"figure", "equation"}
        ]
        caption_regions = [
            region for region in regions if region.get("type") == "figure_caption"
        ]
        elements: list[UnstructuredImage] = []

        for region in figure_regions:
            x0, y0, x1, y1 = region["bbox"]
            rect = (
                fitz.Rect(
                    x0 * scale_x,
                    y0 * scale_y,
                    x1 * scale_x,
                    y1 * scale_y,
                )
                & page.rect
            )
            page_area = max(1.0, page.rect.width * page.rect.height)
            area_ratio = rect.get_area() / page_area
            if (
                rect.width < 60
                or rect.height < 40
                or area_ratio < 0.005
                or area_ratio > 0.92
            ):
                continue

            # Include a nearby model-detected caption without swallowing the
            # surrounding paragraph or turning the whole page into an image.
            for caption in caption_regions:
                cx0, cy0, cx1, cy1 = caption["bbox"]
                caption_rect = (
                    fitz.Rect(
                        cx0 * scale_x,
                        cy0 * scale_y,
                        cx1 * scale_x,
                        cy1 * scale_y,
                    )
                    & page.rect
                )
                horizontal_overlap = max(
                    0.0,
                    min(rect.x1, caption_rect.x1) - max(rect.x0, caption_rect.x0),
                )
                min_width = max(1.0, min(rect.width, caption_rect.width))
                vertical_gap = max(
                    0.0,
                    caption_rect.y0 - rect.y1,
                    rect.y0 - caption_rect.y1,
                )
                if (
                    horizontal_overlap / min_width >= 0.35
                    and vertical_gap <= page.rect.height * 0.035
                ):
                    rect |= caption_rect

            rect = fitz.Rect(
                max(page.rect.x0, rect.x0 - 5),
                max(page.rect.y0, rect.y0 - 5),
                min(page.rect.x1, rect.x1 + 5),
                min(page.rect.y1, rect.y1 + 5),
            )
            pixmap = page.get_pixmap(
                matrix=_safe_render_matrix(page, 180),
                clip=rect,
                alpha=False,
            )
            image_bytes = pixmap.tobytes("jpeg", jpg_quality=88)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            native_region_text = normalize_persian_text(
                page.get_text("text", clip=rect) or ""
            )
            # Large code/listing regions can look like diagrams to a generic
            # layout model. Preserve them as searchable text, not screenshots.
            if area_ratio >= 0.45 and len(native_region_text) >= 1200:
                logger.info(
                    "deepdoc_vision_dense_text_region_rejected",
                    page_number=page.number + 1,
                    area_ratio=round(area_ratio, 3),
                    text_characters=len(native_region_text),
                )
                continue
            native_region_text = _usable_native_visual_text(
                native_region_text,
                page_native_degraded=page_native_degraded,
            )
            visual_text = ""
            if not native_region_text:
                candidate = caption_ocr(
                    image,
                    languages,
                    page.number + 1,
                )
                if _text_quality_score(candidate) >= 0.58 and is_usable_visual_ocr_text(
                    candidate,
                    min_confidence=appConfig["figure_ocr_min_confidence"],
                ):
                    visual_text = candidate

            label = (
                native_region_text[:2500]
                or visual_text[:2500]
                or f"Document figure on page {page.number + 1}"
            )
            metadata = ElementMetadata(
                page_number=page.number + 1,
                image_base64=base64.b64encode(image_bytes).decode("ascii"),
                image_mime_type="image/jpeg",
            )
            metadata.bbox = tuple(rect)
            elements.append(UnstructuredImage(text=label, metadata=metadata))
        return elements
    except Exception as exc:
        logger.warning(
            "deepdoc_vision_page_failed_using_existing_image_extractors",
            page_number=page.number + 1,
            error=str(exc),
            exc_info=True,
        )
        return []
