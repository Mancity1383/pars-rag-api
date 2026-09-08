# Compatibility façade: private helper re-exports are intentionally imported
# for existing integrations and tests even when orchestration does not call
# every helper directly.
# ruff: noqa: E402,F401

import hashlib
import statistics
from typing import Any

from unstructured.documents.elements import (
    ElementMetadata,
    NarrativeText,
    Title,
)
from unstructured.documents.elements import (
    Image as UnstructuredImage,
)

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.element_context import normalize_elements_context
from src.rag.ingestion.pdf_figures import (
    _extract_images,
    _repeated_image_xrefs,
)
from src.rag.ingestion.pdf_figures import (
    _render_deepdoc_figures as _render_deepdoc_figures_impl,
)
from src.rag.ingestion.pdf_figures import (
    _render_figure as _render_figure_impl,
)
from src.rag.ingestion.pdf_ocr import (
    _ocr_figure_caption,
    _ocr_page,
    _ocr_text_quality_score,
    _paddle_ocr_page,
    _safe_ocr_page,
    resolve_ocr_languages,
)
from src.rag.ingestion.pdf_page_analysis import (
    _canonical_margin_text,
    _find_repeated_margin_texts,
    _find_toc_pages,
    _is_likely_scanned_page,
    _is_title_block,
    _is_toc_page,
    _looks_like_spatial_toc,
    _native_text_is_degraded,
    _text_quality_score,
)
from src.rag.ingestion.pdf_quality import evaluate_text_quality
from src.rag.ingestion.pdf_tables import (
    _bbox_intersection_ratio,
    _build_logical_cell_grid,
    _easyocr_best_orientation,
    _easyocr_candidate_score,
    _extract_tables,
    _find_repeated_margin_table_signatures,
    _fix_reversed_latin_parens,
    _should_replace_table_cell,
    _table_cell_needs_ocr,
)
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)


def _render_figure(
    page: Any,
    native_text: str,
    languages: list[str],
    *,
    page_native_degraded: bool = False,
) -> list[UnstructuredImage]:
    return _render_figure_impl(
        page,
        native_text,
        languages,
        caption_ocr=_ocr_figure_caption,
        page_native_degraded=page_native_degraded,
    )


def _render_deepdoc_figures(
    page: Any,
    languages: list[str],
    *,
    page_native_degraded: bool = False,
) -> list[UnstructuredImage]:
    return _render_deepdoc_figures_impl(
        page,
        languages,
        caption_ocr=_ocr_figure_caption,
        page_native_degraded=page_native_degraded,
    )


__all__ = [
    "_bbox_intersection_ratio",
    "_build_logical_cell_grid",
    "_deduplicate_page_images",
    "_easyocr_best_orientation",
    "_easyocr_candidate_score",
    "_extract_images",
    "_extract_native_blocks",
    "_extract_tables",
    "_find_repeated_margin_table_signatures",
    "_find_repeated_margin_texts",
    "_find_toc_pages",
    "_fix_reversed_latin_parens",
    "_is_likely_scanned_page",
    "_is_title_block",
    "_is_toc_page",
    "_join_spans_with_geometry",
    "_looks_like_spatial_toc",
    "_merge_page_elements_ordered",
    "_native_text_is_degraded",
    "_ocr_page",
    "_ocr_text_quality_score",
    "_paddle_ocr_page",
    "_render_deepdoc_figures",
    "_render_figure",
    "_safe_ocr_page",
    "_should_replace_table_cell",
    "_table_cell_needs_ocr",
    "partition_pdf_adaptive",
    "resolve_ocr_languages",
]


def _extract_native_blocks(
    page: Any, table_bboxes: list[tuple], repeated_margin_texts: set[str] | None = None
) -> list:
    page_dict = page.get_text("dict", sort=True)
    page_width = float(page.rect.width)
    text_blocks = [
        block for block in page_dict.get("blocks", []) if block.get("type") == 0
    ]
    font_sizes = [
        span.get("size", 0)
        for block in text_blocks
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span.get("text", "").strip()
    ]
    median_font_size = statistics.median(font_sizes) if font_sizes else 11.0

    elements = []
    for block in text_blocks:
        bbox = tuple(block.get("bbox", (0, 0, 0, 0)))
        if any(
            _bbox_intersection_ratio(bbox, table_bbox) >= 0.45
            for table_bbox in table_bboxes
        ):
            continue

        spans = [
            span
            for line in block.get("lines", [])
            for span in line.get("spans", [])
            if span.get("text", "").strip()
        ]
        text = normalize_persian_text(
            "\n".join(
                _join_spans_with_geometry(line.get("spans", []))
                for line in block.get("lines", [])
            )
        )
        if not text:
            continue
        if (
            repeated_margin_texts
            and _canonical_margin_text(text) in repeated_margin_texts
        ):
            continue

        is_title = _is_title_block(text, spans, median_font_size, page_width)
        metadata = ElementMetadata(page_number=page.number + 1)
        metadata.bbox = bbox
        element_type = Title if is_title else NarrativeText
        elements.append(element_type(text=text, metadata=metadata))
    return elements


def _join_spans_with_geometry(spans: list[dict]) -> str:
    """Recover missing word spaces from span geometry for LTR and RTL text."""
    useful = [span for span in spans if span.get("text")]
    if not useful:
        return ""
    result = str(useful[0].get("text", ""))
    previous = useful[0]
    for current in useful[1:]:
        current_text = str(current.get("text", ""))
        previous_bbox = previous.get("bbox") or (0, 0, 0, 0)
        current_bbox = current.get("bbox") or (0, 0, 0, 0)
        previous_text = str(previous.get("text", ""))
        widths = []
        for span, text in ((previous, previous_text), (current, current_text)):
            bbox = span.get("bbox") or (0, 0, 0, 0)
            if text.strip():
                widths.append(abs(float(bbox[2]) - float(bbox[0])) / len(text))
        mean_width = sum(widths) / len(widths) if widths else 0.0
        if float(current_bbox[0]) >= float(previous_bbox[2]):
            gap = float(current_bbox[0]) - float(previous_bbox[2])
        elif float(current_bbox[2]) <= float(previous_bbox[0]):
            gap = float(previous_bbox[0]) - float(current_bbox[2])
        else:
            gap = 0.0
        needs_space = (
            mean_width > 0
            and gap > mean_width * 0.25
            and result
            and not result[-1].isspace()
            and current_text
            and not current_text[0].isspace()
            and result[-1].isalnum()
            and current_text[0].isalnum()
        )
        if needs_space:
            result += " "
        result += current_text
        previous = current
    return result


def _deduplicate_page_images(
    preferred: list[UnstructuredImage],
    fallbacks: list[UnstructuredImage],
) -> list[UnstructuredImage]:
    """Prefer coherent DLA crops over embedded fragments and duplicate renders."""
    selected: list[UnstructuredImage] = []
    digests: set[str] = set()
    for element in preferred + fallbacks:
        encoded = getattr(element.metadata, "image_base64", None) or ""
        digest = hashlib.sha256(encoded.encode("ascii")).hexdigest() if encoded else ""
        if digest and digest in digests:
            continue
        bbox = getattr(element.metadata, "bbox", None)
        duplicate = False
        if bbox:
            for existing in selected:
                existing_bbox = getattr(existing.metadata, "bbox", None)
                if (
                    existing_bbox
                    and _bbox_intersection_ratio(
                        tuple(bbox),
                        tuple(existing_bbox),
                    )
                    >= 0.72
                ):
                    duplicate = True
                    break
        if duplicate:
            continue
        selected.append(element)
        if digest:
            digests.add(digest)
    return selected


def _merge_page_elements_ordered(
    text_elements: list,
    table_elements: list,
    image_elements: list,
    *,
    page_width: float | None = None,
    right_to_left: bool = False,
) -> list:
    """Merge elements in full-width bands and column-aware reading order."""

    def _get_bbox(element: Any) -> tuple[float, float, float, float] | None:
        bbox = getattr(element.metadata, "bbox", None)
        if bbox and len(bbox) >= 4:
            return tuple(float(value) for value in bbox[:4])
        coordinates = getattr(element.metadata, "coordinates", None)
        if coordinates and hasattr(coordinates, "points") and coordinates.points:
            points = coordinates.points
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            return min(xs), min(ys), max(xs), max(ys)
        return None

    def _top_left_key(element: Any) -> tuple[float, float]:
        bbox = _get_bbox(element)
        if bbox is None:
            return float("inf"), float("inf")
        return bbox[1], bbox[0]

    def _order_column_segment(segment: list) -> list:
        if len(segment) < 3 or not page_width:
            return sorted(segment, key=_top_left_key)

        positioned = [item for item in segment if _get_bbox(item) is not None]
        missing = [item for item in segment if _get_bbox(item) is None]
        centers = sorted(
            (
                ((_get_bbox(item)[0] + _get_bbox(item)[2]) / 2, item)
                for item in positioned
            ),
            key=lambda pair: pair[0],
        )
        clusters: list[list] = []
        cluster_centers: list[float] = []
        tolerance = max(24.0, float(page_width) * 0.20)
        for center, item in centers:
            if not clusters or abs(center - cluster_centers[-1]) > tolerance:
                clusters.append([item])
                cluster_centers.append(center)
            else:
                clusters[-1].append(item)
                cluster_centers[-1] = sum(
                    (_get_bbox(member)[0] + _get_bbox(member)[2]) / 2
                    for member in clusters[-1]
                ) / len(clusters[-1])

        meaningful = [cluster for cluster in clusters if len(cluster) >= 2]
        if len(meaningful) < 2:
            return sorted(segment, key=_top_left_key)

        ordered_clusters = list(reversed(clusters)) if right_to_left else clusters
        ordered = []
        for cluster in ordered_clusters:
            ordered.extend(sorted(cluster, key=_top_left_key))
        return ordered + missing

    all_elements = text_elements + table_elements + image_elements
    if not page_width:
        return sorted(all_elements, key=_top_left_key)

    positioned = [item for item in all_elements if _get_bbox(item) is not None]
    missing = [item for item in all_elements if _get_bbox(item) is None]
    spanning = sorted(
        [
            item
            for item in positioned
            if (_get_bbox(item)[2] - _get_bbox(item)[0]) / page_width >= 0.68
        ],
        key=_top_left_key,
    )
    spanning_ids = {id(item) for item in spanning}
    narrow = [item for item in positioned if id(item) not in spanning_ids]
    if not spanning:
        return _order_column_segment(narrow) + missing

    # Full-width headings, tables, or figures split the page into independent
    # column regions. This avoids reading an entire lower column before a
    # full-width element that visually interrupts it.
    segments: list[list] = [[] for _ in range(len(spanning) + 1)]
    anchor_centers = [
        (_get_bbox(item)[1] + _get_bbox(item)[3]) / 2 for item in spanning
    ]
    for item in narrow:
        center_y = (_get_bbox(item)[1] + _get_bbox(item)[3]) / 2
        segment_index = sum(center_y > anchor for anchor in anchor_centers)
        segments[segment_index].append(item)

    ordered = []
    for index, anchor in enumerate(spanning):
        ordered.extend(_order_column_segment(segments[index]))
        ordered.append(anchor)
    ordered.extend(_order_column_segment(segments[-1]))
    return ordered + missing


def partition_pdf_adaptive(
    filename: str,
    languages: list[str],
    page_numbers: list[int] | set[int] | None = None,
) -> list:
    """Partition a PDF page-by-page preserving natural reading order and table/image structure."""
    import fitz

    languages = resolve_ocr_languages(languages)
    requested_pages = (
        {int(page_number) for page_number in page_numbers}
        if page_numbers is not None
        else None
    )
    elements = []
    seen_digests: set[str] = set()

    metrics = {
        "native_pages": 0,
        "scanned_pages": 0,
        "ocr_repaired_pages": 0,
        "toc_pages_skipped": 0,
        "tables": 0,
        "images": 0,
    }

    with fitz.open(filename) as document:
        repeated_margin_texts = _find_repeated_margin_texts(document)
        repeated_margin_tables = _find_repeated_margin_table_signatures(document)
        repeated_image_xrefs = _repeated_image_xrefs(document)
        toc_pages = _find_toc_pages(document)

        for page in document:
            if requested_pages is not None and page.number + 1 not in requested_pages:
                continue

            raw_native_text = page.get_text("text")
            native_text = normalize_persian_text(raw_native_text)
            native_text_degraded = _native_text_is_degraded(native_text)
            is_navigation_page = page.number + 1 in toc_pages or _is_toc_page(
                native_text
            )
            if appConfig.get("pdf_skip_navigation_pages", True) and is_navigation_page:
                metrics["toc_pages_skipped"] += 1
                logger.info(
                    "adaptive_pdf_toc_page_skipped",
                    page_number=page.number + 1,
                )
                continue

            is_scanned = _is_likely_scanned_page(page, native_text)

            if is_scanned:
                page_elements = _safe_ocr_page(
                    page,
                    languages,
                    crop_margins=bool(repeated_margin_texts),
                )
                metrics["scanned_pages"] += 1
                table_elements = []
            else:
                table_elements, table_bboxes = _extract_tables(
                    page,
                    languages,
                    repeated_margin_tables,
                )
                page_elements = _extract_native_blocks(
                    page,
                    table_bboxes,
                    repeated_margin_texts,
                )
                metrics["native_pages"] += 1

                if native_text_degraded:
                    # Tables produced from the same broken PDF text map can
                    # look structurally valid while containing garbage. Do not
                    # trust their cells merely because they contain printable
                    # Unicode: OCR the full page instead. The ensemble can
                    # still obtain independently reconstructed table structure
                    # from its structural fallback.
                    retained_tables = []
                    retained_table_bboxes = []
                    ocr_elements = _safe_ocr_page(
                        page,
                        languages,
                        crop_margins=bool(repeated_margin_texts),
                        exclude_bboxes=retained_table_bboxes,
                    )
                    ocr_text = "\n".join(element.text for element in ocr_elements)
                    native_quality = evaluate_text_quality(native_text)
                    spacing_failures = {
                        "suspicious_joined_words",
                        "artificial_character_spacing",
                        "spaced_latin_words",
                        "too_few_word_boundaries",
                        "fragmented_rtl_words",
                    } & set(native_quality.get("reasons", []))
                    minimum_gain = (
                        0.03
                        if (
                            native_quality.get("invalid_ratio", 0) > 0
                            or spacing_failures
                        )
                        else 0.12
                    )
                    if (
                        len(ocr_text) >= len(native_text) * 0.45
                        and _text_quality_score(ocr_text)
                        > _text_quality_score(native_text) + minimum_gain
                    ):
                        page_elements = ocr_elements
                        table_elements = retained_tables
                        table_bboxes = retained_table_bboxes
                        metrics["ocr_repaired_pages"] += 1
                        logger.info(
                            "adaptive_pdf_native_text_replaced_by_ocr",
                            page_number=page.number + 1,
                            native_quality=round(_text_quality_score(native_text), 3),
                            ocr_quality=round(_text_quality_score(ocr_text), 3),
                        )

                metrics["tables"] += len(table_elements)

            deepdoc_images = _render_deepdoc_figures(
                page,
                languages,
                page_native_degraded=native_text_degraded,
            )
            fallback_images = _render_figure(
                page,
                native_text,
                languages,
                page_native_degraded=native_text_degraded,
            )
            fallback_images.extend(
                _extract_images(
                    document,
                    page,
                    seen_digests=seen_digests,
                    ignored_xrefs=repeated_image_xrefs,
                    ignore_full_page_images=is_scanned or native_text_degraded,
                )
            )
            image_elements = _deduplicate_page_images(
                deepdoc_images,
                fallback_images,
            )
            metrics["images"] += len(image_elements)

            ordered_page_elements = _merge_page_elements_ordered(
                page_elements,
                table_elements,
                image_elements,
                page_width=float(page.rect.width),
                right_to_left=any(
                    language.lower() in {"fas", "per", "fa", "ara", "ar", "urd", "ur"}
                    for language in languages
                ),
            )
            elements.extend(ordered_page_elements)

    return normalize_elements_context(elements, filename)
