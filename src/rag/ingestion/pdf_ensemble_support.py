"""Page-level merge, quality, and routing helpers for PDF ensemble ingestion."""

from __future__ import annotations

import unicodedata
from hashlib import sha1
from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.pdf_quality import (
    elements_by_page,
    evaluate_page_elements,
    evaluate_structure_coverage,
)
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)

# ── Types ──────────────────────────────────────────────────────────────────
ElementList = list[Any]
PageMap = dict[int, ElementList]
StructureMap = dict[int, dict[str, Any]]

# ── Constants ──────────────────────────────────────────────────────────────
_QUALITY_MARGIN = 0.03
_RTL_QUALITY_BONUS = 0.05
_FRAGMENTATION_MIN = 3
_FRAGMENTATION_RATIO = 2.5
_MIN_PAGE_QUALITY = 0.3
_STRUCTURAL_TYPES = {"Image", "Table"}


# ── Private Helpers ────────────────────────────────────────────────────────


def _page_text(elements: ElementList) -> str:
    """Extract joined non-image text from a list of elements."""
    return "\n".join(
        getattr(el, "text", "") or "" for el in elements if type(el).__name__ != "Image"
    )


def _image_count(elements: ElementList) -> int:
    """Count Image elements in a list of elements."""
    return sum(1 for el in elements if type(el).__name__ == "Image")


def _structural_key(element: Any) -> tuple[str, str, str]:
    """Return a stable-enough key for cross-parser structural deduplication."""
    metadata = getattr(element, "metadata", None)
    payload = getattr(metadata, "image_base64", None) or ""
    return (
        type(element).__name__,
        normalize_persian_text(getattr(element, "text", "") or "")[:500],
        sha1(payload.encode("ascii", errors="ignore")).hexdigest() if payload else "",
    )


def _element_bbox(element: Any) -> tuple[float, float, float, float] | None:
    """Return a parser-neutral top-left-origin bounding box when available."""
    metadata = getattr(element, "metadata", None)
    bbox = getattr(metadata, "bbox", None)
    if bbox and len(bbox) >= 4:
        try:
            left, top, right, bottom = (float(value) for value in bbox[:4])
            return (
                min(left, right),
                min(top, bottom),
                max(left, right),
                max(top, bottom),
            )
        except (TypeError, ValueError):
            pass
    coordinates = getattr(metadata, "coordinates", None)
    points = getattr(coordinates, "points", None)
    if points:
        try:
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            return min(xs), min(ys), max(xs), max(ys)
        except (IndexError, TypeError, ValueError):
            return None
    return None


def _insert_donor_in_reading_order(base: ElementList, donor: Any) -> None:
    """Insert one donor without silently inventing a structural relationship.

    Geometry is the strongest signal.  A section path produced by the donor's
    own ordered parser is the second choice.  When neither is available the
    element is retained for retrieval, but marked as order-unknown so the
    context normalizer cannot bind it to an unrelated trailing caption.
    """
    donor_bbox = _element_bbox(donor)
    positioned = [(_element_bbox(item), index) for index, item in enumerate(base)]
    positioned = [(bbox, index) for bbox, index in positioned if bbox is not None]
    if donor_bbox is not None and positioned:
        donor_key = (donor_bbox[1], donor_bbox[0])
        for bbox, index in positioned:
            if donor_key < (bbox[1], bbox[0]):
                base.insert(index, donor)
                return
        base.append(donor)
        return

    donor_metadata = getattr(donor, "metadata", None)
    donor_section = getattr(donor_metadata, "section_path", None)
    if donor_section:
        matching = [
            index
            for index, item in enumerate(base)
            if getattr(getattr(item, "metadata", None), "section_path", None)
            == donor_section
        ]
        if matching:
            base.insert(matching[-1] + 1, donor)
            return

    if donor_metadata is not None:
        donor_metadata.reading_order_unknown = True
        donor_metadata.caption_binding_disabled = True
    base.append(donor)


def _merge_structural_donors(
    base: ElementList,
    donors: ElementList,
    expected: dict[str, Any],
) -> ElementList:
    """Add only independently expected, non-duplicate structural elements."""
    merged = list(base)
    seen = {
        _structural_key(element)
        for element in merged
        if type(element).__name__ in _STRUCTURAL_TYPES
    }
    expected_by_type = {
        "Image": int(expected.get("images", 0) or 0),
        "Table": int(expected.get("tables", 0) or 0),
    }
    for element in donors:
        element_type = type(element).__name__
        if element_type not in _STRUCTURAL_TYPES:
            continue
        key = _structural_key(element)
        if key in seen:
            continue
        desired = expected_by_type[element_type]
        existing = sum(type(item).__name__ == element_type for item in merged)
        if desired <= 0 or existing >= desired:
            continue
        _insert_donor_in_reading_order(merged, element)
        seen.add(key)
    return merged


def _merge_docling_page(
    current: ElementList,
    docling: ElementList,
    expected: dict[str, Any],
    minimum_page_quality: float,
) -> tuple[ElementList, bool]:
    """Use Docling as a structural donor and, only if better, as text donor."""
    if not docling:
        return current, False

    current_text = [
        element
        for element in current
        if type(element).__name__ not in _STRUCTURAL_TYPES
    ]
    docling_text = [
        element
        for element in docling
        if type(element).__name__ not in _STRUCTURAL_TYPES
    ]

    current_score = evaluate_page_elements(current_text)["score"]
    docling_score = evaluate_page_elements(docling_text)["score"]
    text_replaced = (
        bool(docling_text)
        and current_score < minimum_page_quality
        and docling_score > current_score + _QUALITY_MARGIN
    )
    if text_replaced:
        # Docling's sequence is already in its native reading order.  Keep it
        # intact and use current structures only as gap-fillers.
        return _merge_structural_donors(list(docling), current, expected), True

    # Healthy current text remains authoritative.  Crucially, keep *all*
    # current elements in their original interleaved order and insert only
    # missing Docling structures.
    return _merge_structural_donors(list(current), docling, expected), False


def _partition_with_docling(
    filename: str,
    languages: list[str],
    page_numbers: list[int],
) -> ElementList:
    """Run the configured Docling backend only when the fast ensemble needs it."""
    from src.rag.ingestion.docling_partitioning import partition_pdf_docling

    return partition_pdf_docling(
        filename,
        languages,
        device=appConfig.get("docling_device", "auto"),
        ocr_enabled=appConfig.get("docling_ocr_enabled", True),
        image_scale=appConfig.get("docling_image_scale", 2.0),
        timeout_seconds=appConfig.get("docling_timeout_seconds", 300),
        num_threads=appConfig.get("docling_num_threads", 4),
        batch_size=appConfig.get("docling_batch_size", 8),
        queue_size=appConfig.get("docling_queue_size", 16),
        page_batch_size=appConfig.get("docling_page_batch_size", 10),
        max_image_pixels=appConfig.get("docling_max_image_pixels", 2097152),
        max_image_bytes=appConfig.get("docling_max_image_bytes", 1048576),
        page_numbers=page_numbers,
    )


def _detect_page_language(text: str) -> str:
    """Detect broad script direction without assuming Persian/English only."""
    if not text.strip():
        return "unknown"
    rtl_count = sum(
        1
        for ch in text
        if unicodedata.bidirectional(ch) in {"R", "AL"}
        and unicodedata.category(ch).startswith("L")
    )
    arabic_script_count = sum(
        1
        for ch in text
        if (
            "\u0600" <= ch <= "\u06ff"
            or "\u0750" <= ch <= "\u077f"
            or "\u08a0" <= ch <= "\u08ff"
        )
        and unicodedata.category(ch).startswith("L")
    )
    ltr_count = sum(
        1
        for ch in text
        if unicodedata.bidirectional(ch) == "L"
        and unicodedata.category(ch).startswith("L")
    )
    latin_script_count = sum(
        1
        for ch in text
        if "LATIN" in unicodedata.name(ch, "")
        and unicodedata.category(ch).startswith("L")
    )
    total = rtl_count + ltr_count
    if total == 0:
        return "unknown"
    ratio = rtl_count / total
    if ratio > 0.6:
        # Preserve the historical label for Arabic-script documents while
        # supporting other RTL scripts through the generic ``rtl`` label.
        return "persian" if arabic_script_count >= rtl_count * 0.6 else "rtl"
    if ratio < 0.3:
        return "english" if latin_script_count >= ltr_count * 0.6 else "ltr"
    return "mixed"


def _filter_navigation_pages(
    elements: ElementList,
    navigation_pages: set[int],
) -> ElementList:
    """Filter out elements belonging to navigation/TOC pages."""
    if not navigation_pages:
        return elements
    return [
        el
        for el in elements
        if (getattr(el.metadata, "page_number", None) or 0) not in navigation_pages
    ]


def _open_pdf_safe(filename: str) -> tuple[int, set[int]]:
    """Safely open PDF document and extract page count and TOC navigation pages."""
    import fitz

    from src.rag.ingestion.pdf_partitioning import (
        _find_toc_pages,
        _is_toc_page,
    )

    try:
        with fitz.open(filename) as doc:
            if doc.is_encrypted:
                raise ValueError(f"PDF document is encrypted: {filename}")
            total = len(doc)
            if total == 0:
                raise ValueError(f"PDF document has zero pages: {filename}")

            nav = _find_toc_pages(doc) | {
                p.number + 1
                for p in doc
                if _is_toc_page(normalize_persian_text(p.get_text("text") or ""))
            }
            if not appConfig.get("pdf_skip_navigation_pages", True):
                nav = set()
            return total, nav
    except Exception as exc:
        logger.error("pdf_open_failed", filename=filename, error=str(exc))
        raise


def _fragmented_image_pages(
    elements: ElementList,
    structure_expectations: StructureMap,
) -> set[int]:
    """Detect pages where a single figure was split into multiple internal crops."""
    grouped = elements_by_page(elements)
    fragmented: set[int] = set()
    for page_num, expected in structure_expectations.items():
        expected_imgs = int(expected.get("images", 0) or 0)
        if expected_imgs <= 0:
            continue
        actual = _image_count(grouped.get(page_num, []))
        threshold = max(
            _FRAGMENTATION_MIN,
            int(expected_imgs * _FRAGMENTATION_RATIO),
        )
        if actual >= threshold:
            fragmented.add(page_num)
            logger.debug(
                "fragmented_page_detected",
                page=page_num,
                expected=expected_imgs,
                actual=actual,
                threshold=threshold,
            )
    return fragmented


def _replace_fragmented_images(
    primary_page: ElementList,
    adaptive_page: ElementList,
) -> ElementList | None:
    """Replace fragmented image crops with a coherent single figure from adaptive parser."""
    adaptive_imgs = [el for el in adaptive_page if type(el).__name__ == "Image"]
    if not adaptive_imgs:
        return None

    primary_text = [el for el in primary_page if type(el).__name__ != "Image"]
    adaptive_text = [el for el in adaptive_page if type(el).__name__ != "Image"]

    p_score = evaluate_page_elements(primary_text)["score"]
    a_score = evaluate_page_elements(adaptive_text)["score"]

    expected = {"images": len(adaptive_imgs), "tables": 0}
    if p_score < _MIN_PAGE_QUALITY and a_score < _MIN_PAGE_QUALITY:
        if a_score >= p_score:
            return list(adaptive_page)
        return _merge_structural_donors(primary_text, adaptive_imgs, expected)

    use_adaptive = a_score > p_score + _QUALITY_MARGIN
    if use_adaptive:
        return list(adaptive_page)
    return _merge_structural_donors(primary_text, adaptive_imgs, expected)


def _check_quality_gate(
    quality: dict[str, Any],
    structure: dict[str, Any],
    navigation_pages: set[int],
    context: str,
) -> None:
    """Reject unusable text and enforce the configured structural SLO."""
    bad = sorted(set(quality["bad_pages"]) - navigation_pages)
    if quality["score"] < appConfig["pdf_min_quality"]:
        raise ValueError(
            f"{context} failed quality gate: "
            f"text={quality['score']:.3f}, "
            f"bad_pages={bad}, "
            f"structure={structure['score']:.3f}, "
            f"missing={structure['missing_pages']}"
        )
    structure_mode = (
        str(appConfig.get("pdf_structure_gate_mode", "reject")).strip().casefold()
    )
    minimum_structure = float(appConfig.get("pdf_min_structure_quality", 0.75))
    if structure_mode == "reject" and structure["score"] < minimum_structure:
        raise ValueError(
            f"{context} failed structure quality gate: "
            f"structure={structure['score']:.3f}, "
            f"required={minimum_structure:.3f}, "
            f"missing={structure['missing_pages']}"
        )
    if bad or structure["missing_pages"]:
        logger.warning(
            "pdf_ensemble_accepted_best_effort",
            context=context,
            quality_score=quality["score"],
            coverage=quality["coverage"],
            bad_pages=bad,
            structure_score=structure["score"],
            missing_structures=structure["missing_pages"],
        )


def _page_route_reasons(
    page_number: int,
    *,
    bad_pages: set[int],
    missing_structure_pages: set[int],
    fragmented_pages: set[int],
    rtl_pages: set[int],
) -> tuple[str, ...]:
    reasons: list[str] = []
    if page_number in bad_pages:
        reasons.append("low_text_quality")
    if page_number in missing_structure_pages:
        reasons.append("missing_structure")
    if page_number in fragmented_pages:
        reasons.append("fragmented_figure")
    if page_number in rtl_pages:
        reasons.append("rtl_or_mixed_reading_order")
    return tuple(reasons)


def _structure_repair_pages(structure: dict[str, Any]) -> set[int]:
    """Select material structure losses for the expensive Docling pass."""
    pages: set[int] = set()
    for page_number, reasons in structure.get("missing_pages", {}).items():
        for reason in reasons:
            if reason in {
                "table_not_preserved",
                "figure_or_image_not_preserved",
            } or reason.startswith(
                (
                    "tables_partially_preserved:",
                    "table_identity_not_preserved:",
                    "table_caption_not_bound:",
                    "figure_caption_not_bound:",
                )
            ):
                pages.add(int(page_number))
                break
            if reason.startswith("images_partially_preserved:"):
                try:
                    ratio = reason.rsplit(":", 1)[1]
                    actual, expected = (int(value) for value in ratio.split("/", 1))
                except (TypeError, ValueError):
                    pages.add(int(page_number))
                    break
                # One coherent image out of two expected candidates is often
                # already the intended composite figure. Repair only material
                # loss; keep the partial condition in metrics for audit.
                if expected and actual / expected < 0.5:
                    pages.add(int(page_number))
                    break
    return pages


def _select_page(
    page_num: int,
    primary: ElementList,
    adaptive: ElementList,
    fallback_pages: list[int],
    fragmented_pages: set[int],
    page_exp: StructureMap,
) -> tuple[ElementList, str]:
    """Select the highest-quality page elements between primary and adaptive parsers."""
    lang = _detect_page_language(_page_text(primary))
    lang_bonus = _RTL_QUALITY_BONUS if lang in {"persian", "rtl"} else 0.0

    p_q = evaluate_page_elements(primary)["score"]
    a_q = evaluate_page_elements(adaptive)["score"]
    expectations = {page_num: page_exp.get(page_num, {"tables": 0, "images": 0})}
    p_struct = evaluate_structure_coverage(primary, expectations)["score"]
    a_struct = evaluate_structure_coverage(adaptive, expectations)["score"]

    # Fragmented image fix
    if page_num in fragmented_pages:
        exp_imgs = int(expectations[page_num].get("images", 0) or 0)
        if 0 < _image_count(adaptive) <= max(1, exp_imgs):
            coherent = _replace_fragmented_images(primary, adaptive)
            if coherent is not None:
                return coherent, "hybrid-figure"

    # PyMuPDF4LLM's markdown path can assign a perfect character-level score
    # to logically scrambled RTL text. The geometry-aware adaptive parser is
    # the safer source for Persian/mixed pages when it preserves structure and
    # remains within a small quality margin.
    if (
        lang in {"persian", "rtl", "mixed"}
        and adaptive
        and a_q >= max(_MIN_PAGE_QUALITY, p_q - 0.05)
        and a_struct >= p_struct
    ):
        return adaptive, "adaptive-rtl"

    # Adaptive if meaningfully better
    if (
        page_num in fallback_pages
        and adaptive
        and (a_struct > p_struct or a_q > p_q + _QUALITY_MARGIN - lang_bonus)
    ):
        return adaptive, "adaptive"

    if primary:
        return primary, "pymupdf4llm-layout"
    if adaptive:
        return adaptive, "adaptive"
    return [], "empty"


# ── Public API ─────────────────────────────────────────────────────────────


