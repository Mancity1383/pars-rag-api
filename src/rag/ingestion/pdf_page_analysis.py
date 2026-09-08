"""PDF page classification, navigation and margin heuristics."""

import re
from collections import Counter
from typing import Any

from src.config.index import appConfig
from src.rag.ingestion.pdf_quality import evaluate_text_quality
from src.rag.ingestion.pdf_text_quality import CRITICAL_NATIVE_TEXT_REASONS
from src.utils.document_heuristics import is_toc_heading
from src.utils.persian_normalizer import normalize_persian_text

__all__ = [
    "_calc_margin_threshold",
    "_canonical_margin_text",
    "_find_repeated_margin_texts",
    "_find_toc_pages",
    "_is_in_margin",
    "_is_likely_scanned_page",
    "_is_title_block",
    "_is_toc_page",
    "_looks_like_spatial_toc",
    "_native_text_is_degraded",
    "_page_margin_ratios",
    "_text_quality_score",
    "_unicode_integer",
]


def _page_margin_ratios() -> tuple[float, float]:
    """Read live configuration so tests/operators can tune without reimport."""
    return (
        float(appConfig.get("pdf_page_top_margin_ratio", 0.07)),
        float(appConfig.get("pdf_page_bottom_margin_ratio", 0.07)),
    )


def _is_in_margin(y0: float, y1: float, page_height: float) -> bool:
    top_ratio, bottom_ratio = _page_margin_ratios()
    return y1 <= page_height * top_ratio or y0 >= page_height * (1.0 - bottom_ratio)


def _canonical_margin_text(text: str) -> str:
    text = normalize_persian_text(text).casefold()
    text = re.sub(r"\d+", "#", text)
    return re.sub(r"\s+", " ", text).strip()


def _calc_margin_threshold(total_pages: int) -> int:
    """Compute dynamic threshold for running headers based on document page count."""
    if total_pages <= 3:
        return 2
    if total_pages <= 10:
        return 2
    return min(4, max(2, int(total_pages * 0.25)))


def _find_repeated_margin_texts(document: Any) -> set[str]:
    """Find true running headers/footers using an adaptive page count threshold."""
    candidates = Counter()
    per_page = []
    total_pages = len(document)

    for page in document:
        page_candidates = set()
        page_height = page.rect.height
        for block in page.get_text("blocks", sort=True):
            x0, y0, x1, y1, text = block[:5]
            if _is_in_margin(y0, y1, page_height):
                canonical = _canonical_margin_text(text)
                if canonical:
                    page_candidates.add(canonical)
        candidates.update(page_candidates)
        per_page.append(page_candidates)

    threshold = _calc_margin_threshold(total_pages)
    return {candidate for candidate, count in candidates.items() if count >= threshold}


def _find_toc_pages(document: Any) -> set[int]:
    """Track multi-page TOC sequences across document pages."""
    toc_pages = set()
    in_toc_sequence = False

    early_page_limit = max(5, int(len(document) * 0.25) + 1)
    for page in document:
        text = normalize_persian_text(page.get_text("text") or "")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            continue

        is_heading_page = any(is_toc_heading(line) for line in lines[:10])
        spatial_toc = page.number + 1 <= early_page_limit and _looks_like_spatial_toc(
            page
        )
        page_ref_lines = sum(
            bool(
                re.search(
                    r"(?:\.{2,}|…+|·{2,}|•{2,})\s*[\(\[]?[\d۰-۹]+\s*[\)\]]?\s*$", line
                )
            )
            for line in lines
        )

        numbered_lines = sum(
            bool(re.match(r"^[\d۰-۹]+(?:\.[\d۰-۹]+)*\s+\S", line)) for line in lines
        )

        ref_ratio = page_ref_lines / len(lines)
        looks_like_toc_content = (
            page_ref_lines >= 3 or numbered_lines >= 5 or ref_ratio >= 0.25
        )

        if is_heading_page or spatial_toc:
            in_toc_sequence = True
        elif in_toc_sequence and not looks_like_toc_content:
            in_toc_sequence = False

        if (
            is_heading_page
            or spatial_toc
            or (in_toc_sequence and looks_like_toc_content)
        ):
            toc_pages.add(page.number + 1)

    return toc_pages


def _unicode_integer(value: Any) -> int | None:
    if value is None:
        return None
    try:
        raw = str(value).strip()
        translated = raw.translate(
            str.maketrans(
                "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
                "01234567890123456789",
            )
        )
        match = re.fullmatch(r"(\d+)[.)]?", translated)
        return int(match.group(1)) if match else None
    except (ValueError, TypeError):
        return None


def _looks_like_spatial_toc(page: Any) -> bool:
    """Detect early two-column TOCs even when Persian glyph maps are broken."""
    try:
        words = page.get_text("words", sort=True) or []
    except Exception:
        return False
    markers = []
    references = []
    for word in words:
        token = str(word[4] or "").strip()
        number = _unicode_integer(token)
        if number is None:
            continue
        item = {
            "number": number,
            "x": (float(word[0]) + float(word[2])) / 2,
            "y": (float(word[1]) + float(word[3])) / 2,
        }
        if token.endswith((".", ")")):
            markers.append(item)
        else:
            references.append(item)
    if len(markers) < 3 or len(references) < 3:
        return False

    marker_numbers = sorted({item["number"] for item in markers})
    has_sequence = any(
        marker_numbers[index + 2] - marker_numbers[index] == 2
        for index in range(len(marker_numbers) - 2)
    )
    if not has_sequence:
        return False

    # Dense questionnaires and ruled forms often contain a numbered field at
    # the left and a numeric response box far to the right.  Geometrically that
    # looks like a two-column TOC, but it is source content and must never be
    # discarded as navigation.  Requiring both many vector rules and a
    # detected table keeps the veto narrow; a genuinely ruled contents page
    # with a textual TOC heading is still caught by ``_find_toc_pages``.
    try:
        drawings = page.get_drawings() or []
    except Exception:
        drawings = []
    if len(drawings) >= 20:
        try:
            detected_tables = page.find_tables().tables
        except Exception:
            detected_tables = []
        if any(
            len([cell for cell in (getattr(table, "cells", None) or []) if cell])
            >= 12
            for table in detected_tables
        ):
            return False

    max_y_gap = max(6.0, float(page.rect.height) * 0.012)
    min_x_gap = float(page.rect.width) * 0.30
    matched_levels = {
        round(marker["y"] / max_y_gap)
        for marker in markers
        for reference in references
        if (
            abs(marker["y"] - reference["y"]) <= max_y_gap
            and abs(marker["x"] - reference["x"]) >= min_x_gap
        )
    }
    return len(matched_levels) >= 3


def _is_toc_page(text: str) -> bool:
    """Detect navigation-only contents pages across full page content with relative ratios."""
    normalized = normalize_persian_text(text)
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    if not lines:
        return False

    has_toc_heading = any(is_toc_heading(line) for line in lines[:10])
    page_ref_count = sum(
        bool(
            re.search(
                r"(?:\.{2,}|…+|·{2,}|•{2,})\s*[\(\[]?[\d۰-۹]+\s*[\)\]]?\s*$", line
            )
        )
        for line in lines
    )

    num_head_count = sum(
        bool(re.match(r"^[\d۰-۹]+(?:\.[\d۰-۹]+)*\s+\S+", line)) for line in lines
    )

    total_lines = len(lines)
    ref_ratio = page_ref_count / total_lines

    if has_toc_heading:
        return page_ref_count >= 2 or num_head_count >= 3 or ref_ratio >= 0.2
    # A fixed four-reference threshold misclassifies long questionnaires that
    # happen to use dot leaders for a handful of numbered answer choices.  On
    # heading-less pages, require navigation references to be locally dense;
    # short TOCs remain detectable while long content pages need a meaningful
    # reference ratio.
    return (
        page_ref_count >= 4 and (total_lines <= 40 or ref_ratio >= 0.12)
    ) or (ref_ratio >= 0.35 and total_lines >= 5)


def _is_likely_scanned_page(page: Any, native_text: str) -> bool:
    """Multi-signal scanned page detection using text density and full-page image coverage."""
    text_length = len(native_text.strip())
    page_area = max(1.0, page.rect.width * page.rect.height)

    images = page.get_images(full=True)
    has_full_page_image = False
    for img in images:
        try:
            rects = page.get_image_rects(img[0])
            if rects and (rects[0].width * rects[0].height) / page_area >= 0.70:
                has_full_page_image = True
                break
        except Exception:
            continue

    text_density = text_length / page_area
    min_density = appConfig.get("pdf_min_text_density", 0.0003)

    return (has_full_page_image and text_length < 150) or (
        text_length < 20 and text_density < min_density
    )


def _native_text_is_degraded(text: str) -> bool:
    """Flag broken PDF text maps/kerning while avoiding OCR of source-code pages."""
    quality = evaluate_text_quality(text)
    threshold = float(appConfig.get("pdf_min_partition_page_quality", 0.62))
    return quality["characters"] >= 80 and (
        quality["score"] < threshold
        or quality.get("invalid_ratio", 0) > 0
        or bool(CRITICAL_NATIVE_TEXT_REASONS & set(quality.get("reasons", [])))
    )


def _text_quality_score(text: str) -> float:
    """A language-neutral score used to keep OCR only when it improves extraction."""
    return evaluate_text_quality(text)["score"]


def _is_title_block(
    text: str, spans: list[dict], median_font_size: float, page_width: float
) -> bool:
    """Detect title/heading block using multi-factor font, style, and positioning metrics."""
    if not text or len(text) > 220:
        return False
    line_count = text.count("\n") + 1
    if line_count > 3:
        return False
    if not spans:
        return False

    largest_font = max((span.get("size", 0) for span in spans), default=0)
    size_ratio = largest_font / max(median_font_size, 1.0)

    is_bold = any(
        "bold" in (span.get("font", "") or "").lower()
        or bool(span.get("flags", 0) & (1 << 4))
        for span in spans
    )

    block_spans_x = [span.get("origin", (0, 0))[0] for span in spans]
    is_centered = False
    if block_spans_x and page_width > 0:
        avg_x = sum(block_spans_x) / len(block_spans_x)
        is_centered = abs(avg_x - page_width / 2) < page_width * 0.25

    is_numbered = bool(re.match(r"^[\d۰-۹]+(?:[.\-][\d۰-۹]+)*\s+\S", text))

    return (
        size_ratio >= 1.20
        or (size_ratio >= 1.04 and is_bold)
        or (is_bold and is_centered and len(text) <= 120)
        or is_numbered
    )
