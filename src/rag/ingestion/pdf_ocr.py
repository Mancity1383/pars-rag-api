"""PDF OCR backends, preprocessing and quality selection."""

import io
import re
from functools import lru_cache
from typing import Any

from unstructured.documents.elements import ElementMetadata, NarrativeText

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.env_setup import configure_tesseract
from src.rag.ingestion.ocr_quality import assess_visual_ocr_text
from src.rag.ingestion.pdf_page_analysis import _page_margin_ratios
from src.rag.ingestion.pdf_quality import evaluate_text_quality
from src.rag.ingestion.pdf_rendering import _safe_render_matrix
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)

IMAGE_OCR_MODES = frozenset({"auto", "best-quality", "paddle", "tesseract", "disabled"})


def normalize_image_ocr_mode(value: Any, default: str = "auto") -> str:
    """Normalize public OCR policy labels without silently changing engines."""

    normalized = str(value or "").strip().casefold().replace("_", "-")
    aliases = {
        "adaptive": "auto",
        "fallback": "auto",
        "best": "best-quality",
        "both": "best-quality",
        "paddleocr": "paddle",
        "pp-ocrv5": "paddle",
        "off": "disabled",
        "none": "disabled",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized in IMAGE_OCR_MODES:
        return normalized
    fallback = str(default or "auto").strip().casefold().replace("_", "-")
    fallback = aliases.get(fallback, fallback)
    return fallback if fallback in IMAGE_OCR_MODES else "auto"


__all__ = [
    "_ocr_figure_caption",
    "_ocr_page",
    "_ocr_text_quality_score",
    "_paddle_ocr_page",
    "_preprocess_for_ocr",
    "_safe_ocr_page",
    "_sort_ocr_lines_reading_order",
    "IMAGE_OCR_MODES",
    "normalize_image_ocr_mode",
    "resolve_ocr_languages",
]


def _sort_ocr_lines_reading_order(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort OCR lines in column-aware logical reading order.

    OCR engines normally return geometry in visual order.  A global y/x sort
    interleaves the left and right columns of a two-column page, which then
    contaminates chunks and retrieval context.  We first look for two stable
    horizontal clusters and read an entire column at a time; simple pages keep
    the cheaper row-wise ordering.
    """

    positioned = []
    unpositioned = []
    for index, item in enumerate(lines):
        box = item.get("bbox") or []
        if len(box) >= 4:
            if isinstance(box[0], (list, tuple)):
                xs = [float(p[0]) for p in box if hasattr(p, "__len__") and len(p) >= 2]
                ys = [float(p[1]) for p in box if hasattr(p, "__len__") and len(p) >= 2]
                if xs and ys:
                    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                    positioned.append((index, item, x0, y0, x1, y1, (y0 + y1) / 2.0))
                else:
                    unpositioned.append((index, item))
            else:
                x0, y0, x1, y1 = (float(value) for value in box[:4])
                positioned.append((index, item, x0, y0, x1, y1, (y0 + y1) / 2.0))
        else:
            unpositioned.append((index, item))

    def _row_order(entries: list[tuple]) -> list[dict[str, Any]]:
        entries.sort(key=lambda value: (value[6], value[2], value[0]))
        rows: list[list[tuple]] = []
        for entry in entries:
            height = max(1.0, entry[5] - entry[3])
            if not rows:
                rows.append([entry])
                continue
            row_center = sum(value[6] for value in rows[-1]) / len(rows[-1])
            tolerance = max(4.0, height * 0.6)
            if abs(entry[6] - row_center) <= tolerance:
                rows[-1].append(entry)
            else:
                rows.append([entry])

        result: list[dict[str, Any]] = []
        for row in rows:
            row_text = " ".join(str(value[1].get("text") or "") for value in row)
            rtl_characters = len(re.findall(r"[\u0600-\u06ff\u0750-\u077f]", row_text))
            latin_characters = len(re.findall(r"[A-Za-z]", row_text))
            row.sort(
                key=lambda value: (value[2], value[0]),
                reverse=rtl_characters > latin_characters,
            )
            result.extend(value[1] for value in row)
        return result

    def _column_groups(entries: list[tuple]) -> tuple[list[tuple], list[tuple]] | None:
        if len(entries) < 8:
            return None
        min_x = min(entry[2] for entry in entries)
        max_x = max(entry[4] for entry in entries)
        content_width = max_x - min_x
        if content_width <= 0:
            return None
        narrow = [
            entry for entry in entries if (entry[4] - entry[2]) / content_width < 0.72
        ]
        if len(narrow) < 8:
            return None
        centers = sorted((entry[2] + entry[4]) / 2.0 for entry in narrow)
        gap, gap_index = max(
            (
                (centers[index + 1] - centers[index], index)
                for index in range(len(centers) - 1)
            ),
            default=(0.0, -1),
        )
        if gap_index < 0 or gap / content_width < 0.14:
            return None
        split = (centers[gap_index] + centers[gap_index + 1]) / 2.0
        left = [entry for entry in narrow if (entry[2] + entry[4]) / 2.0 < split]
        right = [entry for entry in narrow if entry not in left]
        minimum_cluster = max(3, int(len(narrow) * 0.18))
        if len(left) < minimum_cluster or len(right) < minimum_cluster:
            return None
        slack = content_width * 0.08
        left_clear = sum(entry[4] <= split + slack for entry in left) / len(left)
        right_clear = sum(entry[2] >= split - slack for entry in right) / len(right)
        if min(left_clear, right_clear) < 0.75:
            return None
        return left, right

    ordered: list[dict[str, Any]] = []
    columns = _column_groups(positioned)
    if columns is None:
        ordered.extend(_row_order(positioned))
    else:
        left, right = columns
        column_ids = {id(entry[1]) for entry in left + right}
        spanning = [entry for entry in positioned if id(entry[1]) not in column_ids]
        column_top = min(entry[3] for entry in left + right)
        top = [entry for entry in spanning if entry[6] <= column_top]
        bottom = [entry for entry in spanning if entry not in top]
        document_text = " ".join(
            str(entry[1].get("text") or "") for entry in positioned
        )
        rtl_characters = len(re.findall(r"[\u0600-\u06ff\u0750-\u077f]", document_text))
        latin_characters = len(re.findall(r"[A-Za-z]", document_text))
        first, second = (
            (right, left) if rtl_characters > latin_characters else (left, right)
        )
        ordered.extend(_row_order(top))
        ordered.extend(_row_order(first))
        ordered.extend(_row_order(second))
        ordered.extend(
            _row_order(
                sorted(
                    bottom,
                    key=lambda entry: (
                        entry[6],
                        entry[2],
                    ),
                )
            )
        )
    ordered.extend(item for _, item in sorted(unpositioned))
    return ordered


@lru_cache(maxsize=8)
def _resolve_ocr_language_state(
    requested: tuple[str, ...],
) -> tuple[tuple[str, ...], bool]:
    try:
        import pytesseract

        executable, _tessdata = configure_tesseract()
        if not executable:
            raise RuntimeError("Tesseract executable was not found")
        installed = set(pytesseract.get_languages(config=""))
    except Exception as exc:
        logger.warning(
            "tesseract_language_detection_failed",
            requested=list(requested),
            error=str(exc),
        )
        return requested, False

    available = [language for language in requested if language in installed]
    missing = sorted(set(requested) - installed)
    if missing:
        logger.warning(
            "tesseract_languages_missing",
            missing=missing,
            installed=sorted(installed),
        )
    if available:
        return tuple(available), True
    if "eng" in installed:
        logger.warning(
            "tesseract_no_requested_language_available_using_english",
            requested=list(requested),
        )
        return ("eng",), True
    logger.warning(
        "tesseract_no_usable_language_installed",
        requested=list(requested),
        installed=sorted(installed),
    )
    return requested, False


def _resolve_ocr_languages_cached(requested: tuple[str, ...]) -> list[str]:
    resolved, _ready = _resolve_ocr_language_state(requested)
    return list(resolved)


def _tesseract_ready(languages: list[str]) -> bool:
    requested = tuple(
        dict.fromkeys(language.strip() for language in languages if language.strip())
    )
    _resolved, ready = _resolve_ocr_language_state(requested)
    return ready


def resolve_ocr_languages(languages: list[str]) -> list[str]:
    requested = tuple(
        dict.fromkeys(language.strip() for language in languages if language.strip())
    )
    return _resolve_ocr_languages_cached(requested)


def _preprocess_for_ocr(image: Any) -> Any:
    """Preprocess image for clean Tesseract OCR recognition."""
    from PIL import ImageEnhance, ImageFilter, ImageOps, ImageStat

    gray = ImageOps.grayscale(image)
    stat = ImageStat.Stat(gray)
    if stat.stddev[0] < 45:
        gray = gray.filter(ImageFilter.MedianFilter(size=3))

    enhanced = ImageOps.autocontrast(gray, cutoff=2)
    sharpness = ImageStat.Stat(enhanced).stddev[0]
    if sharpness < 60:
        enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.8)

    return enhanced


def _ocr_page(
    page: Any,
    languages: list[str],
    crop_margins: bool = False,
    exclude_bboxes: list[tuple] | None = None,
) -> list[NarrativeText]:
    import fitz
    import pytesseract
    from PIL import Image, ImageDraw

    clip = page.rect
    if crop_margins:
        clip = fitz.Rect(
            page.rect.x0,
            page.rect.y0 + page.rect.height * _page_margin_ratios()[0],
            page.rect.x1,
            page.rect.y1 - page.rect.height * _page_margin_ratios()[1],
        )
    pixmap = page.get_pixmap(
        matrix=_safe_render_matrix(page, appConfig["pdf_ocr_dpi"]),
        alpha=False,
        clip=clip,
    )
    image = Image.open(io.BytesIO(pixmap.tobytes("png")))
    if exclude_bboxes:
        draw = ImageDraw.Draw(image)
        scale_x = image.width / max(1.0, clip.width)
        scale_y = image.height / max(1.0, clip.height)
        for bbox in exclude_bboxes:
            intersected = fitz.Rect(bbox) & clip
            if intersected.is_empty or not intersected.is_valid:
                continue
            pixel_bbox = (
                max(0, min(image.width, int((intersected.x0 - clip.x0) * scale_x))),
                max(0, min(image.height, int((intersected.y0 - clip.y0) * scale_y))),
                max(0, min(image.width, int((intersected.x1 - clip.x0) * scale_x))),
                max(0, min(image.height, int((intersected.y1 - clip.y0) * scale_y))),
            )
            if pixel_bbox[2] > pixel_bbox[0] and pixel_bbox[3] > pixel_bbox[1]:
                draw.rectangle(pixel_bbox, fill="white")

    resolved_languages = resolve_ocr_languages(languages)
    has_persian = any(lang in resolved_languages for lang in ("fas", "per", "fa"))
    processed_image = _preprocess_for_ocr(image)

    psm_config = "--psm 3 --oem 1"
    if has_persian:
        psm_config += " -c preserve_interword_spaces=1"

    text = pytesseract.image_to_string(
        processed_image,
        lang="+".join(resolved_languages),
        config=psm_config,
    )
    text = normalize_persian_text(text)
    if not text:
        return []
    metadata = ElementMetadata(page_number=page.number + 1)
    metadata.bbox = tuple(clip)
    return [
        NarrativeText(
            text=text,
            metadata=metadata,
        )
    ]


def _paddle_ocr_page(
    page: Any,
    crop_margins: bool = False,
    exclude_bboxes: list[tuple] | None = None,
) -> list[NarrativeText]:
    """Recognize one page with the isolated local Persian PaddleOCR worker."""
    import fitz
    from PIL import Image, ImageDraw

    from src.rag.ingestion.paddleocr_local import local_paddleocr

    if not local_paddleocr.available():
        return []
    clip = page.rect
    if crop_margins:
        clip = fitz.Rect(
            page.rect.x0,
            page.rect.y0 + page.rect.height * _page_margin_ratios()[0],
            page.rect.x1,
            page.rect.y1 - page.rect.height * _page_margin_ratios()[1],
        )
    pixmap = page.get_pixmap(
        matrix=_safe_render_matrix(page, appConfig["pdf_ocr_dpi"]),
        alpha=False,
        clip=clip,
    )
    image = Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")
    if exclude_bboxes:
        draw = ImageDraw.Draw(image)
        scale_x = image.width / max(1.0, clip.width)
        scale_y = image.height / max(1.0, clip.height)
        for bbox in exclude_bboxes:
            intersected = fitz.Rect(bbox) & clip
            if intersected.is_empty or not intersected.is_valid:
                continue
            pixel_bbox = (
                max(0, min(image.width, int((intersected.x0 - clip.x0) * scale_x))),
                max(0, min(image.height, int((intersected.y0 - clip.y0) * scale_y))),
                max(0, min(image.width, int((intersected.x1 - clip.x0) * scale_x))),
                max(0, min(image.height, int((intersected.y1 - clip.y0) * scale_y))),
            )
            if pixel_bbox[2] > pixel_bbox[0] and pixel_bbox[3] > pixel_bbox[1]:
                draw.rectangle(pixel_bbox, fill="white")
    payload = io.BytesIO()
    image.save(payload, format="PNG", optimize=True)
    lines = local_paddleocr.recognize(payload.getvalue())
    lines = _sort_ocr_lines_reading_order(lines)
    text = normalize_persian_text(
        "\n".join(item["text"] for item in lines if item.get("text"))
    )
    if not text:
        return []
    metadata = ElementMetadata(page_number=page.number + 1)
    metadata.bbox = tuple(clip)
    return [NarrativeText(text=text, metadata=metadata)]


def _ocr_text_quality_score(text: str, languages: list[str]) -> float:
    """Score OCR artifacts that generic printable-text checks cannot detect."""
    quality = evaluate_text_quality(text)
    score = float(quality["score"])
    visual_quality = assess_visual_ocr_text(text, allow_numeric_only=True)
    visual_reasons = set(visual_quality["reasons"])
    if "empty_or_placeholder" in visual_reasons:
        score = 0.0
    elif "excessive_symbols" in visual_reasons:
        score = min(score, 0.25)
    has_persian = any(
        language.lower() in {"fas", "per", "fa"} for language in languages
    )
    if not has_persian:
        return score

    # On Persian pages, isolated Latin characters are commonly substitutions
    # for Persian glyphs. Count Latin singletons specifically; the generic
    # isolated-alpha ratio also includes valid one-letter Persian tokens.
    alpha_tokens = re.findall(r"[^\W\d_]+", text or "", flags=re.UNICODE)
    isolated_latin_ratio = len(
        re.findall(
            r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])",
            text or "",
        )
    ) / max(1, len(alpha_tokens))
    isolated_penalty = min(
        0.45,
        isolated_latin_ratio * 1.2,
    )
    # Generic quality already penalizes joined tokens and invalid glyphs.
    # Apply only a small Persian-specific increment instead of discarding the
    # base score and accidentally rating noisy OCR as perfect.
    joined_penalty = min(
        0.10,
        float(quality.get("long_token_ratio", 0.0)) * 0.10,
    )
    invalid_penalty = min(
        0.10,
        float(quality.get("invalid_ratio", 0.0)) * 0.5,
    )
    return max(
        0.0,
        min(
            1.0,
            score - isolated_penalty - joined_penalty - invalid_penalty,
        ),
    )


def _safe_ocr_page(page: Any, languages: list[str], **kwargs) -> list[NarrativeText]:
    """Choose the best OCR candidate without allowing either runtime to fail."""
    has_rtl_language = any(
        language.lower() in {"fas", "per", "fa", "ara", "ar", "urd", "ur"}
        for language in languages
    )
    tesseract_elements = []
    if _tesseract_ready(languages):
        try:
            tesseract_elements = _ocr_page(page, languages, **kwargs)
        except Exception as exc:
            logger.warning(
                "adaptive_pdf_tesseract_page_ocr_failed",
                page_number=page.number + 1,
                languages=languages,
                error=str(exc),
                exc_info=True,
            )
    if tesseract_elements:
        tesseract_text = "\n".join(item.text for item in tesseract_elements)
        tesseract_score = _ocr_text_quality_score(
            tesseract_text,
            languages,
        )
        # Printable-text scoring cannot reliably distinguish a short but
        # plausible RTL OCR fragment from a complete page. Let Paddle compete
        # on RTL pages, where its detector usually provides the missing layout
        # coverage. Retain the fast path for other scripts.
        if tesseract_score >= 0.94 and not has_rtl_language:
            logger.info(
                "adaptive_pdf_paddle_skipped_tesseract_high_quality",
                page_number=page.number + 1,
                tesseract_quality=round(tesseract_score, 3),
            )
            return tesseract_elements

    paddle_elements = []
    try:
        paddle_elements = _paddle_ocr_page(page, **kwargs)
    except Exception as exc:
        logger.warning(
            "adaptive_pdf_paddle_page_ocr_failed",
            page_number=page.number + 1,
            error=str(exc),
            exc_info=True,
        )

    if not paddle_elements:
        return tesseract_elements
    if not tesseract_elements:
        logger.info(
            "adaptive_pdf_paddle_selected_tesseract_empty",
            page_number=page.number + 1,
        )
        return paddle_elements

    tesseract_text = "\n".join(item.text for item in tesseract_elements)
    paddle_text = "\n".join(item.text for item in paddle_elements)
    tesseract_score = _ocr_text_quality_score(tesseract_text, languages)
    paddle_score = _ocr_text_quality_score(paddle_text, languages)
    paddle_has_coverage = len(paddle_text) >= len(tesseract_text) * 0.55
    paddle_has_comparable_coverage = len(paddle_text) >= len(tesseract_text) * 0.75
    paddle_has_materially_more_text = len(paddle_text) >= len(tesseract_text) * 1.35
    tesseract_is_garbage = tesseract_score < 0.60 and paddle_score >= 0.70
    if tesseract_is_garbage or (
        paddle_has_coverage
        and (
            paddle_score >= tesseract_score + 0.035
            or (paddle_has_materially_more_text and paddle_score >= tesseract_score - 0.06)
            or (
                has_rtl_language
                and paddle_has_comparable_coverage
                and paddle_score >= tesseract_score - 0.03
            )
        )
    ):
        logger.info(
            "adaptive_pdf_paddle_selected_by_quality",
            page_number=page.number + 1,
            paddle_quality=round(paddle_score, 3),
            tesseract_quality=round(tesseract_score, 3),
            paddle_characters=len(paddle_text),
            tesseract_characters=len(tesseract_text),
        )
        return paddle_elements
    logger.info(
        "adaptive_pdf_tesseract_retained_over_paddle",
        page_number=page.number + 1,
        paddle_quality=round(paddle_score, 3),
        tesseract_quality=round(tesseract_score, 3),
    )
    return tesseract_elements


def _ocr_figure_caption(
    image: Any,
    languages: list[str],
    page_number: int,
    *,
    mode: str = "auto",
    result_metadata: dict[str, Any] | None = None,
) -> str:
    """Recognize sparse figure labels with confidence-aware OCR routing."""

    mode = normalize_image_ocr_mode(mode)
    if result_metadata is not None:
        result_metadata.update({"mode": mode, "engine": "none", "confidence": 0.0})
    if mode == "disabled":
        return ""
    min_confidence = appConfig.get("figure_ocr_min_confidence", 0.75)
    candidates: list[dict[str, Any]] = []

    # PaddleOCR performs text detection before recognition and is generally a
    # better first choice for sparse diagrams.  Keep it isolated in the local
    # worker so the API environment does not inherit Paddle dependencies.
    try:
        from src.rag.ingestion.paddleocr_local import local_paddleocr

        if mode in {"auto", "best-quality", "paddle"} and local_paddleocr.available():
            encoded = io.BytesIO()
            image.convert("RGB").save(encoded, format="PNG")
            lines = local_paddleocr.recognize(encoded.getvalue())
            lines = _sort_ocr_lines_reading_order(lines)
            accepted_lines = [
                item
                for item in lines
                if float(item.get("score", 0.0)) >= min_confidence
                and str(item.get("text") or "").strip()
            ]
            paddle_text = "\n".join(
                str(item["text"]).strip() for item in accepted_lines
            )
            total_weight = sum(
                max(1, len(str(item["text"]))) for item in accepted_lines
            )
            paddle_confidence = (
                sum(
                    float(item["score"]) * max(1, len(str(item["text"])))
                    for item in accepted_lines
                )
                / total_weight
                if total_weight
                else 0.0
            )
            assessment = assess_visual_ocr_text(
                paddle_text,
                confidence=paddle_confidence,
                min_confidence=min_confidence,
            )
            if assessment["accepted"]:
                candidates.append(
                    {
                        "engine": "paddleocr",
                        "text": assessment["text"],
                        "confidence": paddle_confidence,
                        "assessment": assessment,
                    }
                )
    except Exception as exc:
        logger.debug(
            "figure_paddleocr_candidate_failed",
            page_number=page_number,
            error=str(exc),
        )

    # Avoid the slower second OCR pass when Paddle already produced a strong
    # candidate.  Otherwise Tesseract remains a portable fallback/second vote.
    strong_paddle = bool(candidates and candidates[0]["confidence"] >= 0.88)
    should_run_tesseract = mode in {"best-quality", "tesseract"} or (
        mode == "auto" and not strong_paddle
    )
    if should_run_tesseract and _tesseract_ready(languages):
        try:
            import pytesseract
            from pytesseract import Output

            resolved_languages = resolve_ocr_languages(languages)
            has_persian = any(
                lang in resolved_languages for lang in ("fas", "per", "fa")
            )
            processed = _preprocess_for_ocr(image)
            for psm in (11, 6):
                config = f"--psm {psm} --oem 1"
                if has_persian:
                    config += " -c preserve_interword_spaces=1"
                data = pytesseract.image_to_data(
                    processed,
                    lang="+".join(resolved_languages),
                    config=config,
                    output_type=Output.DICT,
                )
                words = []
                confidences = []
                for raw_text, raw_confidence in zip(
                    data.get("text", []),
                    data.get("conf", []),
                    strict=False,
                ):
                    word = str(raw_text or "").strip()
                    try:
                        confidence = float(raw_confidence) / 100.0
                    except (TypeError, ValueError):
                        confidence = -1.0
                    if word and confidence >= min_confidence:
                        words.append(word)
                        confidences.append(confidence)
                candidate_text = " ".join(words)
                mean_confidence = (
                    sum(confidences) / len(confidences) if confidences else 0.0
                )
                assessment = assess_visual_ocr_text(
                    candidate_text,
                    confidence=mean_confidence,
                    min_confidence=min_confidence,
                )
                if assessment["accepted"]:
                    candidates.append(
                        {
                            "engine": f"tesseract-psm-{psm}",
                            "text": assessment["text"],
                            "confidence": mean_confidence,
                            "assessment": assessment,
                        }
                    )
        except Exception as exc:
            logger.debug(
                "figure_tesseract_candidate_failed",
                page_number=page_number,
                error=str(exc),
            )

    if not candidates:
        logger.info("figure_ocr_rejected", page_number=page_number)
        return ""

    best = max(
        candidates,
        key=lambda item: (
            item["confidence"],
            item["assessment"]["alpha_characters"],
            len(item["text"]),
        ),
    )
    logger.info(
        "figure_ocr_selected",
        page_number=page_number,
        engine=best["engine"],
        confidence=round(best["confidence"], 4),
        characters=len(best["text"]),
    )
    if result_metadata is not None:
        result_metadata.update(
            {
                "engine": best["engine"],
                "confidence": round(float(best["confidence"]), 6),
            }
        )
    return best["text"]
