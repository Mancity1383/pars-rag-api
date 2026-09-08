"""PDF table geometry, extraction and cell-level OCR."""

import io
import math
import re
from collections import Counter
from functools import lru_cache
from html import escape
from typing import Any

from unstructured.documents.elements import ElementMetadata, Table

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.office_common import infer_header_row_count
from src.rag.ingestion.pdf_quality import (
    _table_furniture_signature,
    evaluate_text_quality,
    find_high_confidence_table_groups,
)
from src.rag.ingestion.pdf_rendering import _safe_render_matrix
from src.utils.persian_normalizer import normalize_persian_text
from src.utils.text_patterns import (
    ARABIC_PRESENTATION_FORM_PATTERN,
    ARABIC_PRESENTATION_FORM_RUN_PATTERN,
)

logger = get_logger(__name__)

__all__ = [
    "_REVERSED_PARENS_REGEX",
    "_bbox_intersection_ratio",
    "_build_cell_grid",
    "_build_logical_cell_grid",
    "_clean_table_ocr_text",
    "_cluster_positions",
    "_easyocr_best_orientation",
    "_easyocr_candidate_score",
    "_expand_compound_table_rows",
    "_extract_tables",
    "_find_cluster",
    "_find_repeated_margin_table_signatures",
    "_fix_reversed_latin_parens",
    "_get_easyocr_reader",
    "_ocr_table_group_cells",
    "_should_replace_table_cell",
    "_table_cell_needs_ocr",
    "_table_to_text_and_html",
]

_PERSIAN_WORD = r"[\u0621-\u065f\u0670-\u06d3\u06fb-\u06fe\u200c0-9۰-۹٠-٩]+"
_PERSIAN_PHRASE = rf"{_PERSIAN_WORD}(?:\s+{_PERSIAN_WORD})*"
_REVERSED_PARENS_REGEX = re.compile(
    rf"\)(?P<latin>[A-Za-z0-9 .+\-/]{{2,}})\(\s*(?P<persian>{_PERSIAN_PHRASE})"
)


def _expand_compound_table_rows(rows: list[list[Any]]) -> list[list[Any]]:
    """Expand text collapsed across a visually merged table body.

    Some PDFs draw only the outer table border and place all numeric columns
    in one multiline text object.  PyMuPDF then returns one logical row such
    as ``["1 2 3", None, None, "label"]`` even though each line is a real
    record.  Expand only the high-confidence symmetric case where every data
    line has exactly the expected number of values and a matching label line.
    """

    expanded: list[list[Any]] = []
    for raw_row in rows or []:
        row = [None if value is None else str(value) for value in (raw_row or [])]
        column_count = len(row)
        populated = [
            index for index, value in enumerate(row) if value and value.strip()
        ]
        if column_count >= 3 and populated == [0, column_count - 1]:
            value_lines = [line.strip() for line in row[0].splitlines() if line.strip()]
            label_lines = [
                line.strip() for line in row[-1].splitlines() if line.strip()
            ]
            candidate_rows = [
                re.split(r"\s+", value_line) + [label_line]
                for value_line, label_line in zip(
                    value_lines,
                    label_lines,
                    strict=False,
                )
            ]
            if (
                len(value_lines) >= 3
                and len(value_lines) == len(label_lines)
                and all(len(candidate) == column_count for candidate in candidate_rows)
            ):
                expanded.extend(candidate_rows)
                continue
            # Statistical yearbooks often insert a small number of section
            # labels between otherwise aligned year rows. Preserve those as
            # full-width rows and pair only year-bearing labels with values.
            year_token = re.compile(r"(?:1[0-9]{3}|[۱۲][۰-۹]{3}|[١٢][٠-٩]{3})")
            section_labels = [
                label for label in label_lines if not year_token.search(label)
            ]
            if (
                len(value_lines) >= 3
                and len(label_lines) - len(value_lines) == len(section_labels)
                and 1 <= len(section_labels) <= 4
            ):
                aligned_rows: list[list[Any]] = []
                value_index = 0
                valid = True
                for label in label_lines:
                    if not year_token.search(label):
                        aligned_rows.append([label] + [None] * (column_count - 1))
                        continue
                    if value_index >= len(value_lines):
                        valid = False
                        break
                    values = re.split(r"\s+", value_lines[value_index])
                    value_index += 1
                    if len(values) != column_count - 1:
                        valid = False
                        break
                    aligned_rows.append(values + [label])
                if valid and value_index == len(value_lines):
                    expanded.extend(aligned_rows)
                    continue
        expanded.append(row)
    return expanded


def _bbox_intersection_ratio(left: tuple, right: tuple) -> float:
    """Compute symmetric minimum-area intersection ratio between two bounding boxes."""
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    min_area = min(
        max(1.0, (left[2] - left[0]) * (left[3] - left[1])),
        max(1.0, (right[2] - right[0]) * (right[3] - right[1])),
    )
    return intersection / min_area


def _table_to_text_and_html(
    rows: list[list[str]],
    header_row_count: int | None = None,
) -> tuple[str, str]:
    normalized_rows = [
        [normalize_persian_text(cell or "") for cell in row] for row in rows if row
    ]
    text = "\n".join(" | ".join(row) for row in normalized_rows)
    html_rows = []
    header_rows = (
        infer_header_row_count(normalized_rows)
        if header_row_count is None
        else min(max(0, int(header_row_count)), len(normalized_rows))
    )
    for row_index, row in enumerate(normalized_rows):
        tag = "th" if row_index < header_rows else "td"
        html_rows.append(
            "<tr>" + "".join(f"<{tag}>{escape(cell)}</{tag}>" for cell in row) + "</tr>"
        )
    return text, "<table>" + "".join(html_rows) + "</table>"


def _table_cell_needs_ocr(raw_text: str) -> bool:
    normalized = normalize_persian_text(raw_text or "")
    has_persian = bool(re.search(r"[\u0600-\u06ff]", normalized))
    has_presentation_forms = bool(
        ARABIC_PRESENTATION_FORM_PATTERN.search(raw_text or "")
    )
    presentation_tokens = ARABIC_PRESENTATION_FORM_RUN_PATTERN.findall(raw_text or "")
    fragmented_presentation_forms = (
        len(presentation_tokens) >= 3
        and (
            sum(len(token) <= 2 for token in presentation_tokens)
            / len(presentation_tokens)
        )
        >= 0.33
    )
    # Persian script alone is not a defect. OCR only malformed presentation
    # forms or text whose generic quality signals indicate a broken text map.
    if has_persian and fragmented_presentation_forms:
        return True
    quality = evaluate_text_quality(normalized)
    if has_persian and {
        "artificial_character_spacing",
        "fragmented_lines",
        "invalid_or_mojibake_glyphs",
    } & set(quality.get("reasons", [])):
        return True
    if not re.search(r"[A-Za-z]", normalized):
        return False
    latin_tokens = re.findall(r"[A-Za-z]+", normalized)
    latin_characters = sum(len(token) for token in latin_tokens)
    suspicious_short_cell_compound = (
        latin_characters >= 14
        and len(latin_tokens) <= 3
        and max((len(token) for token in latin_tokens), default=0) >= 10
        and "+" not in normalized
    )
    return bool(
        (has_presentation_forms and fragmented_presentation_forms)
        or suspicious_short_cell_compound
        or "suspicious_joined_words" in quality["reasons"]
        or "too_few_word_boundaries" in quality["reasons"]
    )


def _should_replace_table_cell(
    native: str,
    ocr_text: str,
    confidence: float,
) -> bool:
    """Replace native text only when OCR is a credible quality improvement."""
    if not ocr_text:
        return False
    ocr_quality = float(evaluate_text_quality(ocr_text).get("score", 0.0))
    if confidence < appConfig.get(
        "pdf_table_ocr_min_confidence", 0.58
    ) or ocr_quality < appConfig.get("pdf_table_ocr_min_quality", 0.55):
        return False
    if not native:
        return True
    if not _table_cell_needs_ocr(native):
        return False
    native_quality = float(evaluate_text_quality(native).get("score", 0.0))
    tolerance = appConfig.get("pdf_table_ocr_native_tolerance", 0.05)
    return ocr_quality + tolerance >= native_quality


@lru_cache(maxsize=8)
def _get_easyocr_reader(languages: tuple[str, ...], use_gpu: bool) -> Any:
    import easyocr

    language_map = {
        "fas": "fa",
        "per": "fa",
        "fa": "fa",
        "eng": "en",
        "en": "en",
        "ara": "ar",
        "ar": "ar",
        "urd": "ur",
        "ur": "ur",
        "pus": "ps",
        "ps": "ps",
        "kur": "ckb",
        "ckb": "ckb",
        "deu": "de",
        "de": "de",
        "fra": "fr",
        "fr": "fr",
        "spa": "es",
        "es": "es",
        "rus": "ru",
        "ru": "ru",
    }
    mapped = []
    for language in languages:
        code = language_map.get(language.lower(), language.lower())
        if code not in mapped:
            mapped.append(code)
    return easyocr.Reader(
        mapped or ["fa", "en"],
        gpu=use_gpu,
        verbose=False,
    )


def _fix_reversed_latin_parens(text: str) -> str:
    """Fix PyMuPDF reversed Latin parentheses in Persian/Arabic strings generally."""
    if not text or ")" not in text or "(" not in text:
        return text

    def _repl(match: re.Match) -> str:
        return f"{match.group('persian').strip()} ({match.group('latin').strip()})"

    return _REVERSED_PARENS_REGEX.sub(_repl, text)


def _clean_table_ocr_text(text: str) -> str:
    normalized = normalize_persian_text(text)
    return _fix_reversed_latin_parens(normalized)


def _cluster_positions(positions: list[float], tolerance: float = 5.0) -> list[float]:
    """Group close spatial coordinates into distinct row/column cluster centers."""
    if not positions:
        return []
    clusters = [positions[0]]
    for pos in positions[1:]:
        if pos - clusters[-1] > tolerance:
            clusters.append(pos)
    return clusters


def _find_cluster(value: float, clusters: list[float]) -> int:
    """Find index of closest cluster center."""
    if not clusters:
        return 0
    return min(range(len(clusters)), key=lambda i: abs(clusters[i] - value))


def _build_cell_grid(cells: list) -> dict[tuple[int, int], Any]:
    """Map cells to (row_idx, col_idx) based on spatial coordinate clustering."""
    if not cells:
        return {}

    valid_cells = [c for c in cells if c]
    if not valid_cells:
        return {}

    y_positions = sorted({round(float(c[1]), 1) for c in valid_cells})
    y_clusters = _cluster_positions(y_positions, tolerance=5.0)

    x_positions = sorted({round(float(c[0]), 1) for c in valid_cells})
    x_clusters = _cluster_positions(x_positions, tolerance=5.0)

    grid: dict[tuple[int, int], Any] = {}
    for cell in valid_cells:
        row_idx = _find_cluster(float(cell[1]), y_clusters)
        col_idx = _find_cluster(float(cell[0]), x_clusters)
        if (row_idx, col_idx) not in grid:
            grid[(row_idx, col_idx)] = cell

    return grid


def _build_logical_cell_grid(
    table: Any,
    *,
    row_count: int,
    column_count: int,
) -> dict[tuple[int, int], Any]:
    """Map OCR boxes to the same logical indexes returned by ``extract``.

    Current PyMuPDF versions expose ``Table.rows[*].cells`` with ``None``
    placeholders for merged/spanning positions.  That representation is the
    only reliable index bridge to ``Table.extract()``.  Coordinate clustering
    remains a compatibility fallback for older table objects.
    """
    logical_rows = list(getattr(table, "rows", None) or [])
    if len(logical_rows) == row_count:
        grid: dict[tuple[int, int], Any] = {}
        shape_matches = True
        for row_index, logical_row in enumerate(logical_rows):
            row_cells = list(getattr(logical_row, "cells", None) or [])
            if len(row_cells) != column_count:
                shape_matches = False
                break
            for column_index, bbox in enumerate(row_cells):
                if bbox is not None:
                    grid[(row_index, column_index)] = bbox
        if shape_matches:
            return grid

    logger.debug(
        "pdf_table_logical_cell_grid_unavailable_using_spatial_fallback",
        extracted_rows=row_count,
        extracted_columns=column_count,
        logical_rows=len(logical_rows),
    )
    return _build_cell_grid(list(getattr(table, "cells", None) or []))


def _ocr_table_group_cells(
    page: Any, table_group: dict, languages: list[str]
) -> list[list[str]] | None:
    """OCR individual cells using logical table indexes when available."""
    import torch
    from PIL import Image

    use_gpu = appConfig["pdf_table_ocr_device"] == "cuda" and torch.cuda.is_available()
    reader = _get_easyocr_reader(tuple(languages), use_gpu)
    output_rows = []

    for table in table_group.get("tables", []):
        native_rows = table.extract() or []
        row_count = len(native_rows)
        column_count = max((len(row) for row in native_rows if row), default=0)
        if not row_count or not column_count:
            logger.warning(
                "pdf_table_fragment_empty_during_cell_ocr",
                page_number=page.number + 1,
            )
            continue

        cell_grid = _build_logical_cell_grid(
            table,
            row_count=row_count,
            column_count=column_count,
        )
        render_matrix = _safe_render_matrix(
            page,
            appConfig["pdf_table_ocr_dpi"],
        )

        for row_index, native_row in enumerate(native_rows):
            output_row = []
            for column_index in range(column_count):
                raw_native = (
                    native_row[column_index] if column_index < len(native_row) else ""
                )
                native = normalize_persian_text(raw_native or "")

                cell_bbox = cell_grid.get((row_index, column_index))
                ocr_text = ""
                confidence = 0.0

                if cell_bbox and _table_cell_needs_ocr(raw_native):
                    try:
                        pixmap = page.get_pixmap(
                            matrix=render_matrix,
                            alpha=False,
                            clip=cell_bbox,
                        )
                        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
                        ocr_text, angle, confidence = _easyocr_best_orientation(
                            reader,
                            image,
                            allow_rotation=appConfig["pdf_table_auto_rotate"],
                        )
                        if angle:
                            logger.info(
                                "pdf_table_cell_auto_rotated",
                                page_number=page.number + 1,
                                angle=angle,
                                confidence=round(confidence, 3),
                            )
                    except Exception as exc:
                        logger.warning(
                            "pdf_cell_ocr_single_failed",
                            page_number=page.number + 1,
                            error=str(exc),
                        )

                output_row.append(
                    ocr_text
                    if _should_replace_table_cell(native, ocr_text, confidence)
                    else native
                )
            output_rows.append(output_row)

    return output_rows or None


def _easyocr_candidate_score(text: str, confidence: float) -> float:
    """Score cell OCR with confidence dominant and bounded coverage reward."""
    if not text:
        return 0.0
    quality = float(evaluate_text_quality(text).get("score", 0.0))
    quality_penalty = (1.0 - quality) * 0.12
    # Length is only a weak tie-breaker. A noisy paragraph must never beat a
    # concise cell solely because it contains more characters.
    coverage_bonus = min(0.035, math.log1p(len(text)) / 140.0)
    return confidence - quality_penalty + coverage_bonus


def _easyocr_best_orientation(
    reader: Any,
    image: Any,
    *,
    allow_rotation: bool,
) -> tuple[str, int, float]:
    """Select table-cell orientation by OCR confidence, as in DeepDoc."""
    import numpy as np

    angles = (0, 90, 180, 270) if allow_rotation else (0,)
    best = ("", 0, 0.0)
    for angle in angles:
        candidate = image if angle == 0 else image.rotate(angle, expand=True)
        results = reader.readtext(
            np.asarray(candidate),
            detail=1,
            paragraph=False,
        )
        texts = []
        confidences = []
        for result in results or []:
            if len(result) < 2:
                continue
            text = str(result[1]).strip()
            if text:
                texts.append(text)
                try:
                    confidences.append(float(result[2]))
                except (IndexError, TypeError, ValueError):
                    pass
        combined = _clean_table_ocr_text(" ".join(texts))
        confidence = (
            sum(confidences) / len(confidences)
            if confidences
            else (0.25 if combined else 0.0)
        )
        score = _easyocr_candidate_score(combined, confidence)
        best_score = _easyocr_candidate_score(best[0], best[2])
        if score > best_score:
            best = (combined, angle, confidence)
        # A clear upright reading does not justify three extra OCR passes.
        upright_quality = float(evaluate_text_quality(combined).get("score", 0.0))
        if (
            angle == 0
            and confidence >= 0.82
            and upright_quality >= 0.80
            and len(combined) >= 2
        ):
            break
    return best


def _extract_tables(
    page: Any,
    languages: list[str],
    ignored_table_signatures: set[str] | None = None,
) -> tuple[list[Table], list[tuple]]:
    elements = []
    bboxes = []
    for table_group in find_high_confidence_table_groups(page):
        signature = _table_furniture_signature(page, table_group)
        if signature and signature in (ignored_table_signatures or set()):
            continue
        rows = table_group["rows"]
        if appConfig["pdf_table_cell_ocr_enabled"] and any(
            _table_cell_needs_ocr(cell or "") for row in rows for cell in (row or [])
        ):
            try:
                ocr_rows = _ocr_table_group_cells(page, table_group, languages)
                if ocr_rows:
                    rows = ocr_rows
                    logger.info(
                        "pdf_table_cells_repaired_by_easyocr",
                        page_number=page.number + 1,
                        rows=len(rows),
                    )
            except Exception as exc:
                logger.warning(
                    "pdf_table_cell_ocr_failed_using_native",
                    page_number=page.number + 1,
                    error=str(exc),
                )

        explicit_header_rows = int(table_group.get("header_row_count", 0) or 0)
        rows = _expand_compound_table_rows(rows)
        text, html = _table_to_text_and_html(
            rows,
            header_row_count=(explicit_header_rows or None),
        )
        if not text:
            continue
        bbox_tuple = tuple(table_group["bbox"])
        metadata = ElementMetadata(page_number=page.number + 1, text_as_html=html)
        metadata.bbox = bbox_tuple
        metadata.table_header_row_count = (
            explicit_header_rows or infer_header_row_count(rows)
        )
        table_el = Table(text=text, metadata=metadata)
        elements.append(table_el)
        bboxes.append(bbox_tuple)
    return elements, bboxes


def _find_repeated_margin_table_signatures(document: Any) -> set[str]:
    signatures = Counter()
    for page in document:
        for group in find_high_confidence_table_groups(page):
            signature = _table_furniture_signature(page, group)
            if signature:
                signatures[signature] += 1
    return {signature for signature, count in signatures.items() if count >= 3}
