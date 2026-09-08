"""Validation and inter-annotator agreement for PDF parsing gold data."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from src.utils.persian_normalizer import normalize_persian_text

STATUSES = {"unannotated", "in_progress", "complete", "adjudicated"}
LANGUAGES = {"persian", "english", "mixed", "other", "unknown"}
ACQUISITIONS = {"native", "scan", "hybrid", "unknown"}
LEGIBILITY = {"clear", "partially_degraded", "severely_degraded", "unknown"}
BLOCK_TYPES = {
    "title",
    "heading",
    "paragraph",
    "list_item",
    "form_label",
    "form_value",
    "caption",
    "header",
    "footer",
    "footnote",
    "other",
}
LAYOUT_FLAGS = {
    "single_column",
    "multi_column",
    "table_heavy",
    "form",
    "figure_or_chart",
    "mixed_rtl_ltr",
    "landscape",
    "rotated_or_skewed",
    "handwritten",
}


class AnnotationValidationError(ValueError):
    """Raised when annotation content violates the locked schema contract."""


def _parse_int(value: Any, path: str, errors: list[str], default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        errors.append(f"{path} must be an integer")
        return default


def _normalized_text(value: str) -> str:
    text = normalize_persian_text(str(value or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()


def _edit_distance(left: str, right: str) -> int:
    try:
        from rapidfuzz.distance import Levenshtein

        return int(Levenshtein.distance(left, right))
    except ImportError:
        if len(left) < len(right):
            left, right = right, left
        previous = list(range(len(right) + 1))
        for left_index, left_char in enumerate(left, start=1):
            current = [left_index]
            for right_index, right_char in enumerate(right, start=1):
                current.append(
                    min(
                        current[-1] + 1,
                        previous[right_index] + 1,
                        previous[right_index - 1] + (left_char != right_char),
                    )
                )
            previous = current
        return previous[-1]


def normalized_edit_disagreement(left: str, right: str) -> float:
    """Symmetric normalized character disagreement after frozen normalization."""
    left_normalized = _normalized_text(left)
    right_normalized = _normalized_text(right)
    denominator = max(1, len(left_normalized), len(right_normalized))
    return _edit_distance(left_normalized, right_normalized) / denominator


def _validate_bbox(value: Any, path: str, errors: list[str]) -> None:
    if not isinstance(value, list) or len(value) != 4:
        errors.append(f"{path} must be [x0,y0,x1,y1]")
        return
    try:
        x0, y0, x1, y1 = (float(item) for item in value)
    except (TypeError, ValueError):
        errors.append(f"{path} contains a non-numeric coordinate")
        return
    if not all(0.0 <= item <= 1.0 for item in (x0, y0, x1, y1)):
        errors.append(f"{path} must use normalized 0-1 coordinates")
    if x0 >= x1 or y0 >= y1:
        errors.append(f"{path} must have positive width and height")


def validate_annotation_row(
    row: dict[str, Any],
    *,
    require_complete: bool = False,
) -> None:
    """Validate one annotation row and fail with all discovered violations."""
    errors = []
    annotation_id = str(row.get("annotation_id") or "").strip()
    if not annotation_id:
        errors.append("annotation_id is required")
    if _parse_int(row.get("source_page_number"), "source_page_number", errors) < 1:
        errors.append("source_page_number must be positive")

    gold = row.get("gold")
    if not isinstance(gold, dict):
        raise AnnotationValidationError(
            f"{annotation_id or '<unknown>'}: gold is required"
        )
    status = str(gold.get("status") or "")
    if status not in STATUSES:
        errors.append(f"gold.status must be one of {sorted(STATUSES)}")
    if require_complete and status not in {"complete", "adjudicated"}:
        errors.append("gold.status is not complete")

    attributes = gold.get("page_attributes") or {}
    if attributes.get("language") not in LANGUAGES:
        errors.append("gold.page_attributes.language is invalid")
    if attributes.get("acquisition") not in ACQUISITIONS:
        errors.append("gold.page_attributes.acquisition is invalid")
    if attributes.get("legibility") not in LEGIBILITY:
        errors.append("gold.page_attributes.legibility is invalid")
    layout = attributes.get("layout")
    if not isinstance(layout, list) or any(
        value not in LAYOUT_FLAGS for value in layout
    ):
        errors.append("gold.page_attributes.layout contains an invalid flag")

    blocks = gold.get("text_blocks")
    if not isinstance(blocks, list):
        errors.append("gold.text_blocks must be a list")
        blocks = []
    block_ids = []
    for index, block in enumerate(blocks):
        block_path = f"gold.text_blocks[{index}]"
        if not isinstance(block, dict):
            errors.append(f"{block_path} must be an object")
            continue
        block_id = str(block.get("block_id") or "").strip()
        block_ids.append(block_id)
        if not block_id:
            errors.append(f"{block_path}.block_id is required")
        if block.get("type") not in BLOCK_TYPES:
            errors.append(f"{block_path}.type is invalid")
        _validate_bbox(block.get("bbox"), f"{block_path}.bbox", errors)
        if not isinstance(block.get("text"), str):
            errors.append(f"{block_path}.text must be a string")
    duplicates = [value for value, count in Counter(block_ids).items() if count > 1]
    if duplicates:
        errors.append(f"duplicate block IDs: {sorted(duplicates)}")

    reading_order = gold.get("reading_order")
    if not isinstance(reading_order, list):
        errors.append("gold.reading_order must be a list")
        reading_order = []
    if len(reading_order) != len(set(reading_order)):
        errors.append("gold.reading_order contains duplicate block IDs")
    if set(reading_order) - set(block_ids):
        errors.append("gold.reading_order references an unknown block ID")
    if status in {"complete", "adjudicated"} and set(reading_order) != set(block_ids):
        errors.append("complete annotations must order every text block exactly once")

    tables = gold.get("tables")
    if not isinstance(tables, list):
        errors.append("gold.tables must be a list")
        tables = []
    table_ids = []
    for index, table in enumerate(tables):
        table_path = f"gold.tables[{index}]"
        if not isinstance(table, dict):
            errors.append(f"{table_path} must be an object")
            continue
        table_id = str(table.get("table_id") or "").strip()
        table_ids.append(table_id)
        if not table_id:
            errors.append(f"{table_path}.table_id is required")
        _validate_bbox(table.get("bbox"), f"{table_path}.bbox", errors)
        rows = _parse_int(table.get("row_count"), f"{table_path}.row_count", errors)
        columns = _parse_int(
            table.get("column_count"), f"{table_path}.column_count", errors
        )
        if rows < 1 or columns < 1:
            errors.append(f"{table_path} row_count/column_count must be positive")
        seen_cells = set()
        cells = table.get("cells")
        if not isinstance(cells, list):
            errors.append(f"{table_path}.cells must be a list")
            cells = []
        for cell_index, cell in enumerate(cells):
            cell_path = f"{table_path}.cells[{cell_index}]"
            if not isinstance(cell, dict):
                errors.append(f"{cell_path} must be an object")
                continue
            row_index = _parse_int(
                cell.get("row"), f"{cell_path}.row", errors, default=-1
            )
            column_index = _parse_int(
                cell.get("column"), f"{cell_path}.column", errors, default=-1
            )
            row_span = _parse_int(
                cell.get("row_span", 1), f"{cell_path}.row_span", errors
            )
            column_span = _parse_int(
                cell.get("column_span", 1), f"{cell_path}.column_span", errors
            )
            if not (0 <= row_index < rows and 0 <= column_index < columns):
                errors.append(f"{cell_path} anchor is outside the table grid")
            if row_span < 1 or column_span < 1:
                errors.append(f"{cell_path} spans must be positive")
            if row_index + row_span > rows or column_index + column_span > columns:
                errors.append(f"{cell_path} span exceeds the table grid")
            if (row_index, column_index) in seen_cells:
                errors.append(f"{table_path} repeats a cell anchor")
            seen_cells.add((row_index, column_index))
            if not isinstance(cell.get("text"), str):
                errors.append(f"{cell_path}.text must be a string")
    if len(table_ids) != len(set(table_ids)):
        errors.append("duplicate table IDs")

    figures = gold.get("figures")
    if not isinstance(figures, list):
        errors.append("gold.figures must be a list")
        figures = []
    figure_ids = []
    for index, figure in enumerate(figures):
        figure_path = f"gold.figures[{index}]"
        if not isinstance(figure, dict):
            errors.append(f"{figure_path} must be an object")
            continue
        figure_id = str(figure.get("figure_id") or "").strip()
        figure_ids.append(figure_id)
        if not figure_id:
            errors.append(f"{figure_path}.figure_id is required")
        _validate_bbox(figure.get("bbox"), f"{figure_path}.bbox", errors)
        if not isinstance(figure.get("caption"), str):
            errors.append(f"{figure_path}.caption must be a string")
    if len(figure_ids) != len(set(figure_ids)):
        errors.append("duplicate figure IDs")

    flags = gold.get("quality_flags")
    if not isinstance(flags, list) or any(
        not isinstance(value, str) for value in flags
    ):
        errors.append("gold.quality_flags must be a list of strings")
    if status in {"complete", "adjudicated"}:
        blank_page = "blank_page" in (flags or [])
        if not blank_page and not str(gold.get("reference_text") or "").strip():
            errors.append("complete non-blank pages need gold.reference_text")
        if not blank_page and not blocks:
            errors.append("complete non-blank pages need at least one text block")
        if any(
            attributes.get(field) == "unknown"
            for field in ("language", "acquisition", "legibility")
        ):
            errors.append("complete annotations cannot keep unknown page attributes")
        provenance = row.get("annotation_provenance") or {}
        if not str(provenance.get("annotator_id") or "").strip():
            errors.append(
                "complete annotations need annotation_provenance.annotator_id"
            )
        if not str(provenance.get("completed_at") or "").strip():
            errors.append(
                "complete annotations need annotation_provenance.completed_at"
            )

    if errors:
        raise AnnotationValidationError(
            f"{annotation_id or '<unknown>'}: " + "; ".join(errors)
        )


def validate_image_hashes(rows: Iterable[dict[str, Any]], annotation_dir: Path) -> None:
    """Require every rendered page image to exist and match its immutable hash."""
    import hashlib

    errors = []
    for row in rows:
        image = row.get("page_image") or {}
        image_path = (annotation_dir / str(image.get("file") or "")).resolve()
        if not image_path.is_file():
            errors.append(f"{row.get('annotation_id')}: image missing: {image_path}")
            continue
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if digest != image.get("sha256"):
            errors.append(f"{row.get('annotation_id')}: image SHA-256 mismatch")
    if errors:
        raise AnnotationValidationError("; ".join(errors))


def bbox_iou(left: list[float], right: list[float]) -> float:
    x0 = max(float(left[0]), float(right[0]))
    y0 = max(float(left[1]), float(right[1]))
    x1 = min(float(left[2]), float(right[2]))
    y1 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    left_area = max(0.0, float(left[2]) - float(left[0])) * max(
        0.0, float(left[3]) - float(left[1])
    )
    right_area = max(0.0, float(right[2]) - float(right[0])) * max(
        0.0, float(right[3]) - float(right[1])
    )
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def _match_regions(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    *,
    threshold: float,
) -> list[tuple[int, int, float]]:
    candidates = sorted(
        (
            (bbox_iou(left_item["bbox"], right_item["bbox"]), left_index, right_index)
            for left_index, left_item in enumerate(left)
            for right_index, right_item in enumerate(right)
        ),
        reverse=True,
    )
    used_left = set()
    used_right = set()
    matches = []
    for iou, left_index, right_index in candidates:
        if iou < threshold:
            break
        if left_index in used_left or right_index in used_right:
            continue
        used_left.add(left_index)
        used_right.add(right_index)
        matches.append((left_index, right_index, iou))
    return matches


def _f1(matches: int, left_count: int, right_count: int) -> float:
    if left_count == 0 and right_count == 0:
        return 1.0
    precision = matches / right_count if right_count else 0.0
    recall = matches / left_count if left_count else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _reading_order_agreement(
    left_blocks: list[dict[str, Any]],
    right_blocks: list[dict[str, Any]],
    left_order: list[str],
    right_order: list[str],
    matches: list[tuple[int, int, float]],
) -> float:
    right_to_left = {
        right_blocks[right_index]["block_id"]: left_blocks[left_index]["block_id"]
        for left_index, right_index, _iou in matches
    }
    common = set(right_to_left.values())
    left_sequence = [block_id for block_id in left_order if block_id in common]
    right_sequence = [
        right_to_left[block_id] for block_id in right_order if block_id in right_to_left
    ]
    if len(left_sequence) < 2 or set(left_sequence) != set(right_sequence):
        return 1.0 if left_sequence == right_sequence else 0.0
    left_position = {value: index for index, value in enumerate(left_sequence)}
    right_position = {value: index for index, value in enumerate(right_sequence)}
    pairs = 0
    concordant = 0
    for first_index, first in enumerate(left_sequence):
        for second in left_sequence[first_index + 1 :]:
            pairs += 1
            if (left_position[first] - left_position[second]) * (
                right_position[first] - right_position[second]
            ) > 0:
                concordant += 1
    return concordant / pairs if pairs else 1.0


def compare_annotation_pair(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute page-level agreement without treating either annotator as gold."""
    if left.get("annotation_id") != right.get("annotation_id"):
        raise ValueError("Cannot compare different annotation IDs")
    left_gold = left["gold"]
    right_gold = right["gold"]
    left_blocks = left_gold.get("text_blocks") or []
    right_blocks = right_gold.get("text_blocks") or []
    block_matches = _match_regions(left_blocks, right_blocks, threshold=iou_threshold)
    type_matches = sum(
        left_blocks[left_index].get("type") == right_blocks[right_index].get("type")
        for left_index, right_index, _iou in block_matches
    )
    text_matches = sum(
        _normalized_text(left_blocks[left_index].get("text", ""))
        == _normalized_text(right_blocks[right_index].get("text", ""))
        for left_index, right_index, _iou in block_matches
    )

    left_tables = left_gold.get("tables") or []
    right_tables = right_gold.get("tables") or []
    table_matches = _match_regions(left_tables, right_tables, threshold=iou_threshold)
    table_layout_exact = []
    cell_agreements = []
    for left_index, right_index, _iou in table_matches:
        left_table = left_tables[left_index]
        right_table = right_tables[right_index]
        table_layout_exact.append(
            left_table.get("row_count") == right_table.get("row_count")
            and left_table.get("column_count") == right_table.get("column_count")
        )
        left_cells = {
            (cell.get("row"), cell.get("column")): _normalized_text(
                cell.get("text", "")
            )
            for cell in left_table.get("cells") or []
        }
        right_cells = {
            (cell.get("row"), cell.get("column")): _normalized_text(
                cell.get("text", "")
            )
            for cell in right_table.get("cells") or []
        }
        cell_keys = set(left_cells) | set(right_cells)
        cell_agreements.extend(
            left_cells.get(key) == right_cells.get(key) for key in cell_keys
        )

    left_attributes = left_gold.get("page_attributes") or {}
    right_attributes = right_gold.get("page_attributes") or {}
    attribute_fields = ("language", "acquisition", "legibility")
    scalar_attribute_agreement = {
        field: left_attributes.get(field) == right_attributes.get(field)
        for field in attribute_fields
    }
    scalar_attribute_agreement["layout"] = set(
        left_attributes.get("layout") or []
    ) == set(right_attributes.get("layout") or [])

    return {
        "annotation_id": left["annotation_id"],
        "text_edit_disagreement": round(
            normalized_edit_disagreement(
                left_gold.get("reference_text", ""),
                right_gold.get("reference_text", ""),
            ),
            6,
        ),
        "block_detection_f1": round(
            _f1(len(block_matches), len(left_blocks), len(right_blocks)), 6
        ),
        "block_type_agreement": round(
            type_matches / len(block_matches) if block_matches else 1.0, 6
        ),
        "matched_block_text_exact": round(
            text_matches / len(block_matches) if block_matches else 1.0, 6
        ),
        "reading_order_pair_agreement": round(
            _reading_order_agreement(
                left_blocks,
                right_blocks,
                left_gold.get("reading_order") or [],
                right_gold.get("reading_order") or [],
                block_matches,
            ),
            6,
        ),
        "table_detection_f1": round(
            _f1(len(table_matches), len(left_tables), len(right_tables)), 6
        ),
        "table_layout_exact": round(
            sum(table_layout_exact) / len(table_layout_exact)
            if table_layout_exact
            else 1.0,
            6,
        ),
        "table_cell_text_exact": round(
            sum(cell_agreements) / len(cell_agreements) if cell_agreements else 1.0,
            6,
        ),
        "attribute_agreement": scalar_attribute_agreement,
    }


def adjudication_reasons(
    metrics: dict[str, Any],
    *,
    max_text_disagreement: float = 0.02,
    min_block_f1: float = 0.9,
    min_reading_order: float = 0.95,
) -> list[str]:
    reasons = []
    if metrics["text_edit_disagreement"] > max_text_disagreement:
        reasons.append("text_disagreement")
    if metrics["block_detection_f1"] < min_block_f1:
        reasons.append("block_detection_disagreement")
    if metrics["block_type_agreement"] < 0.95:
        reasons.append("block_type_disagreement")
    if metrics["reading_order_pair_agreement"] < min_reading_order:
        reasons.append("reading_order_disagreement")
    if metrics["table_detection_f1"] < 0.9 or metrics["table_layout_exact"] < 1.0:
        reasons.append("table_structure_disagreement")
    if metrics["table_cell_text_exact"] < 0.98:
        reasons.append("table_cell_disagreement")
    if not all(metrics["attribute_agreement"].values()):
        reasons.append("page_attribute_disagreement")
    return reasons


__all__ = [
    "AnnotationValidationError",
    "adjudication_reasons",
    "bbox_iou",
    "compare_annotation_pair",
    "normalized_edit_disagreement",
    "validate_annotation_row",
    "validate_image_hashes",
]
