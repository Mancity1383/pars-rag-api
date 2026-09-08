"""Shared structure-preserving helpers for Office document backends.

Adapted from Apache-2.0 RAGFlow DeepDoc parser ideas, with language-neutral
table serialization and the application's canonical Unstructured elements.
"""

import base64
import hashlib
import html
import io
import json
import os
import re
from typing import Any, Iterable

from PIL import Image as PILImage
from unstructured.documents.elements import ElementMetadata, Image, Table

from src.config.index import appConfig
from src.utils.persian_normalizer import normalize_document_text

MISSING_CELL_MARKER = "[MISSING]"


def _cell_kind(value: str) -> str:
    """Return a coarse, language-neutral type for header inference."""
    value = value.strip()
    if not value:
        return "empty"
    normalized = value.translate(
        str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
    )
    if re.fullmatch(r"[+\-]?[0-9][0-9.,%٪/:+\-]*", normalized):
        return "number"
    if re.fullmatch(
        r"(?:true|false|yes|no|بله|خیر|درست|نادرست)",
        normalized,
        flags=re.IGNORECASE,
    ):
        return "boolean"
    return "text"


def _collapsed_header_labels(
    rows: list[list[str]],
    header_row_count: int,
) -> list[str]:
    """Collapse one or more physical header rows without losing hierarchy."""
    if header_row_count <= 0:
        return []
    header_rows = rows[:header_row_count]
    width = max((len(row) for row in header_rows), default=0)
    labels = []
    for column in range(width):
        levels = []
        for row in header_rows:
            value = row[column].strip() if column < len(row) else ""
            if value and value not in levels:
                levels.append(value)
        labels.append(" / ".join(levels))
    return labels


def infer_header_row_count(
    rows: list[list[str]],
    *,
    max_header_rows: int = 3,
) -> int:
    """Conservatively infer a header prefix without domain column names.

    A header is accepted only when its column/type pattern differs materially
    from several following records. Ambiguous all-text/headerless data remains
    data and receives synthetic ``Column N`` labels instead of losing row 1.
    """
    rows = rectangular_rows(rows)
    if len(rows) < 2:
        return 0
    width = len(rows[0])
    if width < 2:
        return 0

    maximum = min(max_header_rows, len(rows) - 1)
    for count in range(1, maximum + 1):
        header_rows = rows[:count]
        body = [row for row in rows[count : count + 8] if any(row)]
        if not body:
            continue
        labels = _collapsed_header_labels(rows, count)
        populated_labels = [label for label in labels if label]
        if len(populated_labels) < max(2, width // 2):
            continue
        if len(set(populated_labels)) / len(populated_labels) < 0.75:
            continue

        comparable = [row for row in body if len(row) == width]
        if len(comparable) < min(2, len(body)):
            continue
        transitions = 0
        comparable_columns = 0
        for column, label in enumerate(labels):
            if not label:
                continue
            body_kinds = [
                _cell_kind(row[column])
                for row in comparable
                if column < len(row) and row[column]
            ]
            if not body_kinds:
                continue
            comparable_columns += 1
            dominant = max(set(body_kinds), key=body_kinds.count)
            if _cell_kind(label) == "text" and dominant in {"number", "boolean"}:
                transitions += 1

        header_numeric = sum(
            _cell_kind(cell) == "number" for row in header_rows for cell in row if cell
        ) / max(1, sum(bool(cell) for row in header_rows for cell in row))
        body_numeric = sum(
            _cell_kind(cell) == "number" for row in comparable for cell in row if cell
        ) / max(1, sum(bool(cell) for row in comparable for cell in row))
        transition_ratio = transitions / max(1, comparable_columns)
        score = transition_ratio * 0.7 + max(0.0, body_numeric - header_numeric) * 0.3
        # Prefer the shortest supported header prefix. Allowing later rows to
        # increase the score can silently absorb the first data record into a
        # multi-row header.
        if score >= 0.20:
            return count

    return 0


def split_table_rows(
    rows: list[list[str]],
    *,
    header_row_count: int | None,
) -> tuple[list[str], list[list[str]], int]:
    """Return stable headers and body while preserving headerless row 1."""
    rows = rectangular_rows(rows)
    if not rows:
        return [], [], 0
    resolved = (
        infer_header_row_count(rows)
        if header_row_count is None
        else min(max(0, int(header_row_count)), len(rows))
    )
    if resolved:
        headers = _collapsed_header_labels(rows, resolved)
        body = rows[resolved:]
    else:
        headers = ["" for _ in range(len(rows[0]))]
        body = rows
    return _stable_header_labels(headers, len(headers)), body, resolved


def clean_cell(value) -> str:
    if value is None:
        return ""
    return normalize_document_text(str(value).replace("\x00", " ").strip())


def rectangular_rows(rows: Iterable[Iterable]) -> list[list[str]]:
    cleaned = [[clean_cell(cell) for cell in row] for row in rows]
    while cleaned and not any(cleaned[-1]):
        cleaned.pop()
    if not cleaned:
        return []
    width = min(
        appConfig["office_max_columns"],
        max((len(row) for row in cleaned), default=0),
    )
    cleaned = [(row[:width] + [""] * width)[:width] for row in cleaned]
    while width and not any(row[width - 1] for row in cleaned):
        width -= 1
    return [row[:width] for row in cleaned] if width else []


def _stable_header_labels(headers: list[str], width: int) -> list[str]:
    """Return non-empty, unique labels without assuming a domain schema."""
    labels = []
    occurrences: dict[str, int] = {}
    for index in range(width):
        raw_label = headers[index].strip() if index < len(headers) else ""
        base_label = raw_label or f"Column {index + 1}"
        occurrences[base_label] = occurrences.get(base_label, 0) + 1
        occurrence = occurrences[base_label]
        labels.append(
            base_label if occurrence == 1 else f"{base_label} [column {index + 1}]"
        )
    return labels


def serialize_table_rows(
    rows: list[list[str]],
    *,
    page_name: str,
    row_number_start: int = 2,
    header_row_count: int | None = 1,
) -> str:
    """
    Serialize records with explicit row boundaries and missing values.

    The representation is intentionally language- and schema-neutral. It
    preserves every column so retrieval and the answer model cannot silently
    borrow a value from an adjacent record.
    """
    rows = rectangular_rows(rows)
    if not rows:
        return ""
    labels, body, _ = split_table_rows(
        rows,
        header_row_count=header_row_count,
    )
    text_lines = [f"[TABLE: {page_name}]"]
    if not body:
        text_lines.append(
            "[HEADER] "
            + "; ".join(
                f"{label}: {value or MISSING_CELL_MARKER}"
                for label, value in zip(labels, labels, strict=True)
            )
        )
        return "\n".join(text_lines)

    for offset, row in enumerate(body):
        fields = [
            f"{label}: {value or MISSING_CELL_MARKER}"
            for label, value in zip(labels, row, strict=True)
        ]
        text_lines.append(f"[ROW {row_number_start + offset}] " + "; ".join(fields))
    return "\n".join(text_lines)


def rows_to_table_element(
    rows: list[list[str]],
    *,
    filename: str,
    page_number: int,
    page_name: str,
    table_id: str,
    row_number_start: int = 2,
    header_row_count: int | None = 1,
    number_formats: list[list[str]] | None = None,
    raw_values: list[list[Any]] | None = None,
) -> Table | None:
    rows = rectangular_rows(rows)
    if not rows:
        return None
    labels, body, resolved_header_rows = split_table_rows(
        rows,
        header_row_count=header_row_count,
    )
    format_rows = number_formats or []
    body_formats = format_rows[resolved_header_rows:] if format_rows else []
    raw_rows = raw_values or []
    body_raw_values = raw_rows[resolved_header_rows:] if raw_rows else []
    serialized_text = serialize_table_rows(
        rows,
        page_name=page_name,
        row_number_start=row_number_start,
        header_row_count=header_row_count,
    )

    html_rows = []
    display_rows = ([labels] if resolved_header_rows else []) + body
    for row_index, row in enumerate(display_rows):
        tag = "th" if resolved_header_rows and row_index == 0 else "td"
        html_rows.append(
            "<tr>"
            + "".join(f"<{tag}>{html.escape(value)}</{tag}>" for value in row)
            + "</tr>"
        )
    table_html = (
        f"<table><caption>{html.escape(page_name)}</caption>"
        + "".join(html_rows)
        + "</table>"
    )
    metadata = ElementMetadata(
        filename=os.path.basename(filename),
        page_number=page_number,
        page_name=page_name,
        text_as_html=table_html,
    )
    # Older Unstructured releases reject unknown constructor keywords but
    # preserve dynamically attached metadata attributes during serialization.
    metadata.table_id = table_id
    metadata.table_extraction_method = "native-office"
    metadata.table_header_row_count = resolved_header_rows
    metadata.table_row_start = row_number_start if body else 1
    metadata.table_row_end = row_number_start + len(body) - 1 if body else 1
    # Keep a lossless, parser-neutral relational payload alongside the display
    # representations.  The ingestion pipeline consumes this metadata before
    # chunking and stores it in Oracle for exact lookup and aggregation.
    metadata.relational_headers_json = json.dumps(
        labels,
        ensure_ascii=False,
    )
    metadata.relational_rows_json = json.dumps(
        [
            {
                "row_number": row_number_start + offset,
                "values": row,
                "raw_values": (
                    (list(body_raw_values[offset])[: len(labels)] + [""] * len(labels))[
                        : len(labels)
                    ]
                    if offset < len(body_raw_values)
                    else list(row)
                ),
                "number_formats": (
                    (list(body_formats[offset])[: len(labels)] + [""] * len(labels))[
                        : len(labels)
                    ]
                    if offset < len(body_formats)
                    else [""] * len(labels)
                ),
            }
            for offset, row in enumerate(body)
        ],
        ensure_ascii=False,
        default=str,
    )
    return Table(text=serialized_text, metadata=metadata)


def image_bytes_to_element(
    payload: bytes,
    *,
    filename: str,
    page_number: int,
    page_name: str,
    description: str,
    seen: set[str],
) -> Image | None:
    if not payload:
        return None
    max_bytes = appConfig.get("docling_max_image_bytes", 5_000_000)
    if len(payload) > max_bytes:
        return None
    digest = hashlib.sha256(payload).hexdigest()
    if digest in seen:
        return None
    try:
        with PILImage.open(io.BytesIO(payload)) as image:
            width, height = image.size
            mime = PILImage.MIME.get(image.format, "image/png")
        if width < 15 or height < 15:
            return None
    except Exception:
        return None
    seen.add(digest)
    return Image(
        text=normalize_document_text(description),
        metadata=ElementMetadata(
            filename=os.path.basename(filename),
            page_number=page_number,
            page_name=page_name,
            image_base64=base64.b64encode(payload).decode("ascii"),
            image_mime_type=mime,
        ),
    )
