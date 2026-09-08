"""Parser-neutral table canonicalization for ingestion and retrieval.

Parsing and row-normalization helpers are isolated in :mod:`table_parsing`;
this module keeps the stable canonicalization API used by the pipeline.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from src.rag.ingestion.table_model import (
    CANONICAL_TABLE_VERSION as CANONICAL_TABLE_VERSION,
)
from src.rag.ingestion.table_model import (
    MISSING_CELL_MARKER as MISSING_CELL_MARKER,
)
from src.rag.ingestion.table_model import (
    CanonicalTable as CanonicalTable,
)
from src.rag.ingestion.table_parsing import (
    _HTML_BREAK as _HTML_BREAK,
)
from src.rag.ingestion.table_parsing import (
    _MARKDOWN_SEPARATOR_CELL as _MARKDOWN_SEPARATOR_CELL,
)
from src.rag.ingestion.table_parsing import (
    _ROW_MARKER as _ROW_MARKER,
)
from src.rag.ingestion.table_parsing import (
    _SCHEMA_MARKER as _SCHEMA_MARKER,
)
from src.rag.ingestion.table_parsing import (
    _TABLE_MARKER as _TABLE_MARKER,
)
from src.rag.ingestion.table_parsing import (
    _cell_kind as _cell_kind,
)
from src.rag.ingestion.table_parsing import (
    _choose_source_rows as _choose_source_rows,
)
from src.rag.ingestion.table_parsing import (
    _clean_cell as _clean_cell,
)
from src.rag.ingestion.table_parsing import (
    _expand_html_grid as _expand_html_grid,
)
from src.rag.ingestion.table_parsing import (
    _HTMLCell as _HTMLCell,
)
from src.rag.ingestion.table_parsing import (
    _is_markdown_separator as _is_markdown_separator,
)
from src.rag.ingestion.table_parsing import (
    _looks_like_header as _looks_like_header,
)
from src.rag.ingestion.table_parsing import (
    _normalize_rows as _normalize_rows,
)
from src.rag.ingestion.table_parsing import (
    _numeric_cell_ratio as _numeric_cell_ratio,
)
from src.rag.ingestion.table_parsing import (
    _parse_delimited_rows as _parse_delimited_rows,
)
from src.rag.ingestion.table_parsing import (
    _parse_dense_whitespace_rows as _parse_dense_whitespace_rows,
)
from src.rag.ingestion.table_parsing import (
    _parse_existing_canonical as _parse_existing_canonical,
)
from src.rag.ingestion.table_parsing import (
    _parse_html_rows as _parse_html_rows,
)
from src.rag.ingestion.table_parsing import (
    _positive_int as _positive_int,
)
from src.rag.ingestion.table_parsing import (
    _ragged_extra_alignment as _ragged_extra_alignment,
)
from src.rag.ingestion.table_parsing import (
    _split_pipe_row as _split_pipe_row,
)
from src.rag.ingestion.table_parsing import (
    _StructuredHTMLTableParser as _StructuredHTMLTableParser,
)
from src.rag.ingestion.table_parsing import (
    _unique_labels as _unique_labels,
)
from src.utils.persian_normalizer import normalize_persian_text


def _render_canonical(
    headers: list[str],
    rows: list[list[str]],
    *,
    title: str,
) -> str:
    table_marker = f"[TABLE: {title}]" if title else "[TABLE]"
    lines = [table_marker]
    if headers:
        lines.append("[SCHEMA] " + " | ".join(headers))
    if not rows:
        return "\n".join(lines)

    for row_index, row in enumerate(rows, start=1):
        fields = [
            f"{header}: {value or MISSING_CELL_MARKER}"
            for header, value in zip(headers, row, strict=True)
        ]
        lines.append(f"[ROW {row_index}] " + "; ".join(fields))
    return "\n".join(lines)


def _structured_table(value: Any, *, title: str = "") -> CanonicalTable | None:
    """Canonicalize JSON-style table payloads without stringifying containers."""
    if isinstance(value, dict):
        header_values = value.get("headers")
        if header_values is None:
            header_values = value.get("columns", value.get("schema"))
        row_values = value.get("rows")
        if row_values is None:
            row_values = value.get("data", value.get("records"))
        detected_title = (
            value.get("title") or value.get("caption") or value.get("name") or ""
        )
    elif isinstance(value, (list, tuple)):
        header_values = None
        row_values = value
        detected_title = ""
    else:
        return None

    if row_values is None and header_values is None:
        return None
    if isinstance(row_values, dict):
        row_values = [row_values]
    elif not isinstance(row_values, (list, tuple)):
        row_values = [] if row_values is None else [row_values]

    header_items = (
        list(header_values)
        if isinstance(header_values, (list, tuple))
        else list(header_values.keys())
        if isinstance(header_values, dict)
        else []
    )
    headers: list[str] = []
    lookup_keys: list[str] = []
    for index, item in enumerate(header_items):
        if isinstance(item, dict):
            lookup_key = item.get("field") or item.get("key") or item.get("name")
            label = item.get("label") or item.get("title") or item.get("name")
            lookup_keys.append(str(lookup_key or label or index))
            headers.append(_clean_cell(label or lookup_key or f"Column {index + 1}"))
        else:
            lookup_keys.append(str(item))
            headers.append(_clean_cell(item) or f"Column {index + 1}")

    mapping_rows = [row for row in row_values if isinstance(row, dict)]
    if not headers and mapping_rows:
        lookup_keys = list(
            dict.fromkeys(str(key) for row in mapping_rows for key in row.keys())
        )
        headers = [
            _clean_cell(key) or f"Column {index + 1}"
            for index, key in enumerate(lookup_keys)
        ]

    normalized_rows: list[list[str]] = []
    for raw_row in row_values:
        if isinstance(raw_row, dict):
            normalized_rows.append(
                [_clean_cell(raw_row.get(key)) for key in lookup_keys]
            )
        elif isinstance(raw_row, (list, tuple)):
            normalized_rows.append([_clean_cell(cell) for cell in raw_row])
        else:
            normalized_rows.append([_clean_cell(raw_row)])

    width = max([len(headers), *(len(row) for row in normalized_rows)], default=0)
    if width == 0:
        return None
    if len(headers) < width:
        headers.extend(f"Column {index + 1}" for index in range(len(headers), width))
    headers = _unique_labels(headers)
    normalized_rows = [
        [*row[:width], *([""] * max(0, width - len(row)))] for row in normalized_rows
    ]
    clean_title = _clean_cell(title) or _clean_cell(detected_title)
    return CanonicalTable(
        text=_render_canonical(headers, normalized_rows, title=clean_title),
        headers=headers,
        rows=normalized_rows,
        title=clean_title,
        source_format="structured",
    )


def canonicalize_table(
    text: Any,
    *,
    html_text: Any = "",
    title: str = "",
) -> CanonicalTable:
    structured = _structured_table(text, title=title)
    if structured is not None:
        return structured
    raw_text = str(text or "").strip()
    normalized_text = normalize_persian_text(raw_text).strip()
    existing = _parse_existing_canonical(normalized_text)
    if existing is not None:
        return existing

    rendered_html = str(html_text or "")
    if not rendered_html and "<table" in normalized_text.casefold():
        rendered_html = normalized_text

    rows, header_row_count, source_format, detected_title = _choose_source_rows(
        raw_text,
        rendered_html,
    )
    title = _clean_cell(title) or detected_title
    headers, normalized_rows, group_headers = _normalize_rows(
        rows,
        header_row_count=header_row_count,
    )
    if not headers:
        return CanonicalTable(
            text=normalized_text,
            title=title,
            source_format=source_format,
        )
    return CanonicalTable(
        text=_render_canonical(headers, normalized_rows, title=title),
        headers=headers,
        rows=normalized_rows,
        title=title,
        group_headers=group_headers,
        source_format=source_format,
    )


def canonicalize_table_elements(elements: list[Any]) -> list[Any]:
    """Canonicalize every Table element from every ingestion backend."""
    # Keep retrieval-time table canonicalization independent from the heavy
    # ``unstructured`` ingestion runtime. This import is needed only when real
    # ingestion elements are being rewritten.
    from unstructured.documents.elements import Table

    normalized = []
    for element in elements:
        if not isinstance(element, Table):
            normalized.append(element)
            continue

        metadata = getattr(element, "metadata", None)
        title = ""
        if metadata is not None:
            title = (
                getattr(metadata, "page_name", None)
                or getattr(metadata, "table_id", None)
                or ""
            )
        canonical = canonicalize_table(
            getattr(element, "text", "") or "",
            html_text=(
                getattr(metadata, "text_as_html", None) if metadata is not None else ""
            ),
            title=str(title),
        )
        if not canonical.headers:
            normalized.append(element)
            continue

        replacement = copy.deepcopy(element)
        replacement.text = canonical.text
        replacement_metadata = getattr(replacement, "metadata", None)
        if replacement_metadata is not None:
            replacement_metadata.table_canonical_version = CANONICAL_TABLE_VERSION
            replacement_metadata.table_schema_json = json.dumps(
                canonical.headers,
                ensure_ascii=False,
            )
            replacement_metadata.table_rows_json = json.dumps(
                canonical.rows,
                ensure_ascii=False,
            )
            replacement_metadata.table_group_headers_json = json.dumps(
                canonical.group_headers,
                ensure_ascii=False,
            )
            replacement_metadata.table_source_format = canonical.source_format
        normalized.append(replacement)
    return normalized


def deterministic_table_profile(value: Any) -> dict[str, Any]:
    canonical = canonicalize_table(value)
    return canonical.profile()


def canonical_table_context(value: Any) -> str:
    """Return row-labelled context suitable for BM25, embeddings, and LLMs."""
    return canonicalize_table(value).text
