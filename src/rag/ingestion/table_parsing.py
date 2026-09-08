"""Parser-neutral helpers for turning table payloads into normalized rows."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Iterable

from src.rag.ingestion.table_model import MISSING_CELL_MARKER, CanonicalTable
from src.utils.persian_normalizer import normalize_persian_text

_ROW_MARKER = re.compile(r"^\[ROW\s+([^\]]+)\]\s*(.*)$", re.IGNORECASE)
_SCHEMA_MARKER = re.compile(r"^\[SCHEMA\]\s*(.*)$", re.IGNORECASE)
_TABLE_MARKER = re.compile(r"^\[TABLE(?::[^\]]*)?\]\s*$", re.IGNORECASE)
_MARKDOWN_SEPARATOR_CELL = re.compile(r"^:?-{2,}:?$")
_HTML_BREAK = re.compile(r"(?i)<br\s*/?>")


@dataclass
class _HTMLCell:
    value: str
    is_header: bool
    rowspan: int = 1
    colspan: int = 1


class _StructuredHTMLTableParser(HTMLParser):
    """Collect table cells while retaining header and span information."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.raw_rows: list[list[_HTMLCell]] = []
        self._row: list[_HTMLCell] | None = None
        self._cell_parts: list[str] | None = None
        self._cell_header = False
        self._cell_rowspan = 1
        self._cell_colspan = 1
        self._table_depth = 0
        self._capturing_table = False
        self._caption_parts: list[str] = []
        self._in_caption = False

    def handle_starttag(self, tag, attrs):
        tag = tag.casefold()
        if tag == "table":
            self._table_depth += 1
            self._capturing_table = self._table_depth == 1
            return
        if not self._capturing_table:
            return
        if tag == "tr":
            self._row = []
        elif tag == "caption":
            self._in_caption = True
        elif tag in {"td", "th"} and self._row is not None:
            attr_map = {str(key).casefold(): value for key, value in attrs}
            self._cell_parts = []
            self._cell_header = tag == "th"
            self._cell_rowspan = _positive_int(attr_map.get("rowspan"), 1)
            self._cell_colspan = _positive_int(attr_map.get("colspan"), 1)
        elif tag == "br" and self._cell_parts is not None:
            self._cell_parts.append(" ")

    def handle_data(self, data):
        if self._capturing_table and self._cell_parts is not None:
            self._cell_parts.append(data)
        elif self._capturing_table and self._in_caption:
            self._caption_parts.append(data)

    def handle_endtag(self, tag):
        tag = tag.casefold()
        if tag == "table":
            if self._table_depth == 1:
                self._capturing_table = False
            self._table_depth = max(0, self._table_depth - 1)
            self._capturing_table = self._table_depth == 1
            return
        if not self._capturing_table:
            return
        if tag in {"td", "th"} and self._cell_parts is not None:
            if self._row is not None:
                self._row.append(
                    _HTMLCell(
                        value=_clean_cell(" ".join(self._cell_parts)),
                        is_header=self._cell_header,
                        rowspan=self._cell_rowspan,
                        colspan=self._cell_colspan,
                    )
                )
            self._cell_parts = None
        elif tag == "caption":
            self._in_caption = False
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.raw_rows.append(self._row)
            self._row = None


def _positive_int(value: Any, default: int) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


def _clean_cell(value: Any) -> str:
    rendered = html.unescape(str(value or ""))
    rendered = _HTML_BREAK.sub(" ", rendered)
    rendered = re.sub(r"<[^>]+>", " ", rendered)
    rendered = rendered.replace(r"\|", "|")
    rendered = re.sub(r"\s+", " ", rendered)
    rendered = rendered.strip()
    # Remove paired Markdown emphasis without altering internal underscores,
    # wildcard characters, identifiers, formulas, or code-like cell values.
    changed = True
    while changed:
        changed = False
        for marker in ("***", "___", "**", "__", "*", "_"):
            if (
                rendered.startswith(marker)
                and rendered.endswith(marker)
                and len(rendered) > 2 * len(marker)
            ):
                rendered = rendered[len(marker) : -len(marker)].strip()
                changed = True
                break
    return normalize_persian_text(rendered).strip()


def _unique_labels(labels: Iterable[str]) -> list[str]:
    result = []
    occurrences: dict[str, int] = {}
    for index, raw_label in enumerate(labels, start=1):
        base = _clean_cell(raw_label) or f"Column {index}"
        occurrences[base] = occurrences.get(base, 0) + 1
        occurrence = occurrences[base]
        result.append(base if occurrence == 1 else f"{base} [column {index}]")
    return result


def _split_pipe_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    cells = re.split(r"(?<!\\)\|", stripped)
    return [_clean_cell(cell) for cell in cells]


def _is_markdown_separator(row: list[str]) -> bool:
    populated = [cell.replace(" ", "") for cell in row if cell.strip()]
    return bool(populated) and all(
        _MARKDOWN_SEPARATOR_CELL.fullmatch(cell) for cell in populated
    )


def _parse_delimited_rows(value: str) -> tuple[list[list[str]], bool]:
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    rows: list[list[str]] = []
    explicit_header = False
    for line in lines:
        if _TABLE_MARKER.match(line) or _SCHEMA_MARKER.match(line):
            continue
        if _ROW_MARKER.match(line):
            continue
        if "|" in line:
            row = _split_pipe_row(line)
        elif "\t" in line:
            row = [_clean_cell(cell) for cell in line.split("\t")]
        else:
            continue
        if _is_markdown_separator(row):
            if rows:
                explicit_header = True
            continue
        if any(row):
            rows.append(row)
    return rows, explicit_header


def _expand_html_grid(
    raw_rows: list[list[_HTMLCell]],
) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    header_row_count = 0
    in_header_prefix = True
    pending: dict[int, tuple[int, str, bool]] = {}

    for raw_row in raw_rows:
        current: dict[int, tuple[str, bool]] = {}
        next_pending: dict[int, tuple[int, str, bool]] = {}
        for column, (remaining, value, is_header) in pending.items():
            current[column] = (value, is_header)
            if remaining > 1:
                next_pending[column] = (
                    remaining - 1,
                    value,
                    is_header,
                )

        column = 0
        for cell in raw_row:
            while column in current:
                column += 1
            for offset in range(cell.colspan):
                target = column + offset
                current[target] = (cell.value, cell.is_header)
                if cell.rowspan > 1:
                    next_pending[target] = (
                        cell.rowspan - 1,
                        cell.value,
                        cell.is_header,
                    )
            column += cell.colspan

        pending = next_pending
        if not current:
            continue
        width = max(current) + 1
        row = [current.get(index, ("", False))[0] for index in range(width)]
        header_flags = [current.get(index, ("", False))[1] for index in range(width)]
        if any(row):
            rows.append(row)
            is_header_row = (all(header_flags) if width > 1 else any(header_flags)) or (
                header_flags.count(True) > width / 2.0
            )
            if in_header_prefix and is_header_row:
                header_row_count += 1
            else:
                in_header_prefix = False

    if rows and header_row_count >= len(rows):
        header_row_count = 1 if len(rows) > 1 else 0

    return rows, header_row_count


def _parse_html_rows(value: str) -> tuple[list[list[str]], int, str]:
    if "<table" not in value.casefold():
        return [], 0, ""
    parser = _StructuredHTMLTableParser()
    try:
        parser.feed(value)
        parser.close()
    except Exception:
        return [], 0, ""
    rows, header_row_count = _expand_html_grid(parser.raw_rows)
    return rows, header_row_count, _clean_cell(" ".join(parser._caption_parts))


def _parse_existing_canonical(value: str) -> CanonicalTable | None:
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    row_lines = [line for line in lines if _ROW_MARKER.match(line)]
    if not row_lines:
        return None

    schema = []
    for line in lines:
        match = _SCHEMA_MARKER.match(line)
        if match:
            schema = [
                _clean_cell(label)
                for label in match.group(1).split("|")
                if _clean_cell(label)
            ]
            break
    if not schema:
        first_match = _ROW_MARKER.match(row_lines[0])
        body = first_match.group(2) if first_match else ""
        schema = [
            _clean_cell(field.split(":", 1)[0])
            for field in body.split(";")
            if ":" in field
        ]
    schema = _unique_labels(schema)

    parsed_rows = []
    for line in row_lines:
        row_match = _ROW_MARKER.match(line)
        remaining = row_match.group(2).strip() if row_match else ""
        row_values = []
        for index, label in enumerate(schema):
            prefix = f"{label}:"
            if remaining.startswith(prefix):
                remaining = remaining[len(prefix) :].lstrip()
            next_separator = (
                f"; {schema[index + 1]}:" if index + 1 < len(schema) else ""
            )
            if next_separator and next_separator in remaining:
                field_value, remaining = remaining.split(
                    next_separator,
                    1,
                )
                remaining = f"{schema[index + 1]}:{remaining}"
            else:
                field_value = remaining
                remaining = ""
            field_value = _clean_cell(field_value)
            row_values.append("" if field_value == MISSING_CELL_MARKER else field_value)
        parsed_rows.append(row_values)

    title = ""
    for line in lines:
        if line.upper().startswith("[TABLE:"):
            title = line[len("[TABLE:") :].rstrip("]").strip()
            break
    return CanonicalTable(
        text=normalize_persian_text(value).strip(),
        headers=schema,
        rows=parsed_rows,
        title=title,
        group_headers=[label for label in schema if label.startswith("Row group ")],
        source_format="canonical",
    )


def _parse_dense_whitespace_rows(value: str) -> list[list[str]]:
    """Detect borderless multi-column text tables separated by multiple spaces or tabs.

    Identifies blocks of lines with 2+ columns separated by 2 or more spaces or tabs,
    allowing PDF/OCR text blocks without markdown pipes to be cleanly canonicalized.
    """
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if len(lines) < 2:
        return []

    candidate_rows: list[list[str]] = []
    current_block: list[list[str]] = []

    for line in lines:
        if (
            _TABLE_MARKER.match(line)
            or _SCHEMA_MARKER.match(line)
            or _ROW_MARKER.match(line)
        ):
            if len(current_block) >= 2:
                candidate_rows.extend(current_block)
            current_block = []
            continue

        # Split line on 2 or more whitespace characters or tabs
        cells = [
            _clean_cell(cell) for cell in re.split(r"\s{2,}|\t+", line) if cell.strip()
        ]
        if len(cells) >= 2:
            current_block.append(cells)
        else:
            if len(current_block) >= 2:
                candidate_rows.extend(current_block)
            current_block = []

    if len(current_block) >= 2:
        candidate_rows.extend(current_block)

    if candidate_rows:
        avg_cols = sum(len(r) for r in candidate_rows) / len(candidate_rows)
        if avg_cols >= 1.8:
            return candidate_rows

    return []


def _choose_source_rows(
    text: str,
    html_text: str,
) -> tuple[list[list[str]], int, str, str]:
    html_rows, html_header_count, html_caption = _parse_html_rows(html_text)
    text_rows, markdown_header = _parse_delimited_rows(text)
    dense_rows = _parse_dense_whitespace_rows(text) if not text_rows else []

    html_score = (
        len(html_rows) * 4
        + sum(sum(bool(cell) for cell in row) for row in html_rows)
        + (3 if html_header_count else 0)
    )
    text_score = (
        len(text_rows) * 4
        + sum(sum(bool(cell) for cell in row) for row in text_rows)
        + (3 if markdown_header else 0)
    )
    dense_score = len(dense_rows) * 3 + sum(
        sum(bool(cell) for cell in row) for row in dense_rows
    )

    if html_rows and html_score >= max(text_score, dense_score):
        return html_rows, html_header_count, "html", html_caption
    if text_rows and text_score >= dense_score:
        return text_rows, 1 if markdown_header else 0, "markdown", html_caption
    if dense_rows:
        return dense_rows, 0, "dense_text", html_caption

    return [], 0, "unknown", html_caption


def _numeric_cell_ratio(row: list[str]) -> float:
    populated = [cell for cell in row if cell]
    if not populated:
        return 0.0
    numeric = sum(bool(re.search(r"(?<!\w)[+-]?\d", cell)) for cell in populated)
    return numeric / len(populated)


def _cell_kind(value: str) -> str:
    value = value.strip()
    if not value:
        return "empty"
    if re.fullmatch(r"[+\-]?[0-9۰-۹][0-9۰-۹.,٪%/:+\-]*", value):
        return "number"
    if re.search(r"[A-Za-z\u0600-\u06ff]", value):
        return "text"
    return "other"


def _ragged_extra_alignment(
    body: list[list[str]],
    header_width: int,
) -> str:
    """Decide whether unnamed extra cells precede or follow known columns."""
    baseline = [row for row in body if len(row) == header_width]
    longer = [row for row in body if len(row) > header_width]
    if not baseline or not longer:
        return "prefix"

    prototypes = []
    for column in range(header_width):
        kinds = [
            _cell_kind(row[column])
            for row in baseline
            if column < len(row) and row[column]
        ]
        prototypes.append(max(set(kinds), key=kinds.count) if kinds else "empty")

    prefix_score = 0
    suffix_score = 0
    for row in longer:
        prefix_values = row[-header_width:]
        suffix_values = row[:header_width]
        for column, expected in enumerate(prototypes):
            if expected == "empty":
                continue
            prefix_score += _cell_kind(prefix_values[column]) == expected
            suffix_score += _cell_kind(suffix_values[column]) == expected
    return "suffix" if suffix_score > prefix_score else "prefix"


def _looks_like_header(rows: list[list[str]]) -> bool:
    """Conservatively recognize unlabeled first rows without domain rules."""
    if len(rows) < 2 or len(rows[0]) < 2:
        return False
    first = [cell for cell in rows[0] if cell]
    if len(first) < 2 or len(set(first)) != len(first):
        return False
    comparable = [row for row in rows[1:6] if abs(len(row) - len(rows[0])) <= 1]
    if not comparable:
        return False
    body_numeric_ratio = sum(_numeric_cell_ratio(row) for row in comparable) / len(
        comparable
    )
    return body_numeric_ratio - _numeric_cell_ratio(rows[0]) >= 0.25


def _normalize_rows(
    rows: list[list[str]],
    *,
    header_row_count: int,
) -> tuple[list[str], list[list[str]], list[str]]:
    rows = [[_clean_cell(cell) for cell in row] for row in rows if any(row)]
    if not rows:
        return [], [], []

    if not header_row_count and _looks_like_header(rows):
        header_row_count = 1
    header_row_count = min(max(0, header_row_count), len(rows))
    header_rows = rows[:header_row_count]
    body = rows[header_row_count:]
    header = []
    if header_rows:
        header_width = max(len(row) for row in header_rows)
        for column in range(header_width):
            levels = []
            for row in header_rows:
                value = row[column] if column < len(row) else ""
                if value and value not in levels:
                    levels.append(value)
            header.append(" / ".join(levels))
    if not body:
        labels = _unique_labels(header)
        return labels, [], []

    header_width = len(header)
    body_width = max((len(row) for row in body), default=0)
    main_width = header_width or body_width
    group_count = 0
    leading_blank_count = 0
    extra_alignment = "prefix"

    if header_width and body_width > header_width:
        extra_alignment = _ragged_extra_alignment(body, header_width)
        if extra_alignment == "prefix":
            group_count = body_width - header_width
    elif header_width and any(
        len(row) == 1 and len(row) < header_width for row in body
    ):
        # Standalone section rows frequently represent a merged leading cell.
        group_count = 1

    if header_width:
        for value in header:
            if value:
                break
            leading_blank_count += 1
        group_count = max(group_count, leading_blank_count)

    if (
        header_width
        and body_width > header_width
        and extra_alignment == "suffix"
        and not leading_blank_count
    ):
        width = body_width
        labels = _unique_labels([*header, *([""] * (width - header_width))])
        normalized_rows = [(row + [""] * width)[:width] for row in body if any(row)]
        return labels, normalized_rows, []

    if group_count:
        if leading_blank_count:
            main_header = header[leading_blank_count:]
            main_width = len(main_header)
        elif header_width and body_width > header_width:
            main_width = header_width
            main_header = header
        else:
            main_header = header[-main_width:] if header else []
        group_headers = [f"Row group {index}" for index in range(1, group_count + 1)]
        labels = _unique_labels([*group_headers, *main_header])
        normalized_rows = []
        active_groups = [""] * group_count

        for row in body:
            populated = [cell for cell in row if cell]
            if len(row) < main_width and len(populated) == 1:
                active_groups[0] = populated[0]
                for index in range(1, group_count):
                    active_groups[index] = ""
                continue

            if len(row) > main_width:
                prefix = row[: len(row) - main_width]
                values = row[-main_width:]
                prefix = (prefix + [""] * group_count)[:group_count]
                for index, value in enumerate(prefix):
                    if value:
                        active_groups[index] = value
                        for deeper in range(index + 1, group_count):
                            if deeper >= len(prefix) or not prefix[deeper]:
                                active_groups[deeper] = ""
            else:
                values = (row + [""] * main_width)[:main_width]
            normalized_rows.append([*active_groups, *values])
        return labels, normalized_rows, group_headers

    width = max(header_width, body_width)
    labels = _unique_labels((header + [""] * width)[:width] if header else [""] * width)
    normalized_rows = [(row + [""] * width)[:width] for row in body if any(row)]
    return labels, normalized_rows, []
