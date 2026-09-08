"""Structure-preserving XLSX/XLS/CSV/TSV partitioner.

The loading fallbacks, bounded-sheet handling and header-aware row rendering
are inspired by RAGFlow DeepDoc's Apache-2.0 Excel parser.
"""

import csv
import io
import itertools
import os
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from unstructured.documents.elements import ElementMetadata, NarrativeText

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.office_common import (
    clean_cell,
    image_bytes_to_element,
    infer_header_row_count,
    rectangular_rows,
    rows_to_table_element,
    split_table_rows,
)

logger = get_logger(__name__)


def _display_cell(cell) -> str:
    value = cell.value
    number_format = str(cell.number_format or "")
    if (
        value is not None
        and isinstance(value, (int, float, Decimal))
        and re.search(r"(?<!\\)[%٪]", number_format)
    ):
        try:
            percentage = Decimal(str(value)) * Decimal("100")
            decimal_match = re.search(
                r"0\.([0#]+)\s*[%٪]",
                number_format,
            )
            decimals = len(decimal_match.group(1)) if decimal_match else 0
            return f"{percentage:.{decimals}f}%"
        except InvalidOperation:
            pass
    return clean_cell(value)


def _decode_delimited(filename: str) -> tuple[list[list[str]], str, int]:
    payload = Path(filename).read_bytes()
    text = None
    for enc in ("utf-8-sig", "utf-8"):
        try:
            text = payload.decode(enc)
            break
        except UnicodeDecodeError:
            pass

    if text is None:
        try:
            from charset_normalizer import from_bytes

            match = from_bytes(payload).best()
            if match is not None:
                text = str(match)
        except Exception:
            pass

    if text is None:
        for enc in ("cp1256", "windows-1256"):
            try:
                text = payload.decode(enc)
                break
            except UnicodeDecodeError:
                pass

    if text is None:
        text = payload.decode("utf-8-sig", errors="replace")

    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel_tab if filename.lower().endswith(".tsv") else csv.excel
    rows = list(
        itertools.islice(
            csv.reader(
                io.StringIO(text),
                dialect=dialect,
            ),
            appConfig["office_max_rows"],
        )
    )
    rows = rectangular_rows(rows)
    header_mode = appConfig.get("office_delimited_header_mode", "present")
    if header_mode == "present":
        header_row_count = int(bool(rows))
    elif header_mode == "absent":
        header_row_count = 0
    else:
        try:
            header_row_count = int(bool(rows and csv.Sniffer().has_header(sample)))
        except csv.Error:
            header_row_count = infer_header_row_count(rows)
    return rows, Path(filename).stem, header_row_count


def _worksheet_structure(ws, rows: list[list[str]]) -> tuple[int, int]:
    """Infer leading title rows and one-or-more worksheet header rows.

    The decision uses workbook structure and formatting when available, then
    falls back to type contrast. It never looks for domain column names.
    """
    if not rows:
        return 0, 0
    width = len(rows[0])
    scan_limit = min(8, len(rows))
    merged_by_row = {}
    for merged in ws.merged_cells.ranges:
        if merged.min_row <= scan_limit:
            merged_by_row.setdefault(merged.min_row, []).append(merged)

    title_rows = 0
    for row_index in range(1, min(4, scan_limit) + 1):
        row = rows[row_index - 1]
        populated = [value for value in row if value]
        next_populated = (
            sum(bool(value) for value in rows[row_index])
            if row_index < len(rows)
            else 0
        )
        wide_merge = any(
            merged.max_col - merged.min_col + 1 >= max(2, int(width * 0.6))
            for merged in merged_by_row.get(row_index, [])
        )
        first_cell = ws.cell(row_index, 1)
        visually_prominent = bool(
            getattr(first_cell.font, "bold", False)
            or (getattr(first_cell.font, "sz", None) or 0) >= 14
        )
        if (
            len(populated) == 1
            and next_populated >= 2
            and (wide_merge or visually_prominent)
        ):
            title_rows += 1
            continue
        break

    candidate_rows = rows[title_rows:]
    styled_headers = 0
    for relative_index in range(min(3, len(candidate_rows))):
        excel_row = title_rows + relative_index + 1
        populated_cells = [
            ws.cell(excel_row, column)
            for column in range(1, width + 1)
            if rows[excel_row - 1][column - 1]
        ]
        if len(populated_cells) < 2:
            break
        styled = sum(
            bool(getattr(cell.font, "bold", False))
            or getattr(getattr(cell, "fill", None), "fill_type", None)
            not in {None, "none"}
            or getattr(
                getattr(getattr(cell, "border", None), "bottom", None),
                "style",
                None,
            )
            is not None
            for cell in populated_cells
        )
        if styled / len(populated_cells) >= 0.5:
            styled_headers += 1
        else:
            break

    # Formatting is often applied to an entire Excel table, including body rows.
    # Let structural/type evidence decide the header depth first so uniformly
    # styled data rows are never promoted into a multi-row header. Styling is
    # only a one-row fallback for an otherwise ambiguous all-text worksheet.
    inferred_headers = infer_header_row_count(candidate_rows)
    header_rows = inferred_headers or min(styled_headers, 1)
    return title_rows, header_rows


def _worksheet_data(
    ws,
) -> tuple[list[list[str]], list[list[str]], list[list[object]]]:
    populated = [
        cell
        for cell in getattr(ws, "_cells", {}).values()
        if cell.value is not None and clean_cell(cell.value)
    ]
    if not populated:
        return [], [], []
    max_row = min(
        appConfig["office_max_rows"],
        max(cell.row for cell in populated),
    )
    max_col = min(
        appConfig["office_max_columns"],
        max(cell.column for cell in populated),
    )
    merged_values = {}
    merged_raw_values = {}
    merged_formats = {}
    for merged in ws.merged_cells.ranges:
        min_row = max(1, int(merged.min_row))
        max_merged_row = min(max_row, int(merged.max_row))
        min_col = max(1, int(merged.min_col))
        max_merged_col = min(max_col, int(merged.max_col))
        if min_row > max_merged_row or min_col > max_merged_col:
            continue
        anchor = ws.cell(merged.min_row, merged.min_col)
        value = _display_cell(anchor)
        raw_value = anchor.value
        number_format = str(anchor.number_format or "")
        for row in range(min_row, max_merged_row + 1):
            for col in range(min_col, max_merged_col + 1):
                merged_values[(row, col)] = value
                merged_raw_values[(row, col)] = raw_value
                merged_formats[(row, col)] = number_format
    rows = rectangular_rows(
        [
            [
                merged_values.get((row, col), _display_cell(ws.cell(row, col)))
                for col in range(1, max_col + 1)
            ]
            for row in range(1, max_row + 1)
        ]
    )
    if not rows:
        return [], [], []
    width = len(rows[0])
    formats = [
        [
            merged_formats.get(
                (row, col),
                str(ws.cell(row, col).number_format or ""),
            )
            for col in range(1, width + 1)
        ]
        for row in range(1, len(rows) + 1)
    ]
    raw_values = [
        [
            merged_raw_values.get((row, col), ws.cell(row, col).value)
            for col in range(1, width + 1)
        ]
        for row in range(1, len(rows) + 1)
    ]
    return rows, formats, raw_values


def _xlsx_sheets(filename: str):
    from openpyxl import load_workbook

    workbook = load_workbook(filename, data_only=True, read_only=False)
    formula_workbook = None
    try:
        formula_workbook = load_workbook(
            filename,
            data_only=False,
            read_only=True,
        )
    except Exception:
        pass
    for index, name in enumerate(workbook.sheetnames, start=1):
        ws = workbook[name]
        rows, number_formats, raw_values = _worksheet_data(ws)
        if formula_workbook is not None and name in formula_workbook.sheetnames:
            formula_ws = formula_workbook[name]
            formula_rows = formula_ws.iter_rows(
                min_row=1,
                max_row=len(rows),
                max_col=len(rows[0]) if rows else 1,
                values_only=True,
            )
            for row_index, (row, formula_values) in enumerate(
                zip(rows, formula_rows),
                start=1,
            ):
                for col_index, (value, formula) in enumerate(
                    zip(row, formula_values),
                    start=1,
                ):
                    if value:
                        continue
                    if isinstance(formula, str) and formula.startswith("="):
                        row[col_index - 1] = formula
                        raw_values[row_index - 1][col_index - 1] = formula
        title_rows, header_rows = _worksheet_structure(ws, rows)
        yield (
            index,
            name,
            rows,
            ws,
            number_formats,
            raw_values,
            title_rows,
            header_rows,
        )


def _legacy_excel_sheets(filename: str):
    import pandas as pd

    frames = pd.read_excel(
        filename,
        sheet_name=None,
        nrows=max(0, appConfig["office_max_rows"] - 1),
    )
    for index, (name, frame) in enumerate(frames.items(), start=1):
        # pandas 2.x rejects positional ``usecols`` indices that exceed the
        # physical worksheet width. Read the real width, then enforce our
        # configured safety ceiling without making narrow legacy files fail.
        frame = frame.iloc[:, : appConfig["office_max_columns"]]
        rows = [list(frame.columns)] + frame.fillna("").values.tolist()
        rectangular = rectangular_rows(rows)
        yield index, str(name), rectangular, None, None, rectangular, 0, 1


def partition_spreadsheet(filename: str) -> list:
    extension = Path(filename).suffix.lower()
    if extension in {".csv", ".tsv"}:
        rows, name, header_rows = _decode_delimited(filename)
        sheets = [(1, name, rows, None, None, rows, 0, header_rows)]
    elif extension in {".xlsx", ".xlsm", ".xltx", ".xltm"}:
        sheets = _xlsx_sheets(filename)
    elif extension == ".xls":
        sheets = _legacy_excel_sheets(filename)
    else:
        raise ValueError(f"Unsupported spreadsheet extension: {extension}")

    elements = []
    seen_images: set[str] = set()
    chunk_rows = appConfig["office_table_chunk_rows"]
    for (
        sheet_index,
        sheet_name,
        rows,
        worksheet,
        number_formats,
        raw_values,
        title_row_count,
        header_row_count,
    ) in sheets:
        if not rows:
            continue
        elements.append(
            NarrativeText(
                text=f"Worksheet: {sheet_name}",
                metadata=ElementMetadata(
                    filename=os.path.basename(filename),
                    page_number=sheet_index,
                    page_name=sheet_name,
                ),
            )
        )
        title_rows = rows[:title_row_count]
        table_source_rows = rows[title_row_count:]
        labels, body, resolved_header_count = split_table_rows(
            table_source_rows,
            header_row_count=header_row_count,
        )
        for title_row in title_rows:
            title = " ".join(value for value in title_row if value).strip()
            if title:
                elements.append(
                    NarrativeText(
                        text=title,
                        metadata=ElementMetadata(
                            filename=os.path.basename(filename),
                            page_number=sheet_index,
                            page_name=sheet_name,
                        ),
                    )
                )

        # Each chunk carries one canonical header row. Headerless sheets keep
        # their first physical row as data and receive synthetic Column N labels.
        header = labels
        chunks = (
            [(0, [header])]
            if not body
            else [
                (start, [header] + body[start : start + chunk_rows])
                for start in range(0, len(body), chunk_rows)
            ]
        )
        for chunk_index, (body_start, table_rows) in enumerate(
            chunks,
            start=1,
        ):
            table = rows_to_table_element(
                table_rows,
                filename=filename,
                page_number=sheet_index,
                page_name=sheet_name,
                # Chunking is a rendering concern; every chunk from the same
                # worksheet must retain one logical source identity so SQL
                # aggregation spans the complete sheet.
                table_id=f"sheet:{sheet_index}:{sheet_name}",
                row_number_start=(
                    title_row_count + resolved_header_count + body_start + 1
                ),
                header_row_count=1,
                number_formats=(
                    [[""] * len(header)]
                    + number_formats[
                        title_row_count
                        + resolved_header_count
                        + body_start : title_row_count
                        + resolved_header_count
                        + body_start
                        + len(table_rows)
                        - 1
                    ]
                    if number_formats
                    else None
                ),
                raw_values=(
                    [header]
                    + raw_values[
                        title_row_count
                        + resolved_header_count
                        + body_start : title_row_count
                        + resolved_header_count
                        + body_start
                        + len(table_rows)
                        - 1
                    ]
                    if raw_values
                    else None
                ),
            )
            if table is not None:
                table.metadata.source_type = "spreadsheet"
                table.metadata.sheet_name = sheet_name
                table.metadata.source_header_row_count = resolved_header_count
                table.metadata.source_title_row_count = title_row_count
                table_title = " ".join(
                    " ".join(v for v in r if v).strip() for r in title_rows
                ).strip()
                if table_title:
                    table.metadata.table_title = table_title
                    table.metadata.embedding_prefix = (
                        f"[Sheet: {sheet_name}]\n[Table: {table_title}]"
                    )
                else:
                    table.metadata.embedding_prefix = f"[Sheet: {sheet_name}]"
                elements.append(table)

        if worksheet is not None:
            for image_index, image in enumerate(
                getattr(worksheet, "_images", []),
                start=1,
            ):
                try:
                    element = image_bytes_to_element(
                        image._data(),
                        filename=filename,
                        page_number=sheet_index,
                        page_name=sheet_name,
                        description=(
                            f"Embedded image {image_index} in worksheet "
                            f"{sheet_name}"
                        ),
                        seen=seen_images,
                    )
                    if element is not None:
                        element.metadata.source_type = "spreadsheet"
                        element.metadata.sheet_name = sheet_name
                        elements.append(element)
                except Exception as exc:
                    logger.warning(
                        "spreadsheet_image_extraction_failed",
                        sheet=sheet_name,
                        error=str(exc),
                    )

    logger.info(
        "spreadsheet_partition_completed",
        filename=filename,
        element_count=len(elements),
        sheets=len({el.metadata.page_number for el in elements}),
    )
    from src.rag.ingestion.element_context import normalize_elements_context

    return normalize_elements_context(elements, filename)
