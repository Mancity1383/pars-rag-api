"""Oracle execution and provenance extraction."""

from __future__ import annotations

import datetime
import decimal
import re
from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.retrieval.text_to_sql.models import CompiledQuery, TextToSQLExecutionError

logger = get_logger(__name__)
_BIND_PATTERN = re.compile(r":([A-Za-z][A-Za-z0-9_]*)")


def _binds_for_sql(sql: str, binds: dict[str, Any]) -> dict[str, Any]:
    sql_without_literals = re.sub(r"'(?:''|[^'])*'", "''", sql)
    required = set(_BIND_PATTERN.findall(sql_without_literals))
    missing = required - set(binds)
    if missing:
        raise TextToSQLExecutionError(
            "Compiled SQL is missing bind values: " + ", ".join(sorted(missing)),
            error_code="MISSING_BINDS",
            retryable=False,
        )
    return {name: binds[name] for name in required}


def _rows_from_cursor(cursor: Any) -> list[dict[str, Any]]:
    columns = [str(item[0]) for item in (cursor.description or [])]
    return [
        {
            column: _safe_result_value(value)
            for column, value in zip(columns, row, strict=True)
        }
        for row in cursor.fetchall()
    ]


def _safe_result_value(value: Any) -> Any:
    """Convert Oracle driver values into JSON/render-safe Python values."""

    if value is None:
        return None
    if hasattr(value, "read"):
        try:
            value = value.read()
        except Exception:
            return str(value)
    if isinstance(value, (bytes, bytearray)):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.hex()
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    return value


def _map_output_rows(
    rows: list[dict[str, Any]],
    compiled: CompiledQuery,
) -> list[dict[str, Any]]:
    mapped: list[dict[str, Any]] = []
    for row in rows:
        output: dict[str, Any] = {}
        for key, value in row.items():
            label = compiled.output_labels.get(str(key).upper(), str(key))
            output[label] = value
        mapped.append(output)
    return mapped


def _citation_from_row(
    row: dict[str, Any],
    *,
    prefix: str = "",
) -> dict[str, Any] | None:
    upper = {str(key).upper(): value for key, value in row.items()}
    document_key = f"{prefix}DOCUMENT_ID"
    document_id = upper.get(document_key)
    if not document_id:
        return None
    return {
        "document_id": str(document_id),
        "sheet": str(upper.get(f"{prefix}SHEET_NAME") or ""),
        "row": upper.get(f"{prefix}ROW_NUMBER"),
        "page": 1,
    }


def _row_ranges(rows: set[int]) -> list[list[int]]:
    """Compress distinct spreadsheet rows into inclusive contiguous ranges."""
    if not rows:
        return []
    ordered = sorted(rows)
    ranges: list[list[int]] = []
    start = previous = ordered[0]
    for row in ordered[1:]:
        if row == previous + 1:
            previous = row
            continue
        ranges.append([start, previous])
        start = previous = row
    ranges.append([start, previous])
    return ranges


def _collapse_citations(
    provenance_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate row-level provenance into the public citation contract."""
    grouped: dict[tuple[str, str], set[int]] = {}
    for provenance_row in provenance_rows:
        for prefix in ("", "RIGHT_"):
            citation = _citation_from_row(provenance_row, prefix=prefix)
            if citation is None:
                continue
            key = (citation["document_id"], citation["sheet"])
            row = citation.get("row")
            if row is None:
                grouped.setdefault(key, set())
                continue
            grouped.setdefault(key, set()).add(int(row))

    citations: list[dict[str, Any]] = []
    for (document_id, sheet), rows in grouped.items():
        ranges = _row_ranges(rows)
        citation: dict[str, Any] = {
            "document_id": document_id,
            "page": 1,
            "sheet": sheet,
            "row_start": ranges[0][0] if ranges else None,
            "row_end": ranges[-1][1] if ranges else None,
            "row_ranges": ranges,
            "matched_rows": len(rows),
        }
        citations.append(citation)
    return citations


def _execute_compiled(
    connection: Any,
    cursor: Any,
    compiled: CompiledQuery,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute the result query and its separate provenance query."""
    # Part of the injectable executor contract; alternate implementations may
    # need the connection in addition to the already-created cursor.
    del connection
    try:
        cursor.execute(compiled.sql, _binds_for_sql(compiled.sql, compiled.binds))
        raw_rows = _rows_from_cursor(cursor)

        effective_limit = min(
            compiled.requested_limit,
            max(1, int(appConfig.get("text_to_sql_max_rows", 100))),
        )
        compiled.result_truncated = len(raw_rows) > effective_limit
        visible_rows = raw_rows[:effective_limit]
        if compiled.result_truncated and compiled.count_sql:
            cursor.execute(
                compiled.count_sql,
                _binds_for_sql(compiled.count_sql, compiled.binds),
            )
            count_row = cursor.fetchone()
            compiled.total_result_rows = int(count_row[0]) if count_row else None
        else:
            compiled.total_result_rows = len(raw_rows)
        rows = _map_output_rows(visible_rows, compiled)

        provenance_rows: list[dict[str, Any]] = []
        if compiled.provenance_sql:
            cursor.execute(
                compiled.provenance_sql,
                _binds_for_sql(compiled.provenance_sql, compiled.binds),
            )
            provenance_rows = _rows_from_cursor(cursor)

        citations = _collapse_citations(provenance_rows)
        if compiled.provenance_count_sql:
            cursor.execute(
                compiled.provenance_count_sql,
                _binds_for_sql(compiled.provenance_count_sql, compiled.binds),
            )
            provenance_count_row = cursor.fetchone()
            compiled.matched_source_rows = (
                int(provenance_count_row[0]) if provenance_count_row else 0
            )
        else:
            compiled.matched_source_rows = sum(
                int(citation.get("matched_rows") or 0) for citation in citations
            )
        return rows, citations
    except TextToSQLExecutionError:
        raise
    except Exception as exc:
        raw_error = str(exc)
        logger.warning(
            "text_to_sql_execution_failed",
            error=raw_error[:1000],
            exc_info=True,
        )
        raise TextToSQLExecutionError(
            f"Oracle execution failure: {raw_error[:500]}",
            error_code="ORACLE_EXECUTION_FAILURE",
            retryable=False,
        ) from exc
