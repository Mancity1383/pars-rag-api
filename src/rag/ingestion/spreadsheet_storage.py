"""Oracle persistence for the relational spreadsheet projection."""

from __future__ import annotations

import json
import uuid
from typing import Any, Iterable

import oracledb

from src.config.logging import get_logger
from src.rag.ingestion.spreadsheet_schema import ensure_spreadsheet_schema
from src.rag.ingestion.spreadsheet_type_converter import (
    SPREADSHEET_EXTENSIONS,
    _column_letter,
    _parse_typed_value,
    detect_number_format_metadata,
)
from src.services.oracle_db import get_connection
from src.utils.persian_normalizer import (
    normalize_persian_text,
)
from src.utils.persian_normalizer import (
    normalize_relational_text as _normalize,
)

logger = get_logger(__name__)


def _invalidate_text_to_sql_cache(project_id: str | None = None) -> None:
    try:
        from src.rag.retrieval.text_to_sql import (
            invalidate_text_to_sql_catalog,
        )

        invalidate_text_to_sql_catalog(project_id)
    except Exception as exc:
        # Relational data is already committed; cache invalidation must never
        # turn a successful ingestion/delete into a failed job.
        logger.warning(
            "text_to_sql_catalog_invalidation_failed",
            error=str(exc)[:500],
        )


def invalidate_spreadsheet_query_cache(project_id: str | None = None) -> None:
    """Invalidate relational-query metadata after an external atomic mutation."""

    _invalidate_text_to_sql_cache(project_id)


def is_spreadsheet_document(document: dict[str, Any]) -> bool:
    filename = str(document.get("filename") or "")
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return extension in SPREADSHEET_EXTENSIONS


def extract_relational_rows(elements: Iterable[Any]) -> list[dict[str, Any]]:
    """Read lossless row payloads attached by the spreadsheet partitioner with fallback."""
    records: list[dict[str, Any]] = []
    for element in elements:
        metadata = getattr(element, "metadata", None)
        if metadata is None:
            continue
        headers_payload = getattr(metadata, "relational_headers_json", None) or getattr(
            metadata, "table_schema_json", None
        )
        rows_payload = getattr(metadata, "relational_rows_json", None) or getattr(
            metadata, "table_rows_json", None
        )
        if not headers_payload or not rows_payload:
            continue

        try:
            headers = json.loads(headers_payload)
            rows = json.loads(rows_payload)
        except (TypeError, json.JSONDecodeError):
            logger.warning("spreadsheet_relational_metadata_invalid")
            continue
        sheet_name = str(getattr(metadata, "page_name", "") or "Sheet")
        sheet_index = int(getattr(metadata, "page_number", 1) or 1)
        table_id = str(getattr(metadata, "table_id", "") or sheet_name)
        for row in rows:
            values = list(row.get("values") or [])
            records.append(
                {
                    "sheet_name": sheet_name,
                    "sheet_index": sheet_index,
                    "table_id": table_id,
                    "row_number": int(row.get("row_number") or 0),
                    "headers": list(headers),
                    "values": values,
                    "raw_values": list(row.get("raw_values") or values),
                    "number_formats": list(row.get("number_formats") or []),
                }
            )
    return records


def replace_spreadsheet_relational_data(
    document: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    require_document_exists: bool = False,
    ingestion_run_id: str | None = None,
) -> dict[str, int]:
    """Atomically replace one document's relational spreadsheet projection."""
    ensure_spreadsheet_schema()
    document_id = str(document["id"])
    project_id = str(document["project_id"])
    batch_id = str(uuid.uuid4())
    row_binds = []
    cell_binds = []
    for record in records:
        row_id = str(uuid.uuid4())
        headers = list(record["headers"])
        values = list(record["values"])
        raw_values = list(record.get("raw_values") or values)
        number_formats = list(record.get("number_formats") or [])
        row_data = {
            str(header): values[index] if index < len(values) else ""
            for index, header in enumerate(headers)
        }
        search_text = "; ".join(
            f"{header}: {row_data.get(str(header), '')}" for header in headers
        )
        common = {
            "batch_id": batch_id,
            "project_id": project_id,
            "document_id": document_id,
            "sheet_index": record["sheet_index"],
            "sheet_name": record["sheet_name"][:512],
            "row_number": record["row_number"],
        }
        row_binds.append(
            {
                "id": row_id,
                **common,
                "table_id": str(record.get("table_id") or "")[:512] or None,
                "row_data": json.dumps(row_data, ensure_ascii=False),
                "search_text": search_text,
            }
        )
        for column_index, header in enumerate(headers, start=1):
            value = values[column_index - 1] if column_index <= len(values) else ""
            raw_value = (
                raw_values[column_index - 1]
                if column_index <= len(raw_values)
                else value
            )
            number_format = (
                str(number_formats[column_index - 1] or "")
                if column_index <= len(number_formats)
                else ""
            )
            raw_value_text, value_number, value_date, value_type = _parse_typed_value(
                raw_value
            )
            format_metadata = detect_number_format_metadata(
                number_format,
                raw_value,
            )
            value_text = None if value is None else normalize_persian_text(str(value))
            cell_binds.append(
                {
                    "id": str(uuid.uuid4()),
                    **common,
                    "row_id": row_id,
                    "column_index": column_index,
                    "column_name": str(header)[:1000],
                    "normalized_column_name": _normalize(header)[:1000],
                    "raw_value_text": raw_value_text,
                    "value_text": value_text,
                    "normalized_value": _normalize(value_text)[:2000] or None,
                    "value_number": value_number,
                    "value_date": value_date,
                    "value_type": value_type,
                    "number_format": number_format[:255] or None,
                    "is_percentage": int(
                        format_metadata["is_percentage"]
                        or str(value_text or "").endswith(("%", "٪"))
                    ),
                    "format_metadata": json.dumps(
                        {
                            key: format_metadata[key]
                            for key in (
                                "is_percentage",
                                "is_currency",
                                "is_accounting",
                                "is_scientific",
                                "is_date_time",
                                "decimal_scale",
                            )
                        },
                        ensure_ascii=False,
                    ),
                    "cell_reference": (
                        f"{_column_letter(column_index)}{record['row_number']}"
                    ),
                }
            )

    connection = get_connection()
    cursor = connection.cursor()
    try:
        if require_document_exists or ingestion_run_id:
            ownership_predicate = (
                " AND ingestion_run_id = :ingestion_run_id"
                if ingestion_run_id
                else ""
            )
            cursor.execute(
                "SELECT id FROM project_documents WHERE id = :document_id"
                + ownership_predicate
                + " FOR UPDATE",
                {
                    "document_id": document_id,
                    **(
                        {"ingestion_run_id": ingestion_run_id}
                        if ingestion_run_id
                        else {}
                    ),
                },
            )
            if cursor.fetchone() is None:
                raise RuntimeError(
                    "Document was deleted or ingestion ownership changed before "
                    "relational indexing completed"
                )
        if row_binds:
            cursor.setinputsizes(
                row_data=oracledb.DB_TYPE_CLOB,
                search_text=oracledb.DB_TYPE_CLOB,
            )
            cursor.executemany(
                """
                INSERT INTO spreadsheet_rows (
                    id, batch_id, project_id, document_id, sheet_index,
                    sheet_name, table_id, row_number, row_data, search_text
                ) VALUES (
                    :id, :batch_id, :project_id, :document_id, :sheet_index,
                    :sheet_name, :table_id, :row_number, :row_data, :search_text
                )
                """,
                row_binds,
            )
        if cell_binds:
            cursor.setinputsizes(
                raw_value_text=oracledb.DB_TYPE_CLOB,
                value_text=oracledb.DB_TYPE_CLOB,
            )
            cursor.executemany(
                """
                INSERT INTO spreadsheet_cells (
                    id, batch_id, project_id, document_id, row_id, sheet_index,
                    sheet_name, row_number, column_index, column_name,
                    normalized_column_name, raw_value_text, value_text,
                    normalized_value,
                    value_number, value_date, value_type, number_format,
                    is_percentage, format_metadata, cell_reference
                ) VALUES (
                    :id, :batch_id, :project_id, :document_id, :row_id,
                    :sheet_index, :sheet_name, :row_number, :column_index,
                    :column_name, :normalized_column_name, :raw_value_text,
                    :value_text, :normalized_value, :value_number, :value_date,
                    :value_type, :number_format, :is_percentage,
                    :format_metadata, :cell_reference
                )
                """,
                cell_binds,
            )
        cursor.execute(
            "DELETE FROM spreadsheet_cells "
            "WHERE document_id = :document_id AND batch_id <> :batch_id",
            {"document_id": document_id, "batch_id": batch_id},
        )
        cursor.execute(
            "DELETE FROM spreadsheet_rows "
            "WHERE document_id = :document_id AND batch_id <> :batch_id",
            {"document_id": document_id, "batch_id": batch_id},
        )
        if not row_binds:
            cursor.execute(
                "DELETE FROM spreadsheet_cells WHERE document_id = :document_id",
                {"document_id": document_id},
            )
            cursor.execute(
                "DELETE FROM spreadsheet_rows WHERE document_id = :document_id",
                {"document_id": document_id},
            )
        connection.commit()
        _invalidate_text_to_sql_cache(project_id)
        logger.info(
            "spreadsheet_relational_data_replaced",
            document_id=document_id,
            rows=len(row_binds),
            cells=len(cell_binds),
        )
        return {"rows": len(row_binds), "cells": len(cell_binds)}
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()


def delete_spreadsheet_relational_data(
    *,
    document_id: str | None = None,
    project_id: str | None = None,
    ingestion_run_id: str | None = None,
) -> bool:
    if not document_id and not project_id:
        return False
    ensure_spreadsheet_schema()
    column = "document_id" if document_id else "project_id"
    value = document_id or project_id
    effective_project_id = str(project_id) if project_id else None
    connection = get_connection()
    cursor = connection.cursor()
    try:
        if ingestion_run_id:
            if not document_id:
                raise ValueError(
                    "document_id is required for ingestion-owned spreadsheet cleanup"
                )
            cursor.execute(
                "SELECT project_id FROM project_documents "
                "WHERE id = :document_id AND ingestion_run_id = :ingestion_run_id "
                "FOR UPDATE",
                {
                    "document_id": document_id,
                    "ingestion_run_id": ingestion_run_id,
                },
            )
            ownership_row = cursor.fetchone()
            if ownership_row is None:
                connection.rollback()
                logger.info(
                    "spreadsheet_cleanup_skipped_superseded_ingestion",
                    document_id=document_id,
                )
                return False
            effective_project_id = str(ownership_row[0])

        if not effective_project_id and document_id:
            cursor.execute(
                "SELECT project_id FROM spreadsheet_rows WHERE document_id = :value AND ROWNUM = 1",
                {"value": value},
            )
            row = cursor.fetchone()
            if row and row[0]:
                effective_project_id = str(row[0])

        cursor.execute(
            f"DELETE FROM spreadsheet_cells WHERE {column} = :value",
            {"value": value},
        )
        cursor.execute(
            f"DELETE FROM spreadsheet_rows WHERE {column} = :value",
            {"value": value},
        )
        connection.commit()
        _invalidate_text_to_sql_cache(effective_project_id)
        return True
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()
