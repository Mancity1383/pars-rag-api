"""Stable public façade for relational spreadsheet indexing and retrieval.

Implementation is split by responsibility; imports from this legacy module stay
valid for application code and existing integrations.
"""

# ruff: noqa: F401

from src.rag.ingestion.spreadsheet_query import (
    ValueMatch,
    _aggregate_operation,
    _query_tokens,
    _row_filter_sql,
    retrieve_spreadsheet_relational_chunks,
)
from src.rag.ingestion.spreadsheet_schema import (
    _safe_execute_ddl,
    ensure_spreadsheet_schema,
)
from src.rag.ingestion.spreadsheet_storage import (
    delete_spreadsheet_relational_data,
    extract_relational_rows,
    invalidate_spreadsheet_query_cache,
    is_spreadsheet_document,
    replace_spreadsheet_relational_data,
)
from src.rag.ingestion.spreadsheet_type_converter import (
    SPREADSHEET_EXTENSIONS,
    _parse_typed_value,
    detect_number_format_metadata,
)

__all__ = [
    "SPREADSHEET_EXTENSIONS",
    "ValueMatch",
    "_aggregate_operation",
    "_parse_typed_value",
    "_query_tokens",
    "_row_filter_sql",
    "_safe_execute_ddl",
    "delete_spreadsheet_relational_data",
    "detect_number_format_metadata",
    "ensure_spreadsheet_schema",
    "extract_relational_rows",
    "invalidate_spreadsheet_query_cache",
    "is_spreadsheet_document",
    "replace_spreadsheet_relational_data",
    "retrieve_spreadsheet_relational_chunks",
]
