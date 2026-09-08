"""Low-level Oracle pivot and typed-field compiler primitives."""

from dataclasses import dataclass
from typing import Any, Iterable

from src.rag.retrieval.text_to_sql.models import (
    SchemaColumn,
    SpreadsheetSource,
    TextToSQLCompilationError,
)
from src.rag.retrieval.text_to_sql.sql_policy import _date, _decimal, _normalize

# the database configuration supported by this project. Storage remains CLOB;
# this bound applies only to the query projection used for display and filters.
# Bound at 1000 characters to ensure multibyte UTF-8 Persian/Arabic text does not exceed
# Oracle's standard 4000-byte VARCHAR2 SQL buffer (preventing ORA-22835 / ORA-06502).
_ORACLE_SQL_CLOB_SLICE_CHARS = 1000


@dataclass(frozen=True)
class _FieldRef:
    column: SchemaColumn
    raw: str
    normalized: str
    number: str
    date: str


def _unique_columns(columns: Iterable[SchemaColumn]) -> list[SchemaColumn]:
    result: list[SchemaColumn] = []
    seen: set[str] = set()
    for column in columns:
        if column.normalized not in seen:
            seen.add(column.normalized)
            result.append(column)
    return result


def _build_pivot_cte(
    *,
    cte_name: str,
    columns: list[SchemaColumn],
    binds: dict[str, Any],
    project_id: str,
    sources: list[SpreadsheetSource],
    source_bind_start: int,
    column_bind_prefix: str,
) -> tuple[str, dict[str, _FieldRef], int]:
    columns = _unique_columns(columns)
    if not columns:
        raise TextToSQLCompilationError(
            "Cannot build a pivot without columns",
            error_code="EMPTY_PIVOT_SCHEMA",
            retryable=False,
        )

    select_parts = [
        "r.id AS row_id",
        "r.document_id AS document_id",
        "d.filename AS filename",
        "r.sheet_name AS sheet_name",
        "NVL(r.table_id, '') AS table_id",
        "r.row_number AS row_number",
    ]
    refs: dict[str, _FieldRef] = {}

    for index, column in enumerate(columns):
        bind_name = f"{column_bind_prefix}_column_{index}"
        binds[bind_name] = column.normalized
        alias = f"c{index}"
        select_parts.extend(
            [
                # Oracle aggregate functions do not accept CLOB values. Keep the
                # source column lossless in storage and project a SQL-safe display
                # value only at the pivot boundary. The normalized value remains
                # available independently for matching/filtering.
                f"MAX(CASE WHEN c.normalized_column_name = :{bind_name} "
                f"THEN DBMS_LOB.SUBSTR(c.value_text, {_ORACLE_SQL_CLOB_SLICE_CHARS}, 1) END) AS {alias}_raw",
                f"MAX(CASE WHEN c.normalized_column_name = :{bind_name} THEN c.normalized_value END) AS {alias}_normalized",
                f"MAX(CASE WHEN c.normalized_column_name = :{bind_name} THEN c.value_number END) AS {alias}_num",
                f"MAX(CASE WHEN c.normalized_column_name = :{bind_name} THEN c.value_date END) AS {alias}_date",
            ]
        )
        field = _FieldRef(
            column=column,
            raw=f"{alias}_raw",
            normalized=f"{alias}_normalized",
            number=f"{alias}_num",
            date=f"{alias}_date",
        )
        refs[column.name] = field
        refs[column.normalized] = field

    binds["project_id"] = project_id
    where_parts = ["r.project_id = :project_id"]
    next_source_index = source_bind_start
    if sources:
        source_predicates: list[str] = []
        for source in sources:
            document_bind = f"source_document_{next_source_index}"
            sheet_bind = f"source_sheet_{next_source_index}"
            table_bind = f"source_table_{next_source_index}"
            binds[document_bind] = source.document_id
            binds[sheet_bind] = source.sheet_name
            binds[table_bind] = source.table_id or ""
            source_predicates.append(
                "("
                f"r.document_id = :{document_bind} "
                f"AND r.sheet_name = :{sheet_bind} "
                f"AND NVL(r.table_id, '__DEFAULT_TABLE__') = NVL(:{table_bind}, '__DEFAULT_TABLE__')"
                ")"
            )
            next_source_index += 1
        where_parts.append("(" + " OR ".join(source_predicates) + ")")

    sql = (
        f"{cte_name} AS ("
        "SELECT " + ", ".join(select_parts) + " FROM spreadsheet_rows r "
        # Only a fully completed document may participate in analytical RAG.
        # This hides stale/partial relational rows during failed re-ingestion.
        "JOIN project_documents d "
        "  ON d.id = r.document_id AND d.project_id = r.project_id "
        " AND LOWER(NVL(d.processing_status, 'failed')) = 'completed' "
        "JOIN spreadsheet_cells c "
        "  ON c.row_id = r.id "
        " AND c.project_id = r.project_id "
        " AND c.document_id = r.document_id "
        "WHERE "
        + " AND ".join(where_parts)
        + " GROUP BY r.id, r.document_id, d.filename, r.sheet_name, "
        "NVL(r.table_id, ''), r.row_number"
        ")"
    )
    return sql, refs, next_source_index


def _prefixed_refs(
    refs: dict[str, _FieldRef],
    relation_alias: str,
    field_prefix: str,
) -> dict[str, _FieldRef]:
    result: dict[str, _FieldRef] = {}
    for key, ref in refs.items():
        result[key] = _FieldRef(
            column=ref.column,
            raw=f"{relation_alias}.{field_prefix}{ref.raw}",
            normalized=f"{relation_alias}.{field_prefix}{ref.normalized}",
            number=f"{relation_alias}.{field_prefix}{ref.number}",
            date=f"{relation_alias}.{field_prefix}{ref.date}",
        )
    return result


def _resolve_field(
    name: str,
    field_refs: dict[str, _FieldRef],
) -> _FieldRef:
    field = field_refs.get(name) or field_refs.get(_normalize(name))
    if field is None:
        raise TextToSQLCompilationError(
            f"Unknown compiled column: {name}",
            error_code="UNKNOWN_COMPILED_COLUMN",
        )
    return field


def _typed_target(field: _FieldRef) -> str:
    if field.column.is_numeric:
        return field.number
    if field.column.is_date:
        return field.date
    return field.normalized


def _typed_value(field: _FieldRef, value: Any) -> Any:
    if field.column.is_numeric:
        return _decimal(value)
    if field.column.is_date:
        return _date(value)
    return _normalize(value)
