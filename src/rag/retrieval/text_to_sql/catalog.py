"""Oracle catalog loading, bounded caching, and prompt-safe schema summaries."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import replace

from src.config.index import appConfig
from src.rag.retrieval.text_signals import extract_identifiers
from src.rag.retrieval.text_to_sql.models import SchemaColumn, SpreadsheetSource
from src.rag.retrieval.text_to_sql.router import _mentioned_columns
from src.rag.retrieval.text_to_sql.sql_policy import _literal_span, _normalize


class CatalogLRUCache:
    """Thread-safe bounded LRU cache with TTL."""

    def __init__(self, maxsize: int, ttl_seconds: float) -> None:
        self.maxsize = max(1, int(maxsize))
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._cache: OrderedDict[
            str,
            tuple[float, list[SchemaColumn], list[SpreadsheetSource]],
        ] = OrderedDict()
        self._lock = threading.RLock()

    def get(
        self,
        project_id: str,
    ) -> tuple[list[SchemaColumn], list[SpreadsheetSource]] | None:
        key = str(project_id)
        with self._lock:
            item = self._cache.get(key)
            if item is None:
                return None
            created_at, columns, sources = item
            if self.ttl_seconds and time.monotonic() - created_at > self.ttl_seconds:
                self._cache.pop(key, None)
                return None
            self._cache.move_to_end(key)
            return columns, sources

    def put(
        self,
        project_id: str,
        columns: list[SchemaColumn],
        sources: list[SpreadsheetSource],
    ) -> None:
        key = str(project_id)
        with self._lock:
            self._cache[key] = (time.monotonic(), columns, sources)
            self._cache.move_to_end(key)
            while len(self._cache) > self.maxsize:
                self._cache.popitem(last=False)

    def invalidate(self, project_id: str | None = None) -> None:
        with self._lock:
            if project_id is None:
                self._cache.clear()
            else:
                self._cache.pop(str(project_id), None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


PROJECT_CATALOG_CACHE = CatalogLRUCache(
    maxsize=appConfig.get("text_to_sql_catalog_cache_max_projects", 100),
    ttl_seconds=appConfig.get("text_to_sql_schema_cache_seconds", 300),
)


def invalidate_text_to_sql_catalog(project_id: str | None = None) -> None:
    PROJECT_CATALOG_CACHE.invalidate(project_id)


def _source_keys_from_query(
    query: str,
    sources: list[SpreadsheetSource],
) -> list[str]:
    """Return explicit source matches only; never guess between ambiguous sheets."""
    normalized_query = _normalize(query)
    filename_matches: list[str] = []
    table_matches: list[str] = []
    sheet_matches: list[str] = []

    for source in sources:
        filename = _normalize(source.filename)
        sheet = _normalize(source.sheet_name)
        table = _normalize(source.table_id)
        if filename and _literal_span(normalized_query, filename):
            filename_matches.append(source.key)
        elif table and _literal_span(normalized_query, table):
            table_matches.append(source.key)
        elif sheet and _literal_span(normalized_query, sheet):
            sheet_matches.append(source.key)

    if filename_matches:
        return list(dict.fromkeys(filename_matches))
    if table_matches:
        return list(dict.fromkeys(table_matches))
    if len(set(sheet_matches)) == 1:
        return list(dict.fromkeys(sheet_matches))
    return []


def _query_identifier_values(query: str, *, maximum: int = 20) -> list[str]:
    """Return high-precision identifiers suitable for exact relational lookup.

    Short bare numbers are deliberately excluded: treating a year, count, or
    threshold as a row identifier would silently change the user's intent.
    Structured identifiers and long digit-only enterprise identifiers are safe
    enough for an exact (never fuzzy) database lookup.
    """

    values: list[str] = []
    for candidate in extract_identifiers(query):
        normalized = _normalize(candidate)
        if not normalized:
            continue
        digits = "".join(character for character in normalized if character.isdigit())
        structured = any(character.isalpha() for character in normalized) or any(
            delimiter in normalized for delimiter in ("-", "_", "/", ".")
        )
        if not structured and len(digits) < 7:
            continue
        if normalized not in values:
            values.append(normalized)
        if len(values) >= max(1, int(maximum)):
            break
    return values


def _query_value_matches(
    cursor,
    project_id: str,
    query: str,
    sources: list[SpreadsheetSource],
) -> dict[str, dict[str, list[str]]]:
    """Ground exact query identifiers to source/column/value triples.

    The result is restricted to the already-authorized project catalog and all
    values are bound parameters. No approximate matching is allowed here: this
    function is a source-scoping safety signal, not a general search channel.
    """

    identifiers = _query_identifier_values(query)
    if not identifiers or not sources:
        return {}

    binds: dict[str, str] = {"project_id": str(project_id)}
    placeholders: list[str] = []
    for index, value in enumerate(identifiers):
        bind_name = f"query_identifier_{index}"
        binds[bind_name] = value
        placeholders.append(f":{bind_name}")

    cursor.execute(
        f"""
        SELECT DISTINCT r.document_id,
               r.sheet_name,
               NVL(r.table_id, ''),
               c.normalized_column_name,
               c.normalized_value
        FROM spreadsheet_rows r
        JOIN project_documents d
          ON d.id = r.document_id
         AND d.project_id = r.project_id
         AND LOWER(NVL(d.processing_status, 'failed')) = 'completed'
        JOIN spreadsheet_cells c
          ON c.row_id = r.id
         AND c.project_id = r.project_id
         AND c.document_id = r.document_id
        WHERE r.project_id = :project_id
          AND c.normalized_value IN ({', '.join(placeholders)})
        """,
        binds,
    )

    source_by_identity = {
        (
            str(source.document_id),
            str(source.sheet_name),
            str(source.table_id or ""),
        ): source
        for source in sources
    }
    matches: dict[str, dict[str, list[str]]] = {}
    for document_id, sheet_name, table_id, column_name, value in cursor.fetchall():
        source = source_by_identity.get(
            (
                str(document_id),
                str(sheet_name),
                str(table_id or ""),
            )
        )
        if source is None or column_name is None or value is None:
            continue
        normalized_column = str(column_name)
        normalized_value = str(value)
        values = matches.setdefault(source.key, {}).setdefault(
            normalized_column,
            [],
        )
        if normalized_value not in values:
            values.append(normalized_value)
    return matches


def _scope_catalogs_to_query_values(
    columns: list[SchemaColumn],
    sources: list[SpreadsheetSource],
    matches: dict[str, dict[str, list[str]]],
) -> tuple[list[SchemaColumn], list[SpreadsheetSource], list[str]]:
    """Create an isolated, query-local catalog for exact source matches.

    All matching sources are retained. This prevents an LLM from arbitrarily
    choosing one table when an identifier legitimately spans table partitions,
    while still shrinking the scope from the full project catalog.
    """

    matched_source_keys = [source.key for source in sources if source.key in matches]
    if not matched_source_keys:
        return columns, sources, []

    scoped_sources: list[SpreadsheetSource] = []
    for source in sources:
        if source.key not in matches:
            continue
        grounded_by_column = matches[source.key]
        cloned_profiles: dict[str, SchemaColumn] = {}
        for normalized, profile in source.profiles.items():
            grounded = grounded_by_column.get(normalized, [])
            samples = list(dict.fromkeys([*grounded, *profile.samples]))
            cloned_profiles[normalized] = replace(profile, samples=samples[:12])
        scoped_sources.append(
            replace(
                source,
                profiles=cloned_profiles,
                columns=set(source.columns),
            )
        )
    scoped_columns = _schema_for_source_keys(
        columns,
        scoped_sources,
        matched_source_keys,
    )
    return scoped_columns, scoped_sources, matched_source_keys


def _fetch_semantic_schema(cursor, project_id: str) -> list[SchemaColumn]:
    cursor.execute(
        """
        SELECT normalized_column_name,
               MIN(column_name),
               SUM(CASE WHEN normalized_value IS NOT NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN value_number IS NOT NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN value_date IS NOT NULL THEN 1 ELSE 0 END),
               SUM(
                   CASE
                       WHEN is_percentage = 1
                         OR DBMS_LOB.INSTR(value_text, '%') > 0
                         OR DBMS_LOB.INSTR(value_text, '٪') > 0
                       THEN 1 ELSE 0
                   END
               ),
               COUNT(DISTINCT normalized_value),
               COUNT(1)
        FROM spreadsheet_cells
        WHERE project_id = :project_id
          AND EXISTS (
              SELECT 1 FROM project_documents d
              WHERE d.id = spreadsheet_cells.document_id
                AND d.project_id = spreadsheet_cells.project_id
                AND LOWER(NVL(d.processing_status, 'failed')) = 'completed'
          )
        GROUP BY normalized_column_name
        ORDER BY normalized_column_name
        """,
        {"project_id": project_id},
    )
    max_columns = int(appConfig.get("text_to_sql_max_schema_columns", 500))
    columns = [
        SchemaColumn(
            normalized=str(row[0]),
            name=str(row[1] or row[0]),
            value_count=int(row[2] or 0),
            numeric_count=int(row[3] or 0),
            date_count=int(row[4] or 0),
            percent_count=int(row[5] or 0),
            distinct_count=int(row[6] or 0),
            total_rows=int(row[7] or 0),
        )
        for row in cursor.fetchall()
        if row[0] is not None
    ][:max_columns]
    if not columns:
        return []

    cursor.execute(
        """
        SELECT normalized_column_name, normalized_value
        FROM (
            SELECT normalized_column_name,
                   normalized_value,
                   ROW_NUMBER() OVER (
                       PARTITION BY normalized_column_name
                       ORDER BY normalized_value
                   ) AS sample_rank
            FROM (
                SELECT DISTINCT normalized_column_name, normalized_value
                FROM spreadsheet_cells
                WHERE project_id = :project_id
                  AND normalized_value IS NOT NULL
                  AND EXISTS (
                      SELECT 1 FROM project_documents d
                      WHERE d.id = spreadsheet_cells.document_id
                        AND d.project_id = spreadsheet_cells.project_id
                        AND LOWER(NVL(d.processing_status, 'failed')) = 'completed'
                  )
            )
        )
        WHERE sample_rank <= :max_samples
        ORDER BY normalized_column_name, sample_rank
        """,
        {
            "project_id": project_id,
            "max_samples": int(appConfig.get("text_to_sql_column_samples", 4)),
        },
    )
    samples_by_column: dict[str, list[str]] = {}
    for normalized_name, value in cursor.fetchall():
        if normalized_name is not None and value is not None:
            samples_by_column.setdefault(str(normalized_name), []).append(
                str(value)[:160]
            )
    for column in columns:
        column.samples = samples_by_column.get(column.normalized, [])
    return columns


def _stable_source_key(
    document_id: str,
    sheet_name: str,
    table_id: str,
) -> str:
    identity = json.dumps(
        [str(document_id), str(sheet_name), str(table_id)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return f"src_{digest}"


def _fetch_source_catalog(cursor, project_id: str) -> list[SpreadsheetSource]:
    cursor.execute(
        """
        SELECT r.document_id,
               MIN(d.filename),
               r.sheet_name,
               NVL(r.table_id, ''),
               c.normalized_column_name,
               MIN(c.column_name),
               SUM(CASE WHEN c.normalized_value IS NOT NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN c.value_number IS NOT NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN c.value_date IS NOT NULL THEN 1 ELSE 0 END),
               SUM(
                   CASE
                       WHEN c.is_percentage = 1
                         OR DBMS_LOB.INSTR(c.value_text, '%') > 0
                         OR DBMS_LOB.INSTR(c.value_text, '٪') > 0
                       THEN 1 ELSE 0
                   END
               ),
               COUNT(DISTINCT c.normalized_value),
               COUNT(1)
        FROM spreadsheet_rows r
        JOIN project_documents d
          ON d.id = r.document_id
         AND d.project_id = r.project_id
         AND LOWER(NVL(d.processing_status, 'failed')) = 'completed'
        LEFT JOIN spreadsheet_cells c
          ON c.row_id = r.id
         AND c.project_id = r.project_id
         AND c.document_id = r.document_id
        WHERE r.project_id = :project_id
        GROUP BY r.document_id,
                 r.sheet_name,
                 NVL(r.table_id, ''),
                 c.normalized_column_name
        ORDER BY MIN(d.filename),
                 r.document_id,
                 r.sheet_name,
                 NVL(r.table_id, ''),
                 c.normalized_column_name
        """,
        {"project_id": project_id},
    )

    grouped: dict[
        tuple[str, str, str, str],
        dict[str, SchemaColumn],
    ] = {}
    for row in cursor.fetchall():
        (
            document_id,
            filename,
            sheet_name,
            table_id,
            normalized_column,
            column_name,
            value_count,
            numeric_count,
            date_count,
            percent_count,
            distinct_count,
            total_rows,
        ) = row
        identity = (
            str(document_id),
            str(filename or document_id),
            str(sheet_name or "Sheet"),
            str(table_id or ""),
        )
        profiles = grouped.setdefault(identity, {})
        if normalized_column is None:
            continue
        normalized = str(normalized_column)
        profiles[normalized] = SchemaColumn(
            normalized=normalized,
            name=str(column_name or normalized),
            value_count=int(value_count or 0),
            numeric_count=int(numeric_count or 0),
            date_count=int(date_count or 0),
            percent_count=int(percent_count or 0),
            distinct_count=int(distinct_count or 0),
            total_rows=int(total_rows or 0),
        )

    sources = [
        SpreadsheetSource(
            key=_stable_source_key(document_id, sheet_name, table_id),
            document_id=document_id,
            filename=filename,
            sheet_name=sheet_name,
            table_id=table_id,
            columns=set(profiles),
            profiles=profiles,
        )
        for (document_id, filename, sheet_name, table_id), profiles in grouped.items()
    ]
    if not sources:
        return []

    # Outer SELECT references the subquery aliases directly; r/c are not in scope here.
    cursor.execute(
        """
        SELECT document_id,
               sheet_name,
               table_id,
               normalized_column_name,
               normalized_value
        FROM (
            SELECT r.document_id AS document_id,
                   r.sheet_name AS sheet_name,
                   NVL(r.table_id, '') AS table_id,
                   c.normalized_column_name AS normalized_column_name,
                   c.normalized_value AS normalized_value,
                   ROW_NUMBER() OVER (
                       PARTITION BY r.document_id,
                                    r.sheet_name,
                                    NVL(r.table_id, ''),
                                    c.normalized_column_name
                       ORDER BY c.normalized_value
                   ) AS sample_rank
            FROM spreadsheet_rows r
            JOIN project_documents d
              ON d.id = r.document_id
             AND d.project_id = r.project_id
             AND LOWER(NVL(d.processing_status, 'failed')) = 'completed'
            JOIN spreadsheet_cells c
              ON c.row_id = r.id
             AND c.project_id = r.project_id
             AND c.document_id = r.document_id
            WHERE r.project_id = :project_id
              AND c.normalized_value IS NOT NULL
        )
        WHERE sample_rank <= :max_samples
        ORDER BY document_id,
                 sheet_name,
                 table_id,
                 normalized_column_name,
                 sample_rank
        """,
        {
            "project_id": project_id,
            "max_samples": int(appConfig.get("text_to_sql_column_samples", 4)),
        },
    )
    samples: dict[tuple[str, str, str, str], list[str]] = {}
    for document_id, sheet_name, table_id, column_name, value in cursor.fetchall():
        key = (
            str(document_id),
            str(sheet_name or "Sheet"),
            str(table_id or ""),
            str(column_name),
        )
        samples.setdefault(key, []).append(str(value)[:160])

    for source in sources:
        for normalized, profile in source.profiles.items():
            profile.samples = samples.get(
                (
                    source.document_id,
                    source.sheet_name,
                    source.table_id,
                    normalized,
                ),
                [],
            )
    return sources


def _fetch_project_catalogs(
    cursor,
    project_id: str,
) -> tuple[list[SchemaColumn], list[SpreadsheetSource]]:
    cached = PROJECT_CATALOG_CACHE.get(project_id)
    if cached is not None:
        return cached
    columns = _fetch_semantic_schema(cursor, project_id)
    sources = _fetch_source_catalog(cursor, project_id) if columns else []
    PROJECT_CATALOG_CACHE.put(project_id, columns, sources)
    return columns, sources


def _schema_for_source_keys(
    global_columns: list[SchemaColumn],
    sources: list[SpreadsheetSource],
    source_keys: list[str],
) -> list[SchemaColumn]:
    if not source_keys:
        return global_columns
    selected_key_set = set(source_keys)
    selected = [source for source in sources if source.key in selected_key_set]
    if not selected:
        return []

    global_by_normalized = {column.normalized: column for column in global_columns}
    grouped: dict[str, list[SchemaColumn]] = {}
    for source in selected:
        for normalized, profile in source.profiles.items():
            grouped.setdefault(normalized, []).append(profile)

    result: list[SchemaColumn] = []
    for normalized, profiles in grouped.items():
        fallback = global_by_normalized.get(normalized)
        distinct_samples: list[str] = []
        for profile in profiles:
            for sample in profile.samples:
                if sample not in distinct_samples:
                    distinct_samples.append(sample)
        result.append(
            SchemaColumn(
                normalized=normalized,
                name=profiles[0].name
                if profiles
                else (fallback.name if fallback else normalized),
                value_count=sum(item.value_count for item in profiles),
                numeric_count=sum(item.numeric_count for item in profiles),
                date_count=sum(item.date_count for item in profiles),
                samples=distinct_samples[:8],
                percent_count=sum(item.percent_count for item in profiles),
                distinct_count=sum(item.distinct_count for item in profiles),
                total_rows=sum(item.total_rows for item in profiles),
                semantic_role=(fallback.semantic_role if fallback else "unknown"),
            )
        )
    return sorted(result, key=lambda item: item.normalized)


def _schema_prompt(
    columns: list[SchemaColumn],
    *,
    query: str | None = None,
) -> str:
    if not columns:
        return "[]"
    mentioned = {
        item.normalized
        for item in (_mentioned_columns(query or "", columns) if query else [])
    }

    def relevance(column: SchemaColumn) -> tuple[int, int, float, str]:
        return (
            int(column.normalized in mentioned),
            column.value_count,
            column.uniqueness_ratio,
            column.normalized,
        )

    limit = int(appConfig.get("text_to_sql_prompt_schema_columns", 120))
    prompt_columns = sorted(columns, key=relevance, reverse=True)[:limit]
    payload = [
        {
            "column": column.name,
            "normalized_column": column.normalized,
            "dominant_type": column.dominant_type,
            "semantic_role": str(column.semantic_role),
            "numeric_ratio": round(column.numeric_ratio, 3),
            "date_ratio": round(column.date_ratio, 3),
            "percent_ratio": round(column.percent_ratio, 3),
            "uniqueness_ratio": round(column.uniqueness_ratio, 3),
            "null_ratio": round(column.null_ratio, 3),
            "samples": column.samples[:8],
        }
        for column in prompt_columns
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _source_prompt(
    sources: list[SpreadsheetSource],
    *,
    query: str | None = None,
) -> str:
    if not sources:
        return "[]"
    normalized_query = _normalize(query or "")
    query_tokens = set(re.findall(r"\w+", normalized_query))

    def relevance(source: SpreadsheetSource) -> tuple[int, int, str]:
        labels = (source.filename, source.sheet_name, source.table_id)
        explicit = int(
            any(
                label and _literal_span(normalized_query, _normalize(label)) is not None
                for label in labels
            )
        )
        overlap = len(
            query_tokens
            & {
                token
                for column in source.columns
                for token in re.findall(r"\w+", column)
            }
        )
        return explicit, overlap, source.key

    limit = int(appConfig.get("text_to_sql_prompt_sources", 20))
    prompt_sources = sorted(sources, key=relevance, reverse=True)[:limit]
    payload = []
    for source in prompt_sources:
        payload.append(
            {
                "source_key": source.key,
                "filename": source.filename,
                "sheet": source.sheet_name,
                "table": source.table_id,
                "columns": sorted(source.columns),
                "high_uniqueness_columns": [
                    {
                        "column": profile.name,
                        "dominant_type": profile.dominant_type,
                        "uniqueness_ratio": round(profile.uniqueness_ratio, 3),
                    }
                    for profile in source.profiles.values()
                    if profile.value_count and profile.uniqueness_ratio >= 0.98
                ][:12],
            }
        )
    return json.dumps(payload, ensure_ascii=False, indent=2)
