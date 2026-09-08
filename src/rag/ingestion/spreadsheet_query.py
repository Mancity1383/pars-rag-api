"""Deterministic query engine for relational spreadsheet evidence."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.spreadsheet_schema import ensure_spreadsheet_schema
from src.rag.ingestion.spreadsheet_type_converter import (
    _load_vocabulary_config,
    lemmatize_text,
)
from src.services.oracle_db import get_connection, sanitize_db_value
from src.utils.persian_normalizer import normalize_relational_text as _normalize
from src.utils.text_analysis import TEXT_ANALYZER

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[\w./:+-]+", re.UNICODE)
_IDENTIFIER_RE = re.compile(
    r"(?<!\w)(?=[A-Za-z0-9._/-]*\d)[A-Za-z0-9][A-Za-z0-9._/-]{2,}(?!\w)"
)
_STOPWORDS = TEXT_ANALYZER.stopwords

_VOCAB_CONFIG = _load_vocabulary_config()

_AGGREGATE_TERMS: dict[str, tuple[str, ...]] = (
    {
        key: tuple(values)
        for key, values in _VOCAB_CONFIG.get("aggregate_terms", {}).items()
    }
    if "aggregate_terms" in _VOCAB_CONFIG
    else {
        "avg": ("میانگین", "متوسط", "معدل", "average", "avg", "mean"),
        "sum": (
            "مبلغ کل",
            "درآمد کل",
            "فروش کل",
            "هزینه کل",
            "روی هم رفته",
            "در مجموع",
            "جمعاً",
            "مجموع",
            "جمع کل",
            "جمع",
            "sum",
            "total",
        ),
        "count": (
            "تعداد کل",
            "تعداد",
            "چند تا",
            "چند",
            "شمارش",
            "آمار",
            "count",
            "how many",
            "number of",
        ),
        "min": ("کمترین", "حداقل", "کف", "پایین ترین", "minimum", "min", "lowest"),
        "max": ("بیشترین", "حداکثر", "سقف", "بالاترین", "maximum", "max", "highest"),
    }
)

_LIST_TERMS: tuple[str, ...] = tuple(
    _VOCAB_CONFIG.get(
        "list_terms",
        (
            "همه",
            "تمام",
            "کلیه",
            "فهرست",
            "لیست",
            "پیدا کن",
            "نشان بده",
            "نمایش",
            "کدام",
            "all",
            "list",
            "find",
            "show",
        ),
    )
)

_GROUP_TERMS: tuple[str, ...] = tuple(
    _VOCAB_CONFIG.get(
        "group_terms",
        (
            "به تفکیک",
            "برای هر",
            "بر اساس",
            "برحسب",
            "گروه بندی",
            "group by",
            "per",
            "for each",
        ),
    )
)


@dataclass(frozen=True)
class ValueMatch:
    query_term: str
    mode: str
    pattern: str
    matched_values: tuple[str, ...] = ()


def _document_scope_sql(
    column: str,
    allowed_document_ids: list[str] | None,
    *,
    prefix: str,
) -> tuple[str, dict[str, Any]]:
    """Build a bounded ready-document predicate for one qualified column."""

    binds: dict[str, Any] = {}
    predicates = [
        "EXISTS (SELECT 1 FROM project_documents "
        f"{prefix}_pd WHERE {prefix}_pd.id = {column} "
        f"AND {prefix}_pd.project_id = :project_id "
        f"AND LOWER(NVL({prefix}_pd.processing_status, 'failed')) = 'completed')"
    ]
    if allowed_document_ids is not None:
        allowed = list(
            dict.fromkeys(str(value) for value in allowed_document_ids if value)
        )
        if not allowed:
            predicates.append("1 = 0")
        else:
            groups: list[str] = []
            for group_index, start in enumerate(range(0, len(allowed), 900)):
                placeholders: list[str] = []
                for offset, document_id in enumerate(allowed[start : start + 900]):
                    name = f"{prefix}_doc_{group_index}_{offset}"
                    binds[name] = document_id
                    placeholders.append(f":{name}")
                groups.append(f"{column} IN ({', '.join(placeholders)})")
            predicates.append("(" + " OR ".join(groups) + ")")
    return " AND " + " AND ".join(predicates), binds


def _query_tokens(query: str) -> list[str]:
    normalized = _normalize(query)
    quoted = [
        _normalize(match)
        for match in re.findall(r"[\"«](.*?)[\"»]", normalized)
        if _normalize(match)
    ]
    tokens = [
        token.strip("._-/")
        for token in _TOKEN_RE.findall(normalized)
        if (len(token.strip("._-/")) >= 2 or token.strip("._-/").isdigit())
        and token.strip("._-/") not in _STOPWORDS
    ]
    identifiers = [_normalize(value) for value in _IDENTIFIER_RE.findall(query)]
    result = []
    for token in quoted + identifiers + tokens:
        if token and token not in result:
            result.append(token[:2000])
    return result[:30]


def _aggregate_operation(query: str) -> str | None:
    normalized = _normalize(query)
    matches: list[tuple[int, str]] = []
    for operation, terms in _AGGREGATE_TERMS.items():
        for term in terms:
            if _contains_term(normalized, term):
                # Prefer the most specific signal.  This prevents a generic
                # token such as "کل" (sum vocabulary) from overriding the
                # stronger "تعداد" signal in "تعداد کل مشتریان".
                matches.append((len(_normalize(term)), operation))
    return max(matches, default=(0, None))[1]


def _contains_term(normalized_text: str, term: str) -> bool:
    normalized_term = _normalize(term)
    if not normalized_term:
        return False
    if " " in normalized_term:
        if normalized_term in normalized_text:
            return True
        return lemmatize_text(normalized_term) in lemmatize_text(normalized_text)

    if re.search(rf"(?<!\w){re.escape(normalized_term)}(?!\w)", normalized_text):
        return True

    lemmatized_text = lemmatize_text(normalized_text)
    lemmatized_term = lemmatize_text(normalized_term)
    return bool(
        re.search(rf"(?<!\w){re.escape(lemmatized_term)}(?!\w)", lemmatized_text)
    )


def _is_relational_lookup(query: str) -> bool:
    normalized = _normalize(query)
    return bool(_IDENTIFIER_RE.search(query)) or any(
        _contains_term(normalized, term) for term in _LIST_TERMS
    )


def _fetch_schema(
    cursor,
    project_id: str,
    allowed_document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    document_scope, scope_binds = _document_scope_sql(
        "c.document_id",
        allowed_document_ids,
        prefix="schema",
    )
    cursor.execute(
        """
        SELECT c.normalized_column_name, MIN(c.column_name) AS column_name,
               COUNT(*) AS value_count,
               SUM(CASE WHEN c.value_number IS NOT NULL THEN 1 ELSE 0 END)
                   AS numeric_count
        FROM spreadsheet_cells c
        WHERE c.project_id = :project_id
        """
        + document_scope
        + " GROUP BY c.normalized_column_name ORDER BY c.normalized_column_name",
        {"project_id": project_id, **scope_binds},
    )
    return [
        {
            "normalized": str(row[0]),
            "name": str(row[1]),
            "count": int(row[2]),
            "numeric_count": int(row[3] or 0),
        }
        for row in cursor.fetchall()
    ]


def _column_score(query: str, column: str) -> float:
    normalized_query = _normalize(query)
    normalized_column = _normalize(column)
    if not normalized_column:
        return 0.0
    score = 10.0 if normalized_column in normalized_query else 0.0
    query_tokens = set(_TOKEN_RE.findall(normalized_query))
    column_tokens = set(_TOKEN_RE.findall(normalized_column))
    score += 2.0 * len(query_tokens & column_tokens)
    score += len(normalized_column) / 1000.0
    return score


def _select_metric_and_group(
    query: str,
    schema: list[dict[str, Any]],
    operation: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    normalized = _normalize(query)
    numeric_candidates = [item for item in schema if item.get("numeric_count", 0) > 0]
    metric = None
    if operation != "count":
        ranked = sorted(
            numeric_candidates,
            key=lambda item: _column_score(query, item["normalized"]),
            reverse=True,
        )
        if ranked and _column_score(query, ranked[0]["normalized"]) > 0:
            metric = ranked[0]
    group = None
    if any(_normalize(term) in normalized for term in _GROUP_TERMS):
        ranked_groups = sorted(
            (
                item
                for item in schema
                if metric is None or item["normalized"] != metric["normalized"]
            ),
            key=lambda item: _column_score(query, item["normalized"]),
            reverse=True,
        )
        # The metric often also appears in the query. Prefer a column named
        # after the grouping marker's suffix when available.
        for marker in _GROUP_TERMS:
            marker_norm = _normalize(marker)
            if marker_norm in normalized:
                suffix = normalized.split(marker_norm, 1)[1]
                ranked_groups.sort(
                    key=lambda item: _column_score(suffix, item["normalized"]),
                    reverse=True,
                )
                break
        if ranked_groups and _column_score(query, ranked_groups[0]["normalized"]) > 0:
            group = ranked_groups[0]
    return metric, group


def _matching_value_terms(
    cursor,
    project_id: str,
    query: str,
    schema: list[dict[str, Any]],
    allowed_document_ids: list[str] | None = None,
) -> list[ValueMatch]:
    column_tokens = {
        token for item in schema for token in _TOKEN_RE.findall(item["normalized"])
    }
    terms = [
        token
        for token in _query_tokens(query)
        if token not in column_tokens and token not in _STOPWORDS
    ]
    if not terms:
        return []

    results: list[ValueMatch] = []
    document_scope, scope_binds = _document_scope_sql(
        "c.document_id",
        allowed_document_ids,
        prefix="values",
    )
    binds = {"project_id": project_id, **scope_binds}
    placeholders = []
    for index, term in enumerate(terms):
        key = f"value_{index}"
        binds[key] = term
        placeholders.append(f":{key}")
    cursor.execute(
        "SELECT DISTINCT c.normalized_value FROM spreadsheet_cells c "
        "WHERE c.project_id = :project_id "
        f"AND c.normalized_value IN ({', '.join(placeholders)})"
        + document_scope,
        binds,
    )
    present = {str(row[0]) for row in cursor.fetchall() if row[0] is not None}
    for term in terms:
        if term in present:
            results.append(
                ValueMatch(
                    query_term=term,
                    mode="exact",
                    pattern=term,
                    matched_values=(term,),
                )
            )

    missing_terms = [t for t in terms if t not in present and len(t) >= 4]
    if missing_terms:
        max_prefix_limit = max(
            1, min(int(appConfig.get("spreadsheet_max_prefix_results", 100)), 1000)
        )
        for term in missing_terms[:5]:
            escaped_term = term.replace("%", r"\%").replace("_", r"\_")
            cursor.execute(
                "SELECT DISTINCT c.normalized_value FROM spreadsheet_cells c "
                "WHERE c.project_id = :project_id "
                "AND c.normalized_value LIKE :prefix_term ESCAPE '\\' "
                + document_scope
                + f" FETCH FIRST {max_prefix_limit} ROWS ONLY",
                {
                    "project_id": project_id,
                    "prefix_term": f"{escaped_term}%",
                    **scope_binds,
                },
            )
            prefix_matches = tuple(
                str(r[0]) for r in cursor.fetchall() if r[0] is not None
            )
            if prefix_matches:
                results.append(
                    ValueMatch(
                        query_term=term,
                        mode="prefix",
                        pattern=f"{escaped_term}%",
                        matched_values=prefix_matches,
                    )
                )

    return results


def _row_filter_sql(
    project_id: str,
    value_matches: list[ValueMatch] | list[str],
    *,
    outer_row: str = "row_id",
    prefix: str = "filter",
) -> tuple[str, dict[str, Any]]:
    if not value_matches:
        return "", {}

    # Handle backward-compatible string list if passed
    matches: list[ValueMatch] = []
    for item in value_matches:
        if isinstance(item, ValueMatch):
            matches.append(item)
        else:
            matches.append(
                ValueMatch(query_term=str(item), mode="exact", pattern=str(item))
            )

    binds: dict[str, Any] = {f"{prefix}_project": project_id}
    sql_clauses = []

    for index, match in enumerate(matches):
        key = f"{prefix}_{index}"
        binds[key] = match.pattern
        if match.mode == "exact":
            clause = (
                f" AND EXISTS (SELECT 1 FROM spreadsheet_cells {prefix}_fc{index} "
                f"WHERE {prefix}_fc{index}.project_id = :{prefix}_project "
                f"AND {prefix}_fc{index}.row_id = {outer_row} "
                f"AND {prefix}_fc{index}.normalized_value = :{key})"
            )
        else:
            clause = (
                f" AND EXISTS (SELECT 1 FROM spreadsheet_cells {prefix}_fc{index} "
                f"WHERE {prefix}_fc{index}.project_id = :{prefix}_project "
                f"AND {prefix}_fc{index}.row_id = {outer_row} "
                f"AND {prefix}_fc{index}.normalized_value LIKE :{key} ESCAPE '\\')"
            )
        sql_clauses.append(clause)

    return "".join(sql_clauses), binds


def _source_citations(
    cursor,
    project_id: str,
    value_matches: list[ValueMatch],
    *,
    metric_column: str | None,
    allowed_document_ids: list[str] | None,
) -> list[dict]:
    if metric_column:
        relation = "spreadsheet_cells sc"
        row_id = "sc.row_id"
        document_id = "sc.document_id"
        sheet_index = "sc.sheet_index"
        sheet_name = "sc.sheet_name"
        row_number = "sc.row_number"
        metric_predicate = (
            " AND sc.normalized_column_name = :citation_metric_column "
            "AND sc.value_number IS NOT NULL"
        )
        metric_binds = {"citation_metric_column": metric_column}
    else:
        relation = "spreadsheet_rows sc"
        row_id = "sc.id"
        document_id = "sc.document_id"
        sheet_index = "sc.sheet_index"
        sheet_name = "sc.sheet_name"
        row_number = "sc.row_number"
        metric_predicate = ""
        metric_binds = {}

    row_filter, filter_binds = _row_filter_sql(
        project_id,
        value_matches,
        outer_row=row_id,
        prefix="citation",
    )
    document_scope, scope_binds = _document_scope_sql(
        document_id,
        allowed_document_ids,
        prefix="citation_scope",
    )
    cursor.execute(
        f"SELECT {document_id}, {sheet_index}, {sheet_name}, "
        f"MIN({row_number}), MAX({row_number}), COUNT(DISTINCT {row_id}) "
        f"FROM {relation} WHERE sc.project_id = :project_id"
        + metric_predicate
        + row_filter
        + document_scope
        + f" GROUP BY {document_id}, {sheet_index}, {sheet_name}",
        {
            "project_id": project_id,
            **metric_binds,
            **filter_binds,
            **scope_binds,
        },
    )
    citations = []
    for row in cursor.fetchall()[:50]:
        doc_id = str(row[0])
        sheet_idx = int(row[1])
        sheet_nm = str(row[2])

        # Fetch matched columns & sample matched values for enriched citation context
        sample_filter, sample_filter_binds = _row_filter_sql(
            project_id,
            value_matches,
            outer_row="sample.row_id",
            prefix="citation_sample",
        )
        cursor.execute(
            "SELECT DISTINCT sample.normalized_column_name, sample.normalized_value "
            "FROM spreadsheet_cells sample "
            "WHERE sample.project_id = :project_id "
            "AND sample.document_id = :doc_id "
            "AND sample.sheet_index = :sheet_idx "
            "AND sample.row_number BETWEEN :row_start AND :row_end "
            + sample_filter
            + " FETCH FIRST 10 ROWS ONLY",
            {
                "project_id": project_id,
                "doc_id": doc_id,
                "sheet_idx": sheet_idx,
                "row_start": int(row[3]),
                "row_end": int(row[4]),
                **sample_filter_binds,
            },
        )
        matched_rows = cursor.fetchall()
        matched_cols = sorted({str(r[0]) for r in matched_rows if r[0]})
        matched_vals = {str(r[0]): str(r[1]) for r in matched_rows if r[0] and r[1]}

        citations.append(
            {
                "document_id": doc_id,
                "page": sheet_idx,
                "sheet": sheet_nm,
                "row_start": int(row[3]),
                "row_end": int(row[4]),
                "matched_rows": int(row[5]),
                "matched_columns": matched_cols,
                "matched_values": matched_vals,
            }
        )
    return citations


def _aggregate_chunks(
    cursor,
    project_id: str,
    query: str,
    operation: str,
    schema: list[dict[str, Any]],
    allowed_document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    metric, group = _select_metric_and_group(query, schema, operation)
    if operation != "count" and metric is None:
        return []
    value_terms = _matching_value_terms(
        cursor,
        project_id,
        query,
        schema,
        allowed_document_ids,
    )
    _, filter_binds = _row_filter_sql(project_id, value_terms)
    citations = _source_citations(
        cursor,
        project_id,
        value_terms,
        metric_column=metric["normalized"] if metric else None,
        allowed_document_ids=allowed_document_ids,
    )
    if not citations:
        return []

    aggregate_sql = {
        "avg": "AVG(m.value_number)",
        "sum": "SUM(m.value_number)",
        "min": "MIN(m.value_number)",
        "max": "MAX(m.value_number)",
    }
    rows: list[tuple] = []
    if operation == "count":
        if group:
            scope_sql, scope_binds = _document_scope_sql(
                "g.document_id",
                allowed_document_ids,
                prefix="aggregate_group_count",
            )
            cursor.execute(
                "SELECT g.normalized_value, COUNT(DISTINCT g.row_id) "
                "FROM spreadsheet_cells g "
                "WHERE g.project_id = :project_id "
                "AND g.normalized_column_name = :group_column"
                + _row_filter_sql(
                    project_id,
                    value_terms,
                    outer_row="g.row_id",
                )[0]
                + scope_sql
                + " GROUP BY g.normalized_value ORDER BY g.normalized_value",
                {
                    "project_id": project_id,
                    "group_column": group["normalized"],
                    **filter_binds,
                    **scope_binds,
                },
            )
            rows = cursor.fetchall()
        else:
            scope_sql, scope_binds = _document_scope_sql(
                "r.document_id",
                allowed_document_ids,
                prefix="aggregate_row_count",
            )
            cursor.execute(
                "SELECT COUNT(DISTINCT r.id) FROM spreadsheet_rows r "
                "WHERE r.project_id = :project_id"
                + _row_filter_sql(
                    project_id,
                    value_terms,
                    outer_row="r.id",
                )[0]
                + scope_sql,
                {"project_id": project_id, **filter_binds, **scope_binds},
            )
            rows = [(None, cursor.fetchone()[0])]
    elif group:
        scope_sql, scope_binds = _document_scope_sql(
            "m.document_id",
            allowed_document_ids,
            prefix="aggregate_group_metric",
        )
        cursor.execute(
            "SELECT g.normalized_value, "
            + aggregate_sql[operation]
            + ", COUNT(m.value_number) "
            "FROM spreadsheet_cells m "
            "JOIN spreadsheet_cells g ON g.row_id = m.row_id "
            "AND g.project_id = m.project_id "
            "AND g.document_id = m.document_id "
            "WHERE m.project_id = :project_id "
            "AND m.normalized_column_name = :metric_column "
            "AND m.value_number IS NOT NULL "
            "AND g.normalized_column_name = :group_column"
            + _row_filter_sql(
                project_id,
                value_terms,
                outer_row="m.row_id",
            )[0]
            + scope_sql
            + " GROUP BY g.normalized_value ORDER BY g.normalized_value",
            {
                "project_id": project_id,
                "metric_column": metric["normalized"],
                "group_column": group["normalized"],
                **filter_binds,
                **scope_binds,
            },
        )
        rows = cursor.fetchall()
    else:
        scope_sql, scope_binds = _document_scope_sql(
            "m.document_id",
            allowed_document_ids,
            prefix="aggregate_metric",
        )
        cursor.execute(
            "SELECT " + aggregate_sql[operation] + ", COUNT(m.value_number) "
            "FROM spreadsheet_cells m "
            "WHERE m.project_id = :project_id "
            "AND m.normalized_column_name = :metric_column "
            "AND m.value_number IS NOT NULL"
            + _row_filter_sql(
                project_id,
                value_terms,
                outer_row="m.row_id",
            )[0]
            + scope_sql,
            {
                "project_id": project_id,
                "metric_column": metric["normalized"],
                **filter_binds,
                **scope_binds,
            },
        )
        fetched = cursor.fetchone()
        rows = [(None, fetched[0], fetched[1])] if fetched else []

    operation_label = {
        "avg": "average",
        "sum": "sum",
        "min": "minimum",
        "max": "maximum",
        "count": "count",
    }[operation]
    filter_labels = [match.query_term for match in value_terms]
    lines = [
        "[RELATIONAL RESULT]",
        f"Operation: {operation_label}",
        f"Metric column: {metric['name'] if metric else 'rows'}",
        f"Filters: {', '.join(filter_labels) if filter_labels else 'none'}",
    ]
    if group:
        lines.append(f"Grouped by: {group['name']}")
    for row in rows[:200]:
        if group:
            group_value = sanitize_db_value(row[0])
            result_value = sanitize_db_value(row[1])
            count = sanitize_db_value(row[2]) if len(row) > 2 else result_value
            lines.append(
                f"{group['name']}={group_value}; result={result_value}; "
                f"matched_numeric_rows={count}"
            )
        else:
            result_value = sanitize_db_value(row[1])
            count = sanitize_db_value(row[2]) if len(row) > 2 else result_value
            lines.append(f"result={result_value}; matched_rows={count}")
    first = citations[0]
    return [
        {
            "id": f"relational-aggregate-{uuid.uuid4()}",
            "document_id": first["document_id"],
            "content": "\n".join(lines),
            "page_number": first["page"],
            "type": ["text", "table", "relational", "calculated"],
            "original_content": {
                "text": "\n".join(lines),
                "relational_citations": citations,
                "query_plan": {
                    "operation": operation,
                    "metric": metric["name"] if metric else None,
                    "group_by": group["name"] if group else None,
                    "filters": [asdict(match) for match in value_terms],
                },
            },
            "_relational_priority": 100,
        }
    ]


def _lookup_chunks(
    cursor,
    project_id: str,
    query: str,
    schema: list[dict[str, Any]],
    limit: int,
    allowed_document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    value_terms = _matching_value_terms(
        cursor,
        project_id,
        query,
        schema,
        allowed_document_ids,
    )
    if not value_terms:
        return []
    row_filter, filter_binds = _row_filter_sql(
        project_id,
        value_terms,
        outer_row="r.id",
        prefix="lookup",
    )
    binds: dict[str, Any] = {
        "project_id": project_id,
        "row_limit": limit,
        **filter_binds,
    }
    scope_sql, scope_binds = _document_scope_sql(
        "r.document_id",
        allowed_document_ids,
        prefix="lookup_scope",
    )
    binds.update(scope_binds)
    matching_rows_sql = (
        "SELECT r.id AS row_id FROM spreadsheet_rows r "
        "WHERE r.project_id = :project_id" + row_filter + scope_sql
    )
    count_binds = {key: value for key, value in binds.items() if key != "row_limit"}
    cursor.execute(
        f"SELECT COUNT(*) FROM ({matching_rows_sql})",
        count_binds,
    )
    total_matches = int(cursor.fetchone()[0])
    if total_matches == 0:
        return []
    cursor.execute(
        "SELECT row_id FROM ("
        + matching_rows_sql
        + " ORDER BY row_id) WHERE ROWNUM <= :row_limit",
        binds,
    )
    row_ids = [str(row[0]) for row in cursor.fetchall()]
    row_binds = {}
    row_placeholders = []
    for index, row_id in enumerate(row_ids):
        key = f"row_{index}"
        row_binds[key] = row_id
        row_placeholders.append(f":{key}")

    value_binds: dict[str, Any] = {}
    value_predicates: list[str] = []
    for index, match in enumerate(value_terms):
        key = f"matched_value_{index}"
        value_binds[key] = match.pattern
        if match.mode == "prefix":
            value_predicates.append(
                f"normalized_value LIKE :{key} ESCAPE '\\'"
            )
        else:
            value_predicates.append(f"normalized_value = :{key}")
    cursor.execute(
        "SELECT row_id, cell_reference FROM spreadsheet_cells "
        f"WHERE row_id IN ({', '.join(row_placeholders)}) "
        f"AND ({' OR '.join(value_predicates)})",
        {
            **row_binds,
            **value_binds,
        },
    )
    matched_cells: dict[str, list[str]] = {}
    for row_id, cell_reference in cursor.fetchall():
        matched_cells.setdefault(str(row_id), []).append(str(cell_reference))

    cursor.execute(
        "SELECT id, document_id, sheet_index, sheet_name, row_number, row_data "
        "FROM spreadsheet_rows "
        f"WHERE id IN ({', '.join(row_placeholders)}) "
        "ORDER BY document_id, sheet_index, row_number",
        row_binds,
    )
    chunks = []
    for (
        row_id,
        document_id,
        sheet_index,
        sheet_name,
        row_number,
        row_data,
    ) in cursor.fetchall():
        parsed = sanitize_db_value(row_data)
        if not isinstance(parsed, dict):
            try:
                parsed = json.loads(str(parsed))
            except Exception:
                parsed = {"value": str(parsed)}
        fields = "; ".join(
            f"{key}: {value if value not in (None, '') else '[MISSING]'}"
            for key, value in parsed.items()
        )
        content = f"[TABLE: {sheet_name}]\n[ROW {int(row_number)}] {fields}"
        if not chunks:
            content = (
                "[RELATIONAL LOOKUP]\n"
                f"Matched rows total: {total_matches}; "
                f"returned rows: {len(row_ids)}\n" + content
            )
        chunks.append(
            {
                "id": f"relational-row-{row_id}",
                "document_id": str(document_id),
                "content": content,
                "page_number": int(sheet_index),
                "type": ["text", "table", "relational"],
                "original_content": {
                    "text": content,
                    "relational_citations": [
                        {
                            "document_id": str(document_id),
                            "page": int(sheet_index),
                            "sheet": str(sheet_name),
                            "row": int(row_number),
                            "cells": matched_cells.get(str(row_id), []),
                        }
                    ],
                    "result_set": {
                        "total_matches": total_matches,
                        "returned_rows": len(row_ids),
                        "complete": total_matches <= len(row_ids),
                        "filters": [asdict(match) for match in value_terms],
                    },
                },
                "_relational_priority": 50,
            }
        )
    return chunks


def retrieve_spreadsheet_relational_chunks(
    project_id: str,
    query: str,
    allowed_document_ids: list[str] | None = None,
    *,
    limit: int = 40,
) -> list[dict[str, Any]]:
    """Return deterministic Oracle evidence when a query is relational."""
    operation = _aggregate_operation(query)
    if operation is None and not _is_relational_lookup(query):
        return []
    ensure_spreadsheet_schema()
    connection = get_connection()
    cursor = connection.cursor()
    try:
        allowed = (
            None
            if allowed_document_ids is None
            else list(
                dict.fromkeys(
                    str(value) for value in allowed_document_ids if value
                )
            )
        )
        if allowed_document_ids is not None and not allowed:
            return []
        # All catalog, matching, aggregate and citation reads below observe one
        # Oracle snapshot, preventing old/new spreadsheet batches from mixing.
        cursor.execute("SET TRANSACTION READ ONLY")
        schema = _fetch_schema(cursor, project_id, allowed)
        if not schema:
            return []
        if operation:
            chunks = _aggregate_chunks(
                cursor,
                project_id,
                query,
                operation,
                schema,
                allowed,
            )
            if chunks:
                logger.info(
                    "spreadsheet_aggregate_retrieved",
                    project_id=project_id,
                    operation=operation,
                )
                return chunks
        chunks = _lookup_chunks(
            cursor,
            project_id,
            query,
            schema,
            limit,
            allowed,
        )
        logger.info(
            "spreadsheet_relational_rows_retrieved",
            project_id=project_id,
            row_count=len(chunks),
        )
        return chunks
    finally:
        cursor.close()
        connection.close()
