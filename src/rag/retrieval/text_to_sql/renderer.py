"""Language-aware markdown rendering for Text-to-SQL results."""

from __future__ import annotations

import re
from typing import Any, Iterable

from src.rag.retrieval.text_to_sql.models import (
    CompiledQuery,
    SchemaColumn,
    SpreadsheetSource,
    TextToSQLPlan,
)


def _is_persian(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06ff]", text or ""))


def _compress_row_numbers(row_indices: Iterable[int]) -> list[list[int]]:
    values = sorted({int(value) for value in row_indices if value is not None})
    if not values:
        return []
    ranges: list[list[int]] = []
    start = end = values[0]
    for value in values[1:]:
        if value == end + 1:
            end = value
        else:
            ranges.append([start, end])
            start = end = value
    ranges.append([start, end])
    return ranges


def _escape_markdown_cell(value: Any) -> str:
    rendered = "" if value is None else str(value)
    return (
        rendered.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r", " ")
        .replace("\n", "<br>")
    )


def _render_table(
    rows: list[dict[str, Any]],
    columns: list[str] | None = None,
    *,
    max_rows: int = 50,
) -> str:
    if not rows:
        return ""
    keys = columns or list(rows[0])
    visible_keys = [
        key
        for key in keys
        if not str(key).startswith("_")
        and str(key).upper()
        not in {
            "ROW_ID",
            "DOCUMENT_ID",
            "ROW_NUMBER",
            "RIGHT_DOCUMENT_ID",
            "RIGHT_ROW_NUMBER",
        }
    ]
    if not visible_keys:
        visible_keys = keys

    lines = [
        "| " + " | ".join(_escape_markdown_cell(key) for key in visible_keys) + " |",
        "| " + " | ".join("---" for _ in visible_keys) + " |",
    ]
    for row in rows[:max_rows]:
        lines.append(
            "| "
            + " | ".join(_escape_markdown_cell(row.get(key)) for key in visible_keys)
            + " |"
        )
    return "\n".join(lines)


def _render_result(
    query: str,
    compiled: CompiledQuery,
    rows: list[dict[str, Any]],
    citations: list[dict[str, Any]],
) -> str:
    persian = _is_persian(query)
    empty_aggregate = bool(
        compiled.is_aggregate
        and compiled.matched_source_rows == 0
        and rows
        and all(value is None for row in rows for value in row.values())
    )
    if not rows or empty_aggregate:
        if persian:
            return (
                "### پاسخ تحلیلی (Text-to-SQL)\n\n"
                "پرس‌وجو با موفقیت اجرا شد، اما هیچ ردیف منطبقی پیدا نشد."
            )
        return (
            "### Analytical result (Text-to-SQL)\n\n"
            "The query executed successfully, but no matching rows were found."
        )

    title = (
        "### پاسخ تحلیلی (Text-to-SQL)"
        if persian
        else "### Analytical result (Text-to-SQL)"
    )
    total_result_rows = (
        compiled.total_result_rows
        if compiled.total_result_rows is not None
        else len(rows)
    )
    result_count_text = (
        f"تعداد کل ردیف‌های نتیجه: **{total_result_rows}**"
        if persian
        else f"Total result rows: **{total_result_rows}**"
    )
    parts = [title, "", result_count_text]
    if len(rows) != total_result_rows:
        parts.append(
            f"ردیف‌های نمایش‌داده‌شده: **{len(rows)}**"
            if persian
            else f"Displayed rows: **{len(rows)}**"
        )
    matched_source_rows = compiled.matched_source_rows or sum(
        int(citation.get("matched_rows") or 0) for citation in citations
    )
    if matched_source_rows and matched_source_rows != len(rows):
        parts.extend(
            [
                (
                    f"ردیف‌های منطبق در داده منبع: **{matched_source_rows}**"
                    if persian
                    else f"Matching source rows: **{matched_source_rows}**"
                )
            ]
        )
    parts.extend(["", _render_table(rows)])
    if compiled.result_truncated:
        parts.extend(
            [
                "",
                "نتیجه به سقف تعیین‌شده محدود شده است."
                if persian
                else "The result was truncated to the configured limit.",
            ]
        )
    if citations:
        parts.extend(
            [
                "",
                f"منابع داده: **{len(citations)}**"
                if persian
                else f"Data sources: **{len(citations)}**",
            ]
        )
    return "\n".join(parts)


def _source_clarification_chunk(
    query: str,
    sources: list[SpreadsheetSource],
    *,
    detail: str | None = None,
    reason: str = "ambiguous_sources",
) -> list[dict[str, Any]]:
    persian = _is_persian(query)
    source_lines = [
        f"- **{source.filename}** — {source.sheet_name}"
        + (f" — {source.table_id}" if source.table_id else "")
        for source in sources
    ]
    if persian:
        message = detail or "لطفاً فایل، شیت یا جدول موردنظر را مشخص کنید."
        content = "### نیاز به شفاف‌سازی\n\n" + message
        if source_lines:
            content += "\n\nمنابع قابل انتخاب:\n" + "\n".join(source_lines)
    else:
        message = detail or "Please specify the file, sheet, or table to query."
        content = "### Clarification required\n\n" + message
        if source_lines:
            content += "\n\nAvailable sources:\n" + "\n".join(source_lines)

    return [
        {
            "id": "text-to-sql-clarification",
            "document_id": None,
            "content": content,
            "page_number": 1,
            "type": ["text", "text-to-sql", "clarification"],
            "original_content": {
                "text": content,
                "text_to_sql": {
                    "clarification_required": True,
                    "reason": reason,
                    "choices": [source.key for source in sources],
                },
            },
            "_relational_priority": 120,
        }
    ]


def _schema_result_chunk(
    query: str,
    plan: TextToSQLPlan,
    columns: list[SchemaColumn],
    sources: list[SpreadsheetSource],
) -> list[dict[str, Any]]:
    """Render catalog metadata without executing a row-level SQL query."""

    selected_keys = set(plan.source_keys)
    selected_sources = [
        source for source in sources if not selected_keys or source.key in selected_keys
    ]
    persian = _is_persian(query)
    lines = [
        "### ساختار داده‌های جدولی" if persian else "### Tabular data schema",
        "",
    ]
    if selected_sources:
        for source in selected_sources:
            title = f"**{source.filename} — {source.sheet_name}**"
            if source.table_id:
                title += f" — `{source.table_id}`"
            source_columns = [
                profile.name
                for profile in sorted(
                    source.profiles.values(),
                    key=lambda item: item.normalized,
                )
            ] or sorted(source.columns)
            lines.extend(
                [
                    title,
                    ", ".join(f"`{name}`" for name in source_columns),
                    "",
                ]
            )
    else:
        lines.extend(
            [
                ("ستون‌های موجود: " if persian else "Available columns: ")
                + ", ".join(f"`{column.name}`" for column in columns),
                "",
            ]
        )

    citations = [
        {
            "document_id": source.document_id,
            "page": 1,
            "sheet": source.sheet_name,
            "table": source.table_id,
        }
        for source in selected_sources
    ]
    content = "\n".join(lines).rstrip()
    first_citation = citations[0] if citations else {}
    return [
        {
            "id": "text-to-sql-schema",
            "document_id": first_citation.get("document_id"),
            "content": content,
            "page_number": 1,
            "type": ["text", "table", "relational", "schema", "text-to-sql"],
            "original_content": {
                "text": content,
                "relational_citations": citations,
                "text_to_sql": {
                    "schema_only": True,
                    "plan": plan.model_dump(),
                },
            },
            "_relational_priority": 120,
        }
    ]
