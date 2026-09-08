"""Public language-aware code chunking facade.

Python uses recursive built-in AST segmentation; SQL uses SQLGlot's
dialect-aware AST. Unknown or damaged snippets use a bounded text fallback.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from src.rag.ingestion.code_chunk_models import CodeSegment as CodeSegment
from src.rag.ingestion.code_chunk_utils import make_fallback_segments, unwrap_code_fence
from src.rag.ingestion.python_code_chunking import (
    chunk_python_source,
    looks_like_python,
)
from src.rag.ingestion.sql_code_chunking import (
    chunk_sql_source,
    looks_like_sql,
    normalize_sql_dialect,
)

_PYTHON_HINTS = {"py", "pyw", "python", "python3"}
_SQL_HINTS = {
    "sql",
    "oracle",
    "plsql",
    "postgres",
    "postgresql",
    "mysql",
    "tsql",
    "mssql",
    "bigquery",
    "snowflake",
    "spark",
    "sqlite",
}


def normalize_code_language_hint(value: str | None) -> str | None:
    """Normalize language labels, MIME-like hints, and source extensions."""

    normalized = str(value or "").strip().casefold()
    if not normalized:
        return None
    extension = os.path.splitext(normalized)[1].lstrip(".")
    candidate = extension or normalized.rsplit("/", 1)[-1]
    if candidate in _PYTHON_HINTS:
        return "python"
    if candidate in _SQL_HINTS:
        return "sql"
    return candidate


def detect_code_language(code_text: str, hint: str | None = None) -> str:
    """Detect Python/SQL conservatively, preferring explicit source metadata."""

    explicit = normalize_code_language_hint(hint)
    if explicit in {"python", "sql"}:
        return explicit
    _body, fence_hint, _offset = unwrap_code_fence(code_text)
    fenced = normalize_code_language_hint(fence_hint)
    if fenced in {"python", "sql"}:
        return fenced

    python_signal = looks_like_python(code_text)
    sql_signal = looks_like_sql(code_text)
    if python_signal and not sql_signal:
        return "python"
    if sql_signal and not python_signal:
        return "sql"
    if python_signal:
        return "python"
    if sql_signal:
        return "sql"
    return "unknown"


def chunk_code(
    code_text: str,
    max_tokens: int,
    count_tokens_fn: Callable[[str], int],
    *,
    language_hint: str | None = None,
    sql_dialect: str = "oracle",
    source_name: str | None = None,
) -> list[CodeSegment]:
    """Dispatch code to a structural parser and enforce a hard token ceiling."""

    language = detect_code_language(code_text, language_hint)
    if language == "python":
        return chunk_python_source(
            code_text,
            max_tokens,
            count_tokens_fn,
            source_name=source_name,
            require_signal=False,
        )
    if language == "sql":
        dialect_hint = (
            language_hint
            if normalize_code_language_hint(language_hint) == "sql"
            else None
        )
        return chunk_sql_source(
            code_text,
            max_tokens,
            count_tokens_fn,
            dialect=normalize_sql_dialect(dialect_hint, sql_dialect),
            source_name=source_name,
        )
    return make_fallback_segments(
        code_text,
        language="unknown",
        symbol="<unknown>",
        max_tokens=max_tokens,
        count_tokens=count_tokens_fn,
        parse_status="unknown_language",
    )


def chunk_python_code(
    code_text: str,
    max_tokens: int,
    count_tokens_fn: Callable[[str], int],
) -> list[CodeSegment]:
    """Backward-compatible Python-only entry point."""

    return chunk_python_source(
        code_text,
        max_tokens,
        count_tokens_fn,
        require_signal=True,
    )


def chunk_sql_code(
    code_text: str,
    max_tokens: int,
    count_tokens_fn: Callable[[str], int],
    *,
    dialect: str = "oracle",
) -> list[CodeSegment]:
    """Public SQL-only entry point."""

    return chunk_sql_source(
        code_text,
        max_tokens,
        count_tokens_fn,
        dialect=dialect,
    )
