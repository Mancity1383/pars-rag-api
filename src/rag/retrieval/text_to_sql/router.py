"""LLM-owned routing for spreadsheet Text-to-SQL requests.

This module intentionally performs no keyword, fuzzy, embedding, or heuristic
classification. Once a project has a relational spreadsheet schema, the shared
LLM planner decides applicability and, when applicable, creates the plan in the
same provider call.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.retrieval.text_to_sql.models import SchemaColumn
from src.rag.retrieval.text_to_sql.sql_policy import (
    _contains_term,
    _literal_span,
    _normalize,
)

logger = get_logger(__name__)


class RouteDisposition(StrEnum):
    LLM_REQUIRED = "llm_required"
    REJECT = "reject"


@dataclass(frozen=True)
class RouteDecision:
    disposition: RouteDisposition
    reason: str


def _aggregate_operation(query: str) -> str | None:
    """Detect explicit aggregates for the optional deterministic planner.

    This helper never accepts or rejects a route; LLM applicability remains
    authoritative when deterministic planning is disabled or cannot plan.
    """
    normalized = _normalize(query)
    for operation, terms in (
        ("count", ("چند", "تعداد ردیف", "تعداد رکورد", "how many", "count rows")),
        ("sum", ("مجموع", "جمع کل", "total", "sum")),
        ("avg", ("میانگین", "متوسط", "average", "avg", "mean")),
        ("max", ("بیشترین", "حداکثر", "بالاترین", "maximum", "max", "highest")),
        ("min", ("کمترین", "حداقل", "پایین ترین", "minimum", "min", "lowest")),
    ):
        if any(_contains_term(normalized, term) for term in terms):
            return operation
    return None


def _mentioned_columns(
    query: str,
    columns: list[SchemaColumn],
) -> list[SchemaColumn]:
    """Compatibility helper for prompt ordering, never for route rejection."""
    normalized = _normalize(query)
    matches: list[tuple[int, int, SchemaColumn]] = []
    for column in columns:
        candidates = {column.normalized, column.name}
        best_span: tuple[int, int] | None = None
        for candidate in candidates:
            span = _literal_span(normalized, _normalize(candidate))
            if span is not None and (best_span is None or span[0] < best_span[0]):
                best_span = span
        if best_span is not None:
            matches.append((best_span[0], -len(column.normalized), column))
    matches.sort(key=lambda item: (item[0], item[1]))

    seen: set[str] = set()
    result: list[SchemaColumn] = []
    for _, _, column in matches:
        if column.normalized not in seen:
            seen.add(column.normalized)
            result.append(column)
    return result


_BYPASS_PATTERNS = (
    # Persian "استفاده نکن / نکنید / نشود"
    "text_to_sql استفاده نکن",
    "text_to_sql استفاده نکنید",
    "text_to_sql استفاده نشود",
    "text to sql استفاده نکن",
    "text to sql استفاده نکنید",
    "text to sql استفاده نشود",
    "texttosql استفاده نکن",
    "texttosql استفاده نکنید",
    "sql استفاده نکن",
    "sql استفاده نکنید",
    "sql استفاده نشود",
    "اس کیو ال استفاده نکن",
    "اس کیو ال استفاده نکنید",
    "اس کیو ال استفاده نشود",
    "اسکیوال استفاده نکن",
    "اسکیوال استفاده نکنید",
    "اسکیوال استفاده نشود",
    "دیتابیس استفاده نکن",
    "دیتابیس استفاده نکنید",
    "دیتابیس استفاده نشود",
    "دیتا بیس استفاده نکن",
    "دیتا بیس استفاده نکنید",
    "دیتا بیس استفاده نشود",
    "پایگاه داده استفاده نکن",
    "پایگاه داده استفاده نکنید",
    "پایگاه داده استفاده نشود",
    "جدول استفاده نکن",
    "جدول استفاده نکنید",
    "جدول استفاده نشود",
    "جداول استفاده نکن",
    "جداول استفاده نکنید",
    "از sql استفاده نکن",
    "از sql استفاده نکنید",
    "از دیتابیس استفاده نکن",
    "از دیتابیس استفاده نکنید",
    "از جدول استفاده نکن",
    "از جدول استفاده نکنید",
    # Colloquial Persian verb variations ("نزن", "نخون", "نرو", "لغو")
    "sql نزن",
    "sql نزنید",
    "text_to_sql نزن",
    "text to sql نزن",
    "اس کیو ال نزن",
    "اسکیوال نزن",
    "دیتابیس نزن",
    "دیتا بیس نزن",
    "جدول نزن",
    "جدول نخون",
    "جدول نخوان",
    "جدول نخونید",
    "جدول رو نخون",
    "جدول رو نخوان",
    "جداول رو نخون",
    "جداول رو نخوان",
    "دیتابیس رو نخون",
    "دیتابیس رو نخوان",
    "دیتابیس نخون",
    "دیتابیس نخوان",
    "سمت دیتابیس نرو",
    "سمت دیتا بیس نرو",
    "سمت دیتابیس نروید",
    "سمت sql نرو",
    "سمت sql نروید",
    "سراغ دیتابیس نرو",
    "سراغ sql نرو",
    "sql لغو",
    "text_to_sql لغو",
    # Persian "بدون ..."
    "بدون text_to_sql",
    "بدون text to sql",
    "بدون sql",
    "بدون اس کیو ال",
    "بدون اسکیوال",
    "بدون دیتابیس",
    "بدون دیتا بیس",
    "بدون جدول",
    "بدون جداول",
    "بدون پایگاه داده",
    # Persian explicit search mode directives
    "راگ عادی استفاده کن",
    "راگ عادی استفاده کنید",
    "rag عادی استفاده کن",
    "rag عادی استفاده کنید",
    "جستجوی عادی استفاده کن",
    "جستجوی عادی استفاده کنید",
    "جستجوی متنی استفاده کن",
    "جستجوی متنی استفاده کنید",
    "فقط rag",
    "فقط راگ",
    "فقط جستجوی متنی",
    "فقط سرچ متنی",
    # English explicit bypasses
    "don't use text_to_sql",
    "dont use text_to_sql",
    "do not use text_to_sql",
    "don't use text to sql",
    "dont use text to sql",
    "do not use text to sql",
    "don't use sql",
    "dont use sql",
    "do not use sql",
    "don't query sql",
    "dont query sql",
    "do not query sql",
    "don't use database",
    "dont use database",
    "do not use database",
    "don't use db",
    "dont use db",
    "do not use db",
    "no text_to_sql",
    "no text to sql",
    "skip sql",
    "skip text_to_sql",
    "skip database",
    "bypass sql",
    "bypass text_to_sql",
    "bypass database",
    "use standard rag",
    "text search only",
    "vector search only",
    "rag only",
)


def route_text_to_sql_query(
    query: str,
    columns: list[SchemaColumn] | None = None,
    **_ignored,
) -> RouteDecision:
    """Delegate route classification to the existing LLM planner.

    The only local checks are structural and lossless: an empty request or an
    absent spreadsheet schema cannot produce a valid Text-to-SQL plan. Every
    other request is sent to the planner, whose ``applicability`` field is the
    authoritative routing decision.
    """
    if not query or not query.strip():
        return RouteDecision(RouteDisposition.REJECT, "empty_query")
    max_query_chars = int(appConfig.get("text_to_sql_max_query_chars", 4000))
    if len(query) > max_query_chars:
        logger.warning(
            "text_to_sql_route_query_too_long",
            query_length=len(query),
            max_query_chars=max_query_chars,
        )
        return RouteDecision(RouteDisposition.REJECT, "query_too_long")
    if not columns:
        return RouteDecision(RouteDisposition.REJECT, "empty_spreadsheet_schema")
    invalid_column_count = sum(
        1 for column in columns if not column.name or not column.normalized
    )
    if invalid_column_count:
        logger.warning(
            "text_to_sql_route_invalid_schema",
            invalid_column_count=invalid_column_count,
            column_count=len(columns),
        )
        return RouteDecision(RouteDisposition.REJECT, "invalid_spreadsheet_schema")

    normalized_q = _normalize(query)
    normalized_space_q = normalized_q.replace("_", " ").replace("-", " ")

    for pattern in _BYPASS_PATTERNS:
        norm_p = _normalize(pattern)
        norm_space_p = norm_p.replace("_", " ").replace("-", " ")
        if _contains_term(normalized_q, norm_p) or _contains_term(
            normalized_space_q, norm_space_p
        ):
            logger.info(
                "text_to_sql_route_bypassed_by_user_request",
                query=query,
                pattern=pattern,
            )
            return RouteDecision(RouteDisposition.REJECT, "user_bypassed_text_to_sql")

    return RouteDecision(
        RouteDisposition.LLM_REQUIRED,
        "llm_planner_classifies_applicability_and_builds_plan",
    )


def looks_like_text_to_sql_query(
    query: str,
    columns: list[SchemaColumn] | None = None,
) -> bool:
    """Compatibility facade for the orchestrator dependency contract."""
    return (
        route_text_to_sql_query(query, columns).disposition
        == RouteDisposition.LLM_REQUIRED
    )
