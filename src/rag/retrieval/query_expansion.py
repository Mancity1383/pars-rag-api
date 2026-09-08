"""LLM-backed query expansion with a deterministic original-query fallback."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.config.logging import get_logger
from src.models.index import QueryVariations
from src.utils.language import detect_language_family
from src.utils.persian_normalizer import (
    clean_persian_query_variation,
    normalize_persian_text,
)

logger = get_logger(__name__)


class CrossLanguageQueries(BaseModel):
    queries: list[str] = Field(default_factory=list, max_length=2)


def generate_cross_language_queries(
    original_query: str,
    target_languages: list[str],
    *,
    llm_registry: dict[str, Any],
) -> list[str]:
    """Translate only on a language mismatch and always retain the original."""

    normalized_original = normalize_persian_text(original_query).strip()
    source_language = detect_language_family(normalized_original)
    targets = [
        language
        for language in dict.fromkeys(target_languages)
        if language in {"fa", "en"} and language != source_language
    ][:2]
    if not targets or source_language == "mixed":
        return [normalized_original]
    prompt = (
        "Translate the retrieval query into each requested target language. "
        "Preserve identifiers, proper nouns, numbers, operators and constraints exactly. "
        "Do not answer or expand the query. Return one query per target language, "
        f"in this order: {', '.join(targets)}.\nQuery: {original_query}"
    )
    try:
        structured = llm_registry["chat_llm"].with_structured_output(
            CrossLanguageQueries
        )
        result = structured.invoke(
            [
                SystemMessage(
                    content="You are a precise multilingual search-query translator."
                ),
                HumanMessage(content=prompt),
            ]
        )
        candidates = (
            result.queries
            if isinstance(result, CrossLanguageQueries)
            else result.get("queries", [])
        )
        queries = [normalized_original]
        for value in candidates[: len(targets)]:
            query = normalize_persian_text(str(value)).strip()
            if query and query not in queries:
                queries.append(query)
        return queries
    except Exception as exc:
        logger.warning("cross_language_expansion_failed_using_original", error=str(exc))
        return [normalized_original]


def generate_query_variations(
    original_query: str,
    num_queries: int = 3,
    *,
    llm_registry: dict[str, Any],
) -> list[str]:
    """Generate bounded same-language query variants for retrieval."""
    num_queries = max(1, min(10, num_queries))
    normalized_original = normalize_persian_text(original_query)
    if num_queries <= 1:
        return [normalized_original]

    requested_variations = num_queries - 1
    system_prompt = (
        f"Generate {requested_variations} alternative ways to phrase this "
        "search query for document retrieval.\n"
        "Use the exact same language as the input. Preserve search intent, "
        "identifiers, numbers, and constraints. "
        f"Return exactly {requested_variations} variations."
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Original query: {original_query}"),
    ]
    try:
        structured_llm = llm_registry["chat_llm"].with_structured_output(
            QueryVariations
        )
        result = structured_llm.invoke(messages)
        variations = [
            clean_persian_query_variation(query)
            for query in result.queries[:requested_variations]
        ]
        queries = [normalized_original]
        queries.extend(query for query in variations if query and query not in queries)
        logger.info(
            "query_variations_generated",
            requested=num_queries,
            generated=len(queries),
        )
        return queries
    except Exception as exc:
        logger.warning(
            "query_variation_generation_failed_using_original",
            error=str(exc),
        )
        return [normalized_original]
