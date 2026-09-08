"""Typed metadata filters and bounded source-priority scoring."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Iterable

from src.utils.persian_normalizer import normalize_search_text

SOURCE_PRIORITY_MAX_EFFECT = 0.15


def json_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def _normalized_set(values: Iterable[Any]) -> set[str]:
    return {
        normalize_search_text(value)
        for value in values
        if str(value).strip()
    }


def _parse_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def filter_documents(
    documents: Iterable[dict[str, Any]], filters: dict[str, Any]
) -> list[dict[str, Any]]:
    """Apply document-level filters before loading embeddings."""

    ids = _normalized_set(filters.get("document_ids") or [])
    file_types = _normalized_set(filters.get("file_types") or [])
    source_types = _normalized_set(filters.get("source_types") or [])
    required_tags = _normalized_set(filters.get("tags") or [])
    created_from = _parse_datetime(filters.get("created_from"))
    created_to = _parse_datetime(filters.get("created_to"))
    accepted: list[dict[str, Any]] = []
    for document in documents:
        metadata = json_mapping(document.get("auto_metadata"))
        if ids and str(document.get("id", "")).casefold() not in ids:
            continue
        if (
            file_types
            and str(document.get("file_type", "")).casefold() not in file_types
        ):
            continue
        if (
            source_types
            and str(document.get("source_type", "")).casefold() not in source_types
        ):
            continue
        tags = _normalized_set(metadata.get("tags") or [])
        if required_tags and not required_tags.issubset(tags):
            continue
        created_at = _parse_datetime(document.get("created_at"))
        if created_from and (not created_at or created_at < created_from):
            continue
        if created_to and (not created_at or created_at > created_to):
            continue
        accepted.append(document)
    return accepted


def filter_chunks(
    chunks: Iterable[dict[str, Any]], filters: dict[str, Any]
) -> list[dict[str, Any]]:
    """Apply generated chunk metadata and TOC filters after candidate retrieval."""

    languages = _normalized_set(filters.get("languages") or [])
    content_types = _normalized_set(filters.get("content_types") or [])
    section_prefix = normalize_search_text(filters.get("section_prefix"))
    accepted: list[dict[str, Any]] = []
    for chunk in chunks:
        if chunk.get("is_enabled") is False or chunk.get("is_enabled") == 0:
            continue
        metadata = json_mapping(chunk.get("auto_metadata"))
        language = str(metadata.get("language") or "unknown").casefold()
        raw_types = chunk.get("type")
        types = (
            json_list(raw_types) if isinstance(raw_types, str) else (raw_types or [])
        )
        type_values = _normalized_set([*types, metadata.get("content_type", "")])
        section = normalize_search_text(chunk.get("section_path"))
        if languages and language not in languages:
            continue
        if content_types and not (content_types & type_values):
            continue
        if section_prefix and not section.startswith(section_prefix):
            continue
        accepted.append(chunk)
    return accepted


def apply_source_priority(
    chunks: Iterable[dict[str, Any]],
    priorities: dict[str, float],
    *,
    enabled: bool = True,
) -> list[dict[str, Any]]:
    """Apply a small multiplicative boost without rescuing irrelevant chunks."""

    ranked: list[tuple[float, int, dict[str, Any]]] = []
    for rank, source in enumerate(chunks):
        chunk = dict(source)
        priority = max(
            -1.0, min(1.0, float(priorities.get(str(chunk.get("document_id")), 0.0)))
        )
        multiplier = 1.0 + (SOURCE_PRIORITY_MAX_EFFECT * priority if enabled else 0.0)
        score_key = next(
            (
                key
                for key in (
                    "_final_score",
                    "_rrf_score",
                    "similarity",
                    "_vector_score",
                    "_bm25_score",
                    "_reranker_score",
                )
                if isinstance(chunk.get(key), (int, float))
            ),
            None,
        )
        # Priority operates only on a non-negative relevance domain. Raw
        # cross-encoder logits can be negative; multiplying them directly
        # reverses the meaning of positive and negative source priority.
        base_score = max(
            0.0,
            float(chunk.get(score_key, 0.0)) if score_key else 0.0,
        )
        adjusted = base_score * multiplier
        chunk["_source_priority"] = priority
        chunk["_source_priority_multiplier"] = multiplier
        chunk["_priority_adjusted_score"] = adjusted
        ranked.append((adjusted, rank, chunk))
    if enabled:
        ranked.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _, _, chunk in ranked]
