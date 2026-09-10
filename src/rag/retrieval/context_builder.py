"""Retrieved-chunk context assembly and citation aggregation."""

from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import dataclass
from typing import Any

from src.config.logging import get_logger
from src.rag.ingestion.table_structure import canonical_table_context

logger = get_logger(__name__)


@dataclass
class ContextItem:
    context_id: str
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    text: str
    source_type: str = "document"
    retrieval_rank: int = 0


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _dict_list(value: Any) -> list[dict[str, Any]]:
    return [item for item in _as_list(value) if isinstance(item, dict)]


def _structured_table(value: Any) -> str:
    """Canonicalize a table without allowing one malformed payload to abort RAG."""
    try:
        return canonical_table_context(value)
    except (TypeError, ValueError, AttributeError) as exc:
        logger.warning(
            "retrieved_table_canonicalization_failed_using_text_fallback",
            error_type=type(exc).__name__,
        )
        return _clean_excerpt(value, limit=6000)


def _evidence_text(chunk: dict[str, Any], original: dict[str, Any]) -> str:
    direct = chunk.get("content") or original.get("text")
    if direct:
        return str(direct)
    table_parts = [
        _structured_table(table)
        for table in _as_list(original.get("tables"))
        if table is not None
    ]
    return "\n".join(part for part in table_parts if part)


def _citation_evidence_text(chunk: dict[str, Any], original: dict[str, Any]) -> str:
    """Include every textual payload shown to the answer model in verification."""
    direct = str(chunk.get("content") or original.get("text") or "").strip()
    parts = [direct] if direct else []
    canonical_direct = _canonical_context_value(direct)
    for table in _as_list(original.get("tables")):
        if table is None:
            continue
        structured = _structured_table(table)
        canonical_table = _canonical_context_value(structured)
        if not canonical_table:
            continue
        if canonical_direct and (
            canonical_table == canonical_direct
            or canonical_table in canonical_direct
            or canonical_direct in canonical_table
        ):
            continue
        parts.append(structured)
    return "\n".join(parts)


def context_payload_for_budget(chunk: dict[str, Any]) -> str:
    """Render all textual evidence belonging to a chunk for budget accounting.

    Source headers are added only after filenames are resolved from the database,
    so the caller must still reserve a small fixed metadata/framing allowance.
    """

    original = _as_mapping(chunk.get("original_content"))
    parts = [_citation_evidence_text(chunk, original)]
    image_count = sum(
        1
        for value in _as_list(original.get("images"))
        if isinstance(value, str) and value.strip()
    )
    if image_count:
        parts.append("\n".join("[IMAGE]" for _ in range(image_count)))
    return "\n".join(str(part) for part in parts if part)


def _canonical_context_value(value: Any) -> str:
    """Return a stable representation used only for payload deduplication."""
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def _chunk_types(chunk: dict[str, Any]) -> set[str]:
    raw_types = chunk.get("type") or []
    if isinstance(raw_types, str):
        return {raw_types.casefold()}
    return {str(value).casefold() for value in raw_types}


def _clean_metadata_value(value: Any, limit: int = 180) -> str:
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip().replace(";", ",")
    return text[:limit] or "Unknown"


def _clean_excerpt(value: Any, limit: int = 1200) -> str:
    """Return a compact, readable excerpt for the citation payload."""
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _chunk_section(chunk: dict[str, Any], original: dict[str, Any]) -> str | None:
    metadata = original.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    for key in (
        "section_path",
        "section_title",
        "section",
        "title",
        "heading",
        "category",
    ):
        value = chunk.get(key) or original.get(key) or metadata.get(key)
        if value:
            return _clean_excerpt(value, limit=240)
    return None


def _chunk_excerpt(chunk: dict[str, Any], original: dict[str, Any]) -> dict[str, Any]:
    if chunk.get("_is_parent_context"):
        content_source = "parent_expansion"
    elif chunk.get("_is_neighbor"):
        content_source = "neighbor_expansion"
    elif chunk.get("_is_context_group_member"):
        content_source = chunk.get("_relation_role", "context_group")
    else:
        content_source = "retrieval"

    return {
        "chunk_id": chunk.get("_retrieved_child_id") or chunk.get("id"),
        "parent_chunk_id": chunk.get("id")
        if chunk.get("_is_parent_context")
        else chunk.get("parent_chunk_id"),
        "content": _clean_excerpt(_citation_evidence_text(chunk, original), limit=6000),
        "section": _chunk_section(chunk, original),
        "page": chunk.get("page_number", "Unknown"),
        "page_end": original.get("page_end"),
        "rank": chunk.get("_parent_rank", chunk.get("retrieval_rank")),
        "score": chunk.get("_rerank_score", chunk.get("score")),
        "is_neighbor": bool(chunk.get("_is_neighbor", False)),
        "neighbor_of": chunk.get("_neighbor_of"),
        "neighbor_side": chunk.get("_neighbor_side"),
        "neighbor_distance": chunk.get("_neighbor_distance"),
        "content_source": content_source,
        "relation_reason": chunk.get("_relation_reason"),
        "relation_score": chunk.get("_relation_score"),
        "context_group_id": chunk.get("_context_group_id"),
        "retrieved_child_ids": chunk.get("_retrieved_child_ids", []),
        "parent_hit_count": chunk.get("_parent_hit_count"),
        "parent_child_count": chunk.get("_parent_child_count"),
        "parent_match_ratio": chunk.get("_parent_match_ratio"),
    }


def _document_ids(chunks: list[dict[str, Any]]) -> set[str]:
    document_ids = {
        str(chunk["document_id"]) for chunk in chunks if chunk.get("document_id")
    }
    for chunk in chunks:
        original = _as_mapping(chunk.get("original_content"))
        for source in _dict_list(original.get("relational_citations")):
            document_id = source.get("document_id")
            if document_id:
                document_ids.add(str(document_id))
    return document_ids


def _filename_map(chunks: list[dict[str, Any]], database: Any) -> dict[str, str]:
    document_ids = _document_ids(chunks)
    if not document_ids or database is None:
        return {}
    try:
        result = (
            database.table("project_documents")
            .select("id, filename")
            .in_("id", list(document_ids))
            .execute()
        )
    except Exception as exc:  # noqa: BLE001 - evidence can survive metadata outage
        logger.warning(
            "context_filename_lookup_failed_using_unknown_document",
            error_type=type(exc).__name__,
            document_count=len(document_ids),
        )
        return {}
    return {
        str(document["id"]): document["filename"] for document in (result.data or [])
    }


def _append_relational_citations(
    *,
    chunk: dict[str, Any],
    original: dict[str, Any],
    sources: list[dict[str, Any]],
    filename_map: dict[str, str],
    citations: list[dict[str, Any]],
    positions: dict[tuple, int],
) -> list[str]:
    source_ids: list[str] = []
    for source in sources:
        document_id = source.get("document_id")
        if not document_id:
            continue
        page = source.get("page", chunk.get("page_number", "Unknown"))
        row_number = source.get("row")
        citation_key = (
            chunk.get("id"),
            document_id,
            page,
            source.get("sheet"),
            row_number,
        )
        if citation_key in positions:
            source_ids.append(citations[positions[citation_key]]["source_id"])
            continue
        positions[citation_key] = len(citations)
        source_id = f"S{len(citations) + 1}"
        source_ids.append(source_id)
        chunk_id = chunk.get("id")
        excerpt = _chunk_excerpt(chunk, original)
        citations.append(
            {
                "source_id": source_id,
                "chunk_id": chunk_id,
                "chunk_ids": [chunk_id] if chunk_id else [],
                "document_id": document_id,
                "filename": filename_map.get(
                    str(document_id),
                    "Unknown Document",
                ),
                "page": page,
                "sheet": source.get("sheet"),
                "row": row_number,
                "row_start": source.get("row_start"),
                "row_end": source.get("row_end"),
                "row_ranges": source.get("row_ranges", []),
                "matched_rows": source.get("matched_rows"),
                "cells": source.get("cells", []),
                "source_type": "spreadsheet_relational",
                "content": excerpt["content"],
                "section": excerpt["section"],
                "excerpts": [excerpt] if excerpt["content"] else [],
                "text_to_sql": original.get("text_to_sql"),
            }
        )
    # A rendered relational result is derived from the complete provenance
    # set. Because its aggregate/list payload is shared by all source cards,
    # mark that set as an atomic attribution group; otherwise one source could
    # appear to support a result that also depends on omitted documents.
    required_source_ids = list(dict.fromkeys(source_ids))
    if required_source_ids:
        citations_by_id = {
            str(citation.get("source_id")): citation for citation in citations
        }
        for source_id in required_source_ids:
            citation = citations_by_id.get(source_id)
            if citation is not None:
                citation["required_source_ids"] = required_source_ids
    return source_ids


def _append_document_citation(
    *,
    chunk: dict[str, Any],
    original: dict[str, Any],
    filename_map: dict[str, str],
    citations: list[dict[str, Any]],
    positions: dict[tuple, int],
) -> str | None:
    document_id = chunk.get("document_id")
    if not document_id:
        return None
    page = chunk.get("page_number", "Unknown")
    page_end = original.get("page_end")
    citation_key = (document_id, page, page_end)
    parent_chunk_id = chunk.get("id") if chunk.get("_is_parent_context") else None
    provenance_ids = list(
        dict.fromkeys(
            str(value)
            for value in (
                original.get("child_chunk_ids")
                if chunk.get("_is_parent_context")
                else [chunk.get("id")]
            )
            if value
        )
    )
    chunk_id = chunk.get("_retrieved_child_id") or (
        provenance_ids[0] if provenance_ids else chunk.get("id")
    )
    excerpt = _chunk_excerpt(chunk, original)
    if citation_key not in positions:
        positions[citation_key] = len(citations)
        source_id = f"S{len(citations) + 1}"
        citations.append(
            {
                "source_id": source_id,
                "chunk_id": chunk_id,
                "chunk_ids": provenance_ids,
                "parent_chunk_id": parent_chunk_id,
                "document_id": document_id,
                "filename": filename_map.get(
                    str(document_id),
                    "Unknown Document",
                ),
                "page": page,
                "page_end": page_end,
                "source_type": "document",
                "content": excerpt["content"],
                "section": excerpt["section"],
                "excerpts": [excerpt] if excerpt["content"] else [],
            }
        )
    elif provenance_ids:
        citation = citations[positions[citation_key]]
        new_ids = [
            value for value in provenance_ids if value not in citation["chunk_ids"]
        ]
        if new_ids:
            citation["chunk_ids"].extend(new_ids)
        if excerpt["content"]:
            citation.setdefault("excerpts", []).append(excerpt)
    return citations[positions[citation_key]]["source_id"]


def _source_metadata_header(
    source_ids: list[str],
    citations: list[dict[str, Any]],
    chunk: dict[str, Any],
) -> str:
    """Render stable source metadata that the answer model can cite precisely."""
    if not source_ids:
        return ""
    citations_by_id = {
        str(citation.get("source_id")): citation for citation in citations
    }
    lines = []
    for source_id in dict.fromkeys(source_ids):
        citation = citations_by_id.get(source_id, {})
        filename = _clean_metadata_value(citation.get("filename") or "Unknown Document")
        page = _clean_metadata_value(citation.get("page", "Unknown"), limit=40)
        page_end = citation.get("page_end")
        clean_page_end = _clean_metadata_value(page_end, limit=40) if page_end else None
        page_label = (
            f"{page}-{clean_page_end}"
            if clean_page_end and clean_page_end != page
            else page
        )
        chunk_id = (
            chunk.get("_retrieved_child_id")
            or chunk.get("id")
            or citation.get("chunk_id")
            or "Unknown"
        )
        chunk_id = _clean_metadata_value(chunk_id)
        lines.append(
            f"[SOURCE {source_id}] filename={filename}; page={page_label}; "
            f"chunk_id={chunk_id}"
        )
    return "\n".join(lines)


def build_context_from_retrieved_chunks(
    chunks: list[dict[str, Any]],
    *,
    database: Any,
) -> tuple[list[str], list[str], list[str], list[dict[str, Any]]]:
    """Build grounded context payloads and aggregate source citations."""
    if not chunks:
        return [], [], [], []

    texts: list[str] = []
    images: list[str] = []
    tables: list[str] = []
    citations: list[dict[str, Any]] = []
    seen_texts: set[tuple[tuple[str, ...], str]] = set()
    seen_tables: set[tuple[tuple[str, ...], str]] = set()
    image_number_by_digest: dict[str, int] = {}
    seen_image_mappings: set[tuple[tuple[str, ...], str]] = set()
    citation_positions: dict[tuple, int] = {}
    filename_map = _filename_map(chunks, database)

    for chunk in chunks:
        original = _as_mapping(chunk.get("original_content"))
        # The answer model and verifier must see the same normalized, bounded
        # surface; otherwise a quote could validate against hidden HTML or a
        # suffix that never reached verification.
        chunk_text = _clean_excerpt(_evidence_text(chunk, original), limit=6000)
        canonical_text = _canonical_context_value(chunk_text)
        relational_sources = _dict_list(original.get("relational_citations"))
        if relational_sources:
            source_ids = _append_relational_citations(
                chunk=chunk,
                original=original,
                sources=relational_sources,
                filename_map=filename_map,
                citations=citations,
                positions=citation_positions,
            )
        else:
            source_id = _append_document_citation(
                chunk=chunk,
                original=original,
                filename_map=filename_map,
                citations=citations,
                positions=citation_positions,
            )
            source_ids = [source_id] if source_id else []

        source_key = tuple(dict.fromkeys(source_ids))
        header = _source_metadata_header(source_ids, citations, chunk)
        dedup_key = (source_key, canonical_text)
        if chunk_text and canonical_text and dedup_key not in seen_texts:
            rendered_text = f"{header}\n{chunk_text}" if header else str(chunk_text)
            texts.append(rendered_text)
            seen_texts.add(dedup_key)

        is_table_chunk = "table" in _chunk_types(chunk)
        for table in _as_list(original.get("tables")):
            if table is None:
                continue
            structured_table = _clean_excerpt(_structured_table(table), limit=6000)
            canonical_table = _canonical_context_value(structured_table)
            duplicates_chunk = bool(canonical_table and canonical_text) and (
                canonical_table == canonical_text
                or canonical_table in canonical_text
                or canonical_text in canonical_table
            )
            table_key = (source_key, canonical_table)
            if (
                canonical_table
                and table_key not in seen_tables
                and not (is_table_chunk or duplicates_chunk)
            ):
                tables.append(
                    f"{header}\n{structured_table}" if header else structured_table
                )
                seen_tables.add(table_key)

        for image in _as_list(original.get("images")):
            if not isinstance(image, str) or not image.strip():
                continue
            image_value = image.strip()
            image_digest = hashlib.sha256(image_value.encode("utf-8")).hexdigest()
            image_number = image_number_by_digest.get(image_digest)
            if image_number is None:
                images.append(image_value)
                image_number = len(images)
                image_number_by_digest[image_digest] = image_number
            mapping_key = (source_key, image_digest)
            if mapping_key in seen_image_mappings:
                continue
            seen_image_mappings.add(mapping_key)
            image_marker = (
                f"[IMAGE {image_number}] Source mapping for the corresponding "
                "visual payload when multimodal input is available."
            )
            texts.append(f"{header}\n{image_marker}" if header else image_marker)

    return texts, images, tables, citations


def validate_context_from_retrieved_chunks(
    texts: list[str],
    images: list[str],
    tables: list[str],
    citations: list[dict[str, Any]],
) -> None:
    """Log aggregate diagnostics without leaking document content."""
    logger.info(
        "retrieved_context_validated",
        text_count=len(texts),
        text_char_count=sum(len(text) for text in texts),
        image_count=len(images),
        table_count=len(tables),
        citation_count=len(citations),
    )


__all__ = [
    "ContextItem",
    "build_context_from_retrieved_chunks",
    "context_payload_for_budget",
    "validate_context_from_retrieved_chunks",
]
