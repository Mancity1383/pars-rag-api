"""Deterministic retrieval metadata and TOC helpers used during ingestion."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from src.utils.persian_normalizer import normalize_persian_text
from src.utils.text_patterns import ARABIC_SCRIPT_PATTERN, LATIN_LETTER_PATTERN


def detect_language(text: str) -> str:
    normalized = normalize_persian_text(text or "")
    fa = len(ARABIC_SCRIPT_PATTERN.findall(normalized))
    en = len(LATIN_LETTER_PATTERN.findall(normalized))
    if fa < 3 and en < 3:
        return "unknown"
    if fa and en and min(fa, en) / max(fa, en) >= 0.2:
        return "mixed"
    return "fa" if fa > en else "en"


def toc_fields(section_path: str | None) -> dict[str, Any]:
    parts = [
        part.strip() for part in str(section_path or "").split(">") if part.strip()
    ]
    return {
        "toc_path": parts,
        "toc_depth": len(parts),
        "toc_parent_path": " > ".join(parts[:-1]) or None,
    }


def build_chunk_metadata(
    *,
    text: str,
    content_type: str,
    page_number: int | None,
    section_path: str | None,
    enrichment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    enrichment = enrichment or {}
    return {
        "language": enrichment.get("language") or detect_language(text),
        "content_type": content_type,
        "page_number": page_number,
        "section_path": section_path or "",
        "entities": list(enrichment.get("entities") or [])[:20],
        "tags": list(enrichment.get("tags") or [])[:20],
        "metadata_version": "1.0",
    }


def aggregate_document_metadata(chunks: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(chunks)
    languages = Counter(
        str((row.get("auto_metadata") or {}).get("language") or "unknown")
        for row in rows
    )
    content_types = Counter(
        str((row.get("auto_metadata") or {}).get("content_type") or "text")
        for row in rows
    )
    pages = {
        row.get("page_number") for row in rows if row.get("page_number") is not None
    }
    sections = {row.get("section_path") for row in rows if row.get("section_path")}
    return {
        "language": languages.most_common(1)[0][0] if languages else "unknown",
        "languages": dict(languages),
        "content_types": dict(content_types),
        "page_count": len(pages),
        "section_count": len(sections),
        "chunk_count": len(rows),
        "metadata_version": "1.0",
    }
