"""Shared parent/child chunk contracts used by ingestion and retrieval."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from typing import Any


def json_mapping(value: Any) -> dict[str, Any]:
    """Return a JSON object without leaking backend-specific value types."""

    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def is_parent_chunk_record(value: Any) -> bool:
    """Recognize persisted and in-memory parent chunks consistently."""

    if isinstance(value, Mapping):
        original = json_mapping(value.get("original_content"))
        return bool(value.get("is_parent_chunk") or original.get("is_parent_chunk"))
    metadata = getattr(value, "metadata", None)
    return bool(getattr(metadata, "is_parent_chunk", False))


def join_without_exact_overlap(left: str, right: str) -> str:
    """Join adjacent chunk text while removing their exact token overlap."""

    left = str(left or "").strip()
    right = str(right or "").strip()
    if not left:
        return right
    if not right:
        return left

    left_tokens = list(re.finditer(r"\S+", left))
    right_tokens = list(re.finditer(r"\S+", right))
    for size in range(min(128, len(left_tokens), len(right_tokens)), 0, -1):
        left_suffix = [match.group(0) for match in left_tokens[-size:]]
        right_prefix = [match.group(0) for match in right_tokens[:size]]
        if left_suffix != right_prefix:
            continue
        prefix_end = right_tokens[size - 1].end()
        remainder = right[prefix_end:].strip()
        return left if not remainder else f"{left}\n\n{remainder}"
    return f"{left}\n\n{right}"


def join_with_declared_overlap(
    left: str,
    right: str,
    overlap_prefix: str | None,
) -> str:
    """Join adjacent text using overlap provenance recorded by chunking.

    The overlap is removed only when it is both the exact suffix of ``left``
    and the exact prefix of ``right``.  This avoids guessing from repeated
    prose, while still supporting overlaps that begin inside a tokenizer
    subword.
    """

    left = str(left or "").strip()
    right = str(right or "").strip()
    overlap_prefix = str(overlap_prefix or "").strip()
    if not left:
        return right
    if not right:
        return left
    if (
        overlap_prefix
        and left.endswith(overlap_prefix)
        and right.startswith(overlap_prefix)
    ):
        remainder = right[len(overlap_prefix) :].strip()
        return left if not remainder else f"{left}\n\n{remainder}"
    return f"{left}\n\n{right}"


def chunk_overlap_prefix(chunk: Any) -> str:
    """Return the declared incoming overlap for an in-memory child chunk."""

    metadata = getattr(chunk, "metadata", None)
    return str(getattr(metadata, "overlap_prefix_text", "") or "")


def join_chunk_pair(left: Any, right: Any) -> str:
    """Join two ordered chunks without inferring overlap from their prose."""

    return join_with_declared_overlap(
        getattr(left, "text", ""),
        getattr(right, "text", ""),
        chunk_overlap_prefix(right),
    )


def combine_chunks(chunks: Iterable[Any]) -> str:
    """Combine ordered chunks using their explicit incoming-overlap metadata."""

    combined = ""
    for chunk in chunks:
        combined = join_with_declared_overlap(
            combined,
            getattr(chunk, "text", ""),
            chunk_overlap_prefix(chunk),
        )
    return combined


def combine_chunk_texts(values: Iterable[str]) -> str:
    """Legacy exact-text combiner for callers without chunk provenance."""

    combined = ""
    for value in values:
        combined = join_without_exact_overlap(combined, value)
    return combined
