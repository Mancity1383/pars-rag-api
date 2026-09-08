"""Backend-neutral rules for selecting narrative neighbor chunks."""

from __future__ import annotations

import json
import re
from typing import Any

from src.utils.text_patterns import (
    HEADING_TERMINAL_PATTERN,
    REPEATED_GLYPH_PATTERN,
    WORD_TOKEN_PATTERN,
)

_ATOMIC_TYPES = {"code", "image", "table"}


def chunk_type_set(row: dict[str, Any]) -> set[str]:
    """Normalize JSON/string/list chunk types without assuming a database driver."""

    value = row.get("type")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            value = [value]
    if isinstance(value, dict):
        value = list(value.keys())
    if not isinstance(value, (list, tuple, set)):
        value = [value] if value is not None else []
    return {str(item).strip().casefold() for item in value if item is not None}


def semantic_segment_id(row: dict[str, Any]) -> str | None:
    """Read the optional ingestion semantic segment from stored provenance."""

    original = row.get("original_content")
    if isinstance(original, str):
        try:
            original = json.loads(original)
        except (TypeError, ValueError):
            original = {}
    if not isinstance(original, dict):
        return None
    value = str(original.get("semantic_segment_id") or "").strip()
    return value or None


def is_meaningful_neighbor_chunk(row: dict[str, Any]) -> bool:
    """Accept narrative text only; multimodal atoms expand through context groups."""

    original = row.get("original_content")
    if isinstance(original, str):
        try:
            original = json.loads(original)
        except (TypeError, ValueError):
            original = {}
    if isinstance(original, dict) and original.get("is_parent_chunk"):
        return False

    if chunk_type_set(row) & _ATOMIC_TYPES:
        return False

    text = re.sub(r"\s+", " ", str(row.get("content") or "")).strip()
    if not text or "�" in text or REPEATED_GLYPH_PATTERN.search(text):
        return False

    visible = [character for character in text if not character.isspace()]
    meaningful = sum(character.isalnum() for character in visible)
    return meaningful >= 2 and meaningful / max(1, len(visible)) >= 0.35


def is_heading_anchor_chunk(row: dict[str, Any]) -> bool:
    """Detect a real stored heading that may own following child sections.

    PDF layout recovery can assign a fresh ``section_id`` to every numbered
    sub-heading.  A retrieved heading must therefore be allowed to collect its
    immediate forward continuation even when those artificial IDs differ.  We
    require ingestion's explicit ``section_title`` provenance instead of using
    short text alone, which keeps ordinary short narrative chunks from opening
    a section boundary.
    """

    if chunk_type_set(row) & _ATOMIC_TYPES:
        return False

    original = row.get("original_content")
    if isinstance(original, str):
        try:
            original = json.loads(original)
        except (TypeError, ValueError):
            original = {}
    if not isinstance(original, dict):
        return False

    content = re.sub(r"\s+", " ", str(row.get("content") or "")).strip()
    section_title = re.sub(
        r"\s+", " ", str(original.get("section_title") or "")
    ).strip()
    if not content or not section_title or content.casefold() != section_title.casefold():
        return False
    if len(content) > 180 or HEADING_TERMINAL_PATTERN.search(content):
        return False

    word_count = len(WORD_TOKEN_PATTERN.findall(content))
    return 1 <= word_count <= 18


def _integer(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _same_value(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    return str(left).strip() == str(right).strip()


def select_logical_neighbors(
    rows: list[dict[str, Any]],
    *,
    target_index: int,
    target_page: Any,
    radius: int,
    target_section: str | None = None,
    allow_forward_section_transition: bool = False,
    forward_only: bool = False,
) -> list[dict[str, Any]]:
    """Select nearest meaningful narrative chunks on both reading-order sides.

    A section is normally a hard boundary.  A confirmed heading may opt into a
    bounded, forward-only transition so its immediately following numbered
    children are not lost when layout recovery gave each child a new section.
    Same-page candidates are preferred before a cross-page continuation.
    """

    safe_radius = max(0, min(8, int(radius)))
    target_index_int = _integer(target_index)
    if safe_radius == 0 or target_index_int is None:
        return []

    candidates: list[dict[str, Any]] = []
    for row in rows:
        row_index = _integer(row.get("chunk_index"))
        if row_index is None or row_index == target_index_int:
            continue
        if forward_only and row_index < target_index_int:
            continue
        if target_section:
            same_section = _same_value(row.get("section_id"), target_section)
            forward_transition = (
                allow_forward_section_transition
                and row_index > target_index_int
                and (
                    target_page is None
                    or _same_value(row.get("page_number"), target_page)
                    or (
                        _integer(target_page) is not None
                        and _integer(row.get("page_number"))
                        in {_integer(target_page), _integer(target_page) + 1}
                    )
                )
            )
            if not same_section and not forward_transition:
                continue
        elif row.get("section_id") not in (None, "") or (
            target_page is not None
            and not _same_value(row.get("page_number"), target_page)
        ):
            continue
        if is_meaningful_neighbor_chunk(row):
            candidates.append(row)

    # Legacy generations may contain duplicate chunk indexes. Collapse them
    # deterministically so one duplicated index cannot consume both logical
    # neighbor slots or make results depend on Oracle fetch order.
    candidates_by_index: dict[int, dict[str, Any]] = {}
    for row in candidates:
        row_index = int(row["chunk_index"])
        current = candidates_by_index.get(row_index)

        def duplicate_priority(value: dict[str, Any]) -> tuple[int, int, str]:
            page_penalty = int(
                target_page is not None
                and not _same_value(value.get("page_number"), target_page)
            )
            revision = _integer(value.get("revision")) or 1
            return page_penalty, -revision, str(value.get("id") or "")

        if current is None or duplicate_priority(row) < duplicate_priority(current):
            candidates_by_index[row_index] = row
    candidates = list(candidates_by_index.values())

    previous = [row for row in candidates if int(row["chunk_index"]) < target_index_int]
    following = [
        row for row in candidates if int(row["chunk_index"]) > target_index_int
    ]

    def priority(row: dict[str, Any]) -> tuple[int, int]:
        page_penalty = int(
            target_page is not None
            and not _same_value(row.get("page_number"), target_page)
        )
        return page_penalty, abs(int(row["chunk_index"]) - target_index_int)

    previous.sort(key=priority)
    following.sort(key=priority)
    selected = previous[:safe_radius] + following[:safe_radius]
    return sorted(selected, key=lambda row: int(row["chunk_index"]))
