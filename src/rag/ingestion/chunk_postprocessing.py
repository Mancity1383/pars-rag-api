"""Deduplication and quality metrics for generated child chunks."""

import copy
import hashlib
import re
from collections import Counter
from collections.abc import Callable
from typing import Any

from src.rag.ingestion.parent_child import join_chunk_pair
from src.utils.persian_normalizer import normalize_persian_text
from src.utils.text_patterns import ALPHA_WORD_PATTERN, HEADING_TERMINAL_PATTERN

_ATOMIC_CATEGORY_DEPTHS = frozenset({3, 4, 5})


def _payload_fingerprint(chunk: Any) -> tuple[str, ...]:
    values = []
    for original in getattr(chunk.metadata, "orig_elements", None) or []:
        metadata = getattr(original, "metadata", None)
        image_payload = getattr(metadata, "image_base64", None)
        table_payload = getattr(metadata, "text_as_html", None)
        table_id = getattr(metadata, "table_id", None)
        if image_payload:
            digest = hashlib.sha256(
                image_payload.encode("ascii", errors="ignore")
            ).hexdigest()
            values.append("image:" + digest)
        elif table_payload:
            digest = hashlib.sha256(
                table_payload.encode("utf-8", errors="ignore")
            ).hexdigest()
            values.append("table:" + digest)
        elif table_id:
            values.append(f"table-id:{table_id}")
    return tuple(values)


def deduplicate_chunks(chunks: list[Any]) -> list[Any]:
    unique = []
    seen = set()
    for chunk in chunks:
        key = (
            getattr(chunk.metadata, "page_number", None),
            chunk.metadata.category_depth,
            re.sub(r"\s+", " ", chunk.text).strip().casefold(),
            _payload_fingerprint(chunk),
        )
        if key[2] and key not in seen:
            seen.add(key)
            unique.append(chunk)
    return unique


def remove_contained_code_chunks(chunks: list[Any]) -> list[Any]:
    def compact(chunk: Any) -> str:
        return re.sub(
            r"[\s\x60*_]+",
            "",
            normalize_persian_text(chunk.text).casefold(),
        )

    compact_values = [compact(chunk) for chunk in chunks]
    filtered = []
    for index, chunk in enumerate(chunks):
        value = compact_values[index]
        page = getattr(chunk.metadata, "page_number", None)
        is_code = chunk.metadata.category_depth == 5
        contained = (
            is_code
            and 0 < len(value) <= 180
            and any(
                other_index != index
                and getattr(other.metadata, "page_number", None) == page
                and other.metadata.category_depth == 5
                and len(compact_values[other_index]) > len(value) * 1.2
                and value in compact_values[other_index]
                for other_index, other in enumerate(chunks)
            )
        )
        if not contained:
            filtered.append(chunk)
    return filtered


def _same_page(left: Any, right: Any) -> bool:
    left_page = getattr(left.metadata, "page_number", None)
    right_page = getattr(right.metadata, "page_number", None)
    if left_page is None or right_page is None:
        return left_page is None and right_page is None
    return left_page == right_page


def _same_section(left: Any, right: Any) -> bool:
    left_id = getattr(left.metadata, "section_id", None)
    right_id = getattr(right.metadata, "section_id", None)
    if left_id is not None or right_id is not None:
        return left_id == right_id

    left_path = getattr(left.metadata, "section_path", None)
    right_path = getattr(right.metadata, "section_path", None)
    if left_path is not None or right_path is not None:
        return left_path == right_path
    return True


def _is_mergeable_narrative(chunk: Any) -> bool:
    depth = getattr(chunk.metadata, "category_depth", 0)
    return depth not in _ATOMIC_CATEGORY_DEPTHS and not getattr(
        chunk.metadata,
        "is_parent_chunk",
        False,
    )


def _is_heading_led(chunk: Any) -> bool:
    """Return whether a chunk starts from an explicit or inferred heading."""

    metadata = getattr(chunk, "metadata", None)
    if metadata is not None and (
        getattr(metadata, "category_depth", None) == 1
        or getattr(metadata, "heading_level", None) is not None
        or getattr(metadata, "implicit_heading", False)
    ):
        return True
    for original in getattr(metadata, "orig_elements", None) or []:
        original_metadata = getattr(original, "metadata", None)
        if type(original).__name__ in {"Title", "Header"} or (
            original_metadata is not None
            and (
                getattr(original_metadata, "heading_level", None) is not None
                or getattr(original_metadata, "implicit_heading", False)
            )
        ):
            return True

    # Layout/OCR parsers occasionally return a visual heading as ordinary
    # NarrativeText (especially when it starts a new page).  Keep this bounded
    # and conservative: only a short, non-sentence phrase can act as a heading
    # prefix, and it still may merge only with the immediate same-page chunk.
    compact = re.sub(r"\s+", " ", str(getattr(chunk, "text", "") or "")).strip()
    alpha_tokens = ALPHA_WORD_PATTERN.findall(compact)
    return (
        2 <= len(alpha_tokens) <= 12
        and len(compact) <= 120
        and not HEADING_TERMINAL_PATTERN.search(compact)
    )


def _merge_pair(left: Any, right: Any, text: str) -> Any:
    """Merge an ordered compatible pair while preserving source provenance."""

    left_depth = getattr(left.metadata, "category_depth", 0)
    right_depth = getattr(right.metadata, "category_depth", 0)
    # Prefer body metadata when a pending title is attached to its body.
    crosses_section = not _same_section(left, right)
    base = (
        right
        if (
            right_depth in _ATOMIC_CATEGORY_DEPTHS
            or (left_depth == 1 and right_depth != 1)
            or (_is_heading_led(left) and crosses_section)
        )
        else left
    )
    merged = copy.deepcopy(base)
    merged.text = text

    left_elements = list(getattr(left.metadata, "orig_elements", None) or [left])
    right_elements = list(getattr(right.metadata, "orig_elements", None) or [right])
    merged.metadata.orig_elements = left_elements + right_elements

    # The merged chunk occupies the position of the left-most child.  Its
    # incoming overlap therefore belongs to ``left``; the overlap declared by
    # ``right`` was consumed while joining the pair.
    for field in (
        "overlap_prefix_text",
        "overlap_prefix_tokens",
        "chunk_window_start_char",
    ):
        value = getattr(left.metadata, field, None)
        if value is not None:
            setattr(merged.metadata, field, value)
        elif hasattr(merged.metadata, field):
            setattr(merged.metadata, field, "" if field.endswith("text") else 0)
    right_end = getattr(right.metadata, "chunk_window_end_char", None)
    if right_end is not None:
        merged.metadata.chunk_window_end_char = right_end

    atomic_depth = next(
        (
            depth
            for depth in (right_depth, left_depth)
            if depth in _ATOMIC_CATEGORY_DEPTHS
        ),
        None,
    )
    if atomic_depth is not None:
        merged.metadata.category_depth = atomic_depth
    elif 2 in {left_depth, right_depth}:
        merged.metadata.category_depth = 2
    elif 0 in {left_depth, right_depth}:
        merged.metadata.category_depth = 0
    else:
        merged.metadata.category_depth = 1

    related_before = getattr(left.metadata, "related_text_before", None)
    related_after = getattr(right.metadata, "related_text_after", None)
    if related_before:
        merged.metadata.related_text_before = related_before
    if related_after:
        merged.metadata.related_text_after = related_after

    merged.metadata.merged_from_chunk_count = int(
        getattr(left.metadata, "merged_from_chunk_count", 1)
    ) + int(getattr(right.metadata, "merged_from_chunk_count", 1))
    return merged


def _try_merge_pair(
    left: Any,
    right: Any,
    *,
    tokenizer: Any,
    tiny_threshold: int,
    max_tokens: int,
    count_tokens: Callable[[Any, str], int],
) -> Any | None:
    if getattr(right.metadata, "semantic_boundary_before", False):
        return None
    left_narrative = _is_mergeable_narrative(left)
    right_narrative = _is_mergeable_narrative(right)
    left_atomic = getattr(
        left.metadata,
        "category_depth",
        0,
    ) in _ATOMIC_CATEGORY_DEPTHS
    right_atomic = getattr(
        right.metadata,
        "category_depth",
        0,
    ) in _ATOMIC_CATEGORY_DEPTHS
    heading_prefix = (
        left_narrative
        and count_tokens(tokenizer, left.text) < tiny_threshold
        and _is_heading_led(left)
    )
    if not (
        (left_narrative and right_narrative)
        or (heading_prefix and right_atomic)
        or (left_atomic and right_narrative and _same_section(left, right))
    ):
        return None
    if not _same_page(left, right):
        return None
    if not (_same_section(left, right) or heading_prefix):
        return None

    text = join_chunk_pair(left, right)
    if count_tokens(tokenizer, text) > max_tokens:
        return None
    return _merge_pair(left, right, text)


def merge_tiny_chunks(
    chunks: list[Any],
    *,
    tokenizer: Any,
    min_tokens: int,
    max_tokens: int,
    count_tokens: Callable[[Any, str], int],
) -> tuple[list[Any], int]:
    """Merge undersized narrative chunks with a safe adjacent neighbor.

    Merges never cross a page or section and never absorb tables, images, or
    code.  A title prefers its following body; other tiny fragments prefer the
    preceding chunk, matching normal reading order at paragraph/page tails.
    """

    if len(chunks) < 2 or min_tokens <= 0:
        return chunks, 0

    merged_chunks: list[Any] = []
    merge_count = 0
    index = 0
    while index < len(chunks):
        current = chunks[index]
        current_tokens = count_tokens(tokenizer, current.text)
        if (
            current_tokens >= min_tokens
            or not _is_mergeable_narrative(current)
        ):
            # A previous pair of tiny chunks may still be below the minimum.
            # Let it absorb this normal-sized neighbor when the combined pair
            # remains inside the hard token budget.
            if (
                _is_mergeable_narrative(current)
                and merged_chunks
                and count_tokens(tokenizer, merged_chunks[-1].text) < min_tokens
            ):
                merged = _try_merge_pair(
                    merged_chunks[-1],
                    current,
                    tokenizer=tokenizer,
                    tiny_threshold=min_tokens,
                    max_tokens=max_tokens,
                    count_tokens=count_tokens,
                )
                if merged is not None:
                    merged_chunks[-1] = merged
                    merge_count += 1
                    index += 1
                    continue
            merged_chunks.append(current)
            index += 1
            continue

        current_depth = getattr(current.metadata, "category_depth", 0)
        prefer_right = current_depth == 1 or _is_heading_led(current)
        directions = ("right", "left") if prefer_right else ("left", "right")
        merged = None
        direction = None
        for candidate_direction in directions:
            if candidate_direction == "left" and merged_chunks:
                merged = _try_merge_pair(
                    merged_chunks[-1],
                    current,
                    tokenizer=tokenizer,
                    tiny_threshold=min_tokens,
                    max_tokens=max_tokens,
                    count_tokens=count_tokens,
                )
            elif candidate_direction == "right" and index + 1 < len(chunks):
                merged = _try_merge_pair(
                    current,
                    chunks[index + 1],
                    tokenizer=tokenizer,
                    tiny_threshold=min_tokens,
                    max_tokens=max_tokens,
                    count_tokens=count_tokens,
                )
            if merged is not None:
                direction = candidate_direction
                break

        if merged is None:
            merged_chunks.append(current)
            index += 1
        elif direction == "left":
            merged_chunks[-1] = merged
            merge_count += 1
            index += 1
        else:
            merged_chunks.append(merged)
            merge_count += 1
            index += 2

    return merged_chunks, merge_count


def finalize_chunks(
    chunks: list[Any],
    *,
    tokenizer: Any,
    raw_pieces_created: int,
    type_counts: Counter,
    count_tokens: Callable[[Any, str], int],
    build_parent_chunks: Callable[..., list[Any]],
    parent_enabled: bool,
    parent_max_tokens: int,
    parent_max_children: int = 5,
    child_max_tokens: int,
    min_chunk_tokens: int,
) -> tuple[list[Any], dict[str, Any]]:
    deduplicated_chunks = deduplicate_chunks(chunks)
    duplicate_count = max(0, raw_pieces_created - len(deduplicated_chunks))
    chunks = remove_contained_code_chunks(deduplicated_chunks)
    effective_min_tokens = min(
        max(1, min_chunk_tokens),
        max(1, child_max_tokens // 2),
    )
    chunks, tiny_chunks_merged = merge_tiny_chunks(
        chunks,
        tokenizer=tokenizer,
        min_tokens=effective_min_tokens,
        max_tokens=child_max_tokens,
        count_tokens=count_tokens,
    )
    token_counts = [count_tokens(tokenizer, chunk.text) for chunk in chunks]
    overlap_counts = [
        max(0, int(getattr(chunk.metadata, "overlap_prefix_tokens", 0) or 0))
        for chunk in chunks
    ]
    populated_overlap_counts = [value for value in overlap_counts if value > 0]
    total = len(chunks)
    parents = (
        build_parent_chunks(
            chunks,
            tokenizer,
            parent_max_tokens=parent_max_tokens,
            parent_max_children=parent_max_children,
        )
        if parent_enabled
        else []
    )
    tiny = sum(value < effective_min_tokens for value in token_counts)
    orphan = sum(
        count_tokens(tokenizer, chunk.text) < effective_min_tokens
        and getattr(chunk.metadata, "section_id", None) is None
        and not getattr(chunk.metadata, "is_parent_chunk", False)
        for chunk in chunks
    )
    contextless = sum(
        getattr(chunk.metadata, "section_title", None) is None
        and getattr(chunk.metadata, "section_path", None) is None
        for chunk in chunks
    )
    sentence_boundary = re.compile(r"(?<=[.!?؟])\s+")
    sentence_counts = [
        len(list(sentence_boundary.finditer(chunk.text))) + 1 for chunk in chunks
    ]
    metrics = {
        "total_chunks": total,
        "parent_chunks": len(parents),
        "parent_chunks_data": parents,
        "max_tokens": max(token_counts, default=0),
        "average_tokens": round(sum(token_counts) / len(token_counts), 2)
        if token_counts
        else 0,
        "overlap_chunks": len(populated_overlap_counts),
        "overlap_chunk_ratio": round(
            len(populated_overlap_counts) / max(1, total),
            4,
        ),
        "average_overlap_tokens": (
            round(
                sum(populated_overlap_counts) / len(populated_overlap_counts),
                2,
            )
            if populated_overlap_counts
            else 0
        ),
        "max_overlap_tokens": max(overlap_counts, default=0),
        "content_types": dict(type_counts),
        "duplicate_ratio": round(
            duplicate_count / max(1, raw_pieces_created),
            4,
        ),
        "tiny_chunk_ratio": round(tiny / max(1, total), 4),
        "tiny_chunk_threshold": effective_min_tokens,
        "tiny_chunks_merged": tiny_chunks_merged,
        "orphan_chunk_ratio": round(orphan / max(1, total), 4),
        "contextless_chunk_ratio": round(contextless / max(1, total), 4),
        "avg_sentence_count": round(sum(sentence_counts) / max(1, total), 2)
        if sentence_counts
        else 0,
    }
    return chunks, metrics
