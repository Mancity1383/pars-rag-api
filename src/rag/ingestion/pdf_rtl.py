"""Spatial repair helpers for visually ordered Persian PDF text layers."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from src.utils.persian_normalizer import normalize_persian_text
from src.utils.text_patterns import (
    ARABIC_PRESENTATION_FORM_PATTERN,
    ARABIC_SCRIPT_PATTERN,
)


def _strong_direction(value: str) -> str | None:
    directions = [unicodedata.bidirectional(char) for char in str(value or "")]
    rtl = sum(direction in {"AL", "R"} for direction in directions)
    ltr = sum(direction == "L" for direction in directions)
    if rtl > ltr:
        return "rtl"
    if ltr or any(direction in {"EN", "AN"} for direction in directions):
        return "ltr"
    return None


def logical_words_from_visual_order(words: Sequence[str]) -> list[str]:
    """Convert left-to-right spatial words to logical order for an RTL line."""

    reversed_words = list(reversed([str(word) for word in words if str(word)]))
    result: list[str] = []
    index = 0
    while index < len(reversed_words):
        if _strong_direction(reversed_words[index]) != "ltr":
            result.append(reversed_words[index])
            index += 1
            continue
        end = index + 1
        while end < len(reversed_words):
            if _strong_direction(reversed_words[end]) != "ltr":
                break
            end += 1
        result.extend(reversed(reversed_words[index:end]))
        index = end
    return result


def spatial_blocks_to_logical_text(words: Iterable[Sequence[Any]]) -> list[str]:
    """Reconstruct PyMuPDF word tuples into logical block text."""

    lines: dict[tuple[int, int], list[Sequence[Any]]] = defaultdict(list)
    block_positions: dict[int, tuple[float, float]] = {}
    for word in words:
        if len(word) < 8 or not str(word[4] or "").strip():
            continue
        block_number = int(word[5])
        line_number = int(word[6])
        lines[(block_number, line_number)].append(word)
        position = (float(word[1]), float(word[0]))
        previous = block_positions.get(block_number)
        if previous is None or position < previous:
            block_positions[block_number] = position

    grouped: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for (block_number, line_number), line_words in lines.items():
        spatial = sorted(line_words, key=lambda item: float(item[0]))
        # Normalize each word before spatial line reordering. Presentation-form
        # PDF glyphs need character-level repair, but normalizing the completed
        # line would reverse its already repaired RTL word order a second time.
        values = [normalize_persian_text(str(item[4]).strip()) for item in spatial]
        rtl_chars = sum(
            1
            for value in values
            for char in value
            if unicodedata.bidirectional(char) in {"AL", "R"}
        )
        ltr_chars = sum(
            1
            for value in values
            for char in value
            if unicodedata.bidirectional(char) == "L"
        )
        if rtl_chars > ltr_chars:
            values = logical_words_from_visual_order(values)
        grouped[block_number].append((line_number, " ".join(values)))

    ordered_blocks = sorted(
        grouped,
        key=lambda block_number: block_positions.get(block_number, (0.0, 0.0)),
    )
    return [
        "\n".join(text for _line, text in sorted(grouped[block_number]))
        for block_number in ordered_blocks
    ]


def pages_with_visual_persian_glyphs(
    filename: str,
    page_numbers: Iterable[int],
    *,
    minimum_forms: int = 4,
) -> set[int]:
    """Return pages whose text layer contains shaped visual Arabic glyphs."""

    try:
        import pymupdf
    except ImportError:
        return set()

    result: set[int] = set()
    try:
        document = pymupdf.open(filename)
    except (OSError, RuntimeError, ValueError):
        return set()
    with document:
        for page_number in page_numbers:
            if not 1 <= int(page_number) <= len(document):
                continue
            text = document[int(page_number) - 1].get_text("text", sort=False) or ""
            arabic_count = len(ARABIC_SCRIPT_PATTERN.findall(text))
            form_count = len(ARABIC_PRESENTATION_FORM_PATTERN.findall(text))
            if form_count >= minimum_forms and form_count / max(1, arabic_count) >= 0.2:
                result.add(int(page_number))
    return result


__all__ = [
    "logical_words_from_visual_order",
    "pages_with_visual_persian_glyphs",
    "spatial_blocks_to_logical_text",
]
