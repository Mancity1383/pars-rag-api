"""Language-agnostic quality gates for OCR-derived visual text."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from src.utils.persian_normalizer import normalize_persian_text

_GENERIC_VISUAL_LABEL = re.compile(
    r"^(?:document|vector|embedded)?\s*(?:figure|image|diagram)\s+on\s+page\s+\w+$",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"[0-9۰-۹٠-٩]+", re.UNICODE)
_CAPTION_NOUNS = frozenset({
    "fig",
    "figure",
    "img",
    "image",
    "chart",
    "table",
    "tbl",
    "box",
    "map",
    "plate",
    "شکل",
    "تصویر",
    "نمودار",
    "جدول",
    "طرح",
    "نقشه",
    "باکس",
})


def assess_visual_ocr_text(
    text: Any,
    *,
    confidence: float | None = None,
    min_confidence: float = 0.75,
    allow_numeric_only: bool = False,
) -> dict[str, Any]:
    """Assess OCR text before it is allowed into retrieval indexes.

    The checks deliberately use Unicode character classes rather than a fixed
    language dictionary.  This keeps the gate useful for Persian, English and
    other scripts without tuning it to one document or OCR engine.
    """

    normalized = normalize_persian_text(str(text or "")).strip()
    reasons: list[str] = []
    if not normalized or _GENERIC_VISUAL_LABEL.fullmatch(normalized):
        reasons.append("empty_or_placeholder")
    if confidence is not None and confidence < min_confidence:
        reasons.append("low_confidence")

    alpha_tokens = re.findall(
        r"[^\W\d_]+(?:\u200c[^\W\d_]+)*", normalized, flags=re.UNICODE
    )
    numeric_tokens = _NUMBER.findall(normalized)
    alpha_characters = sum(len(token) for token in alpha_tokens)
    meaningful_characters = sum(character.isalnum() for character in normalized)
    symbol_characters = sum(
        not character.isspace()
        and not character.isalnum()
        and character != "\u200c"
        and not unicodedata.category(character).startswith("M")
        for character in normalized
    )
    symbol_ratio = symbol_characters / max(1, len(normalized))

    if meaningful_characters < 4:
        reasons.append("too_short")
    if not alpha_tokens and numeric_tokens and not allow_numeric_only:
        reasons.append("short_numeric_only_visual_text")
    if (
        alpha_tokens
        and len(alpha_tokens) == 1
        and alpha_characters < 4
        and not numeric_tokens
        and alpha_tokens[0].lower() not in _CAPTION_NOUNS
    ):
        reasons.append("isolated_short_token")
    if symbol_ratio > 0.35:
        reasons.append("excessive_symbols")

    return {
        "text": normalized,
        "accepted": not reasons,
        "confidence": confidence,
        "alpha_tokens": len(alpha_tokens),
        "alpha_characters": alpha_characters,
        "numeric_tokens": len(numeric_tokens),
        "symbol_ratio": round(symbol_ratio, 4),
        "reasons": reasons,
    }


def is_usable_visual_ocr_text(
    text: Any,
    *,
    confidence: float | None = None,
    min_confidence: float = 0.75,
    allow_numeric_only: bool = False,
) -> bool:
    return bool(
        assess_visual_ocr_text(
            text,
            confidence=confidence,
            min_confidence=min_confidence,
            allow_numeric_only=allow_numeric_only,
        )["accepted"]
    )


evaluate_ocr_text = assess_visual_ocr_text
