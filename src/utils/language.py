"""Shared deterministic language-family detection helpers."""

from __future__ import annotations


def detect_language_family(text: str) -> str:
    """Classify text as Persian, English, mixed, or unknown."""

    persian_letters = sum("\u0600" <= char <= "\u06ff" for char in text)
    english_letters = sum(char.isascii() and char.isalpha() for char in text)
    if persian_letters < 3 and english_letters < 3:
        return "unknown"
    if (
        persian_letters
        and english_letters
        and min(persian_letters, english_letters)
        / max(persian_letters, english_letters)
        >= 0.2
    ):
        return "mixed"
    return "fa" if persian_letters > english_letters else "en"
