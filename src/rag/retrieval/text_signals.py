"""Text signals and identifier extraction utilities for Retrieval.

Provides deterministic tokenization, identifier preservation (e.g. REF-X7Q9, کد-۱۲۳۴, سفارش/۱۴۰۳/۲۵),
and text signal analysis.
"""

import re

from src.utils.persian_normalizer import (
    normalize_persian_text,
    normalize_search_text,
    to_ascii_digits,
)
from src.utils.text_analysis import TEXT_ANALYZER

_IDENTIFIER_PATTERN = re.compile(
    r"(?<!\w)(?=[\w./-]*\d)[\w][\w./-]{2,}(?!\w)",
    re.UNICODE,
)


def extract_identifiers(text: str) -> list[str]:
    """Extract raw identifier candidates (containing at least one digit and 3+ chars)."""
    if not text:
        return []
    # Convert digit scripts first. Otherwise the shared Persian normalizer may
    # correctly insert a language boundary between a Latin letter and a Persian
    # digit, accidentally splitting a mixed-script identifier such as
    # ``ORD-X9A۲۰۴۸`` before identifier extraction gets to see it.
    normalized = normalize_persian_text(to_ascii_digits(text))
    # Dots, slashes and dashes are meaningful *inside* identifiers, but at the
    # right edge they are sentence/list punctuation.  Strip only the captured
    # edge so values such as ``v1.2.3`` remain lossless while ``v1.2.3.`` does
    # not become a different exact-match token.
    candidates = (
        candidate.rstrip("./-")
        for candidate in _IDENTIFIER_PATTERN.findall(normalized)
    )
    return list(dict.fromkeys(candidate for candidate in candidates if len(candidate) >= 3))


def normalize_identifier(value: str) -> str:
    """Normalize identifier value while preserving structural delimiters (-, _, /, .)."""
    if not value:
        return ""
    return normalize_search_text(value, ascii_digits=True)


def tokenize_preserving_identifiers(text: str) -> list[str]:
    """Tokenize text using TEXT_ANALYZER while preserving complete identifier tokens."""
    if not text:
        return []

    raw_identifiers = extract_identifiers(text)
    # The exact-identifier channel is intentionally binary per canonical value.
    # Deduplicate *after* normalization so case and digit-script aliases such as
    # ``AB-1403`` / ``ab-1403`` / ``AB-۱۴۰۳`` cannot inflate BM25 term
    # frequency.  The analyzer tokens below still preserve natural occurrence
    # counts, providing the complementary partial lexical evidence.
    norm_identifiers = list(
        dict.fromkeys(
            normalized
            for identifier in raw_identifiers
            if (normalized := normalize_identifier(identifier))
        )
    )

    standard_tokens = TEXT_ANALYZER.analyze(text, remove_stopwords=True)

    tokens = list(norm_identifiers)
    identifier_set = set(norm_identifiers)
    for tok in standard_tokens:
        clean = tok.strip().rstrip("./-")
        if not clean:
            continue
        # Keep partial analyzer tokens, but never add another canonical copy of
        # a structured exact identifier if the analyzer preserves it in full.
        # A digit-only token in another script (``1403`` / ``۱۴۰۳``) remains
        # useful partial evidence and is therefore intentionally retained.
        canonical_clean = normalize_identifier(clean)
        is_structured = any(char.isalpha() for char in clean) or any(
            delimiter in clean for delimiter in ("-", "_", "/", ".")
        )
        if canonical_clean in identifier_set and (
            clean.casefold() in identifier_set or is_structured
        ):
            continue
        tokens.append(clean)

    return tokens
