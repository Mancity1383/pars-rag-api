"""Dependency-free regex primitives shared by ingestion and retrieval.

Only patterns with the same meaning across multiple subsystems belong here.
Task-specific tokenizers (for example citation identifiers or SQL tokens) stay
with their owning module so a local policy change cannot silently affect an
unrelated pipeline.
"""

from __future__ import annotations

import re

ARABIC_SCRIPT_RANGE = "\u0600-\u06ff"
ARABIC_PRESENTATION_FORM_RANGE = "\ufb50-\ufdff\ufe70-\ufeff"

# Words made only from Unicode letters.  Digits and underscores are excluded.
ALPHA_WORD_PATTERN = re.compile(r"[^\W\d_]+", re.UNICODE)

# Character- and run-level variants are both useful: callers should not have to
# rebuild the Unicode ranges merely to choose between ``search`` and ``finditer``.
ARABIC_PRESENTATION_FORM_PATTERN = re.compile(
    rf"[{ARABIC_PRESENTATION_FORM_RANGE}]"
)
ARABIC_PRESENTATION_FORM_RUN_PATTERN = re.compile(
    rf"[{ARABIC_PRESENTATION_FORM_RANGE}]+"
)
ARABIC_SCRIPT_PATTERN = re.compile(
    rf"[{ARABIC_SCRIPT_RANGE}{ARABIC_PRESENTATION_FORM_RANGE}]"
)
LATIN_LETTER_PATTERN = re.compile(r"[A-Za-z]")

# Retrieval-oriented tokens may contain letters, digits, or underscores.  The
# explicit Arabic range is retained for compatibility with the previous rules.
WORD_TOKEN_PATTERN = re.compile(r"[\w\u0600-\u06ff]+", re.UNICODE)

# Extraction corruption signal used by both ingestion grouping and retrieval
# neighbor selection.  The thresholds are intentionally conservative.
REPEATED_GLYPH_PATTERN = re.compile(
    r"([^\s\w])\1{5,}|([\w])\2{7,}",
    re.UNICODE,
)

# One heading policy for Persian/English documents, while retaining the CJK
# punctuation accepted by the generic document ingestion path.
HEADING_TERMINAL_PATTERN = re.compile(r"[.!?؟؛۔。！？]\s*$", re.UNICODE)

__all__ = [
    "ALPHA_WORD_PATTERN",
    "ARABIC_PRESENTATION_FORM_PATTERN",
    "ARABIC_PRESENTATION_FORM_RANGE",
    "ARABIC_PRESENTATION_FORM_RUN_PATTERN",
    "ARABIC_SCRIPT_PATTERN",
    "ARABIC_SCRIPT_RANGE",
    "HEADING_TERMINAL_PATTERN",
    "LATIN_LETTER_PATTERN",
    "REPEATED_GLYPH_PATTERN",
    "WORD_TOKEN_PATTERN",
]
