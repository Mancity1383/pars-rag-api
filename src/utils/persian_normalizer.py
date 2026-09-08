import re
import unicodedata

from src.utils.text_patterns import (
    ARABIC_PRESENTATION_FORM_RANGE,
    ARABIC_PRESENTATION_FORM_RUN_PATTERN,
    ARABIC_SCRIPT_RANGE,
)

_CHAR_TRANSLATION = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",
        "٠": "۰",
        "١": "۱",
        "٢": "۲",
        "٣": "۳",
        "٤": "۴",
        "٥": "۵",
        "٦": "۶",
        "٧": "۷",
        "٨": "۸",
        "٩": "۹",
    }
)
_ASCII_DIGIT_TRANSLATION = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)
_BIDI_AND_FORMATTING_MARKS = re.compile(
    "[\u061c\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
)
_ARABIC_DIACRITICS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_INLINE_WHITESPACE = re.compile(r"[^\S\r\n]+")
_EXCESS_NEWLINES = re.compile(r"\n{3,}")
_PERSIAN_SPECIFIC = re.compile(r"[پچژگکیۀ‌]|[۰-۹]")
_PERSIAN_LANGUAGE_HINTS = frozenset({"fa", "fas", "per", "persian", "farsi"})
_QUERY_PREFIX = re.compile(
    r"""
    ^\s*
    (?:
        \(?[0-9۰-۹٠-٩]{1,3}[.)\-]\s+
      | [-*•▪◦]\s+
    )+
    """,
    re.VERBOSE,
)
_MIXED_VISUAL_PERSIAN_LATIN = re.compile(
    rf"^\((?P<persian>[{ARABIC_SCRIPT_RANGE}{ARABIC_PRESENTATION_FORM_RANGE}\u200c ]+)"
    r"(?P<latin>[A-Za-z][A-Za-z0-9 .+\-/]*)\)$"
)
_PERSIAN_CHAR = ARABIC_SCRIPT_RANGE
_CROSS_SCRIPT_BOUNDARY = re.compile(
    rf"(?<=[{_PERSIAN_CHAR}])(?=[A-Za-z])" rf"|(?<=[A-Za-z])(?=[{_PERSIAN_CHAR}])"
)
_MISSING_SENTENCE_SPACE = re.compile(rf"(?<=[!?؟؛:])(?=[A-Za-z{_PERSIAN_CHAR}])")
_MISSING_DOT_SPACE = re.compile(
    rf"(?<=[{_PERSIAN_CHAR}])\.(?=[A-Za-z{_PERSIAN_CHAR}])" rf"|(?<=[a-z])\.(?=[A-Z])"
)


def _presentation_direction_score(span: str) -> int:
    score = 0
    for token in ARABIC_PRESENTATION_FORM_RUN_PATTERN.findall(span):
        first_name = unicodedata.name(token[0], "")
        last_name = unicodedata.name(token[-1], "")
        score += int("FINAL FORM" in first_name)
        score += int("INITIAL FORM" in last_name)
        score -= int("INITIAL FORM" in first_name)
        score -= int("FINAL FORM" in last_name)
    return score


def _reverse_visual_glyph_token(token: str) -> str:
    """Reverse a visually stored Arabic token without reversing ASCII runs."""

    parts = re.findall(r"[A-Za-z0-9_.:/+%-]+|[^A-Za-z0-9_.:/+%-]+", token)
    logical_parts: list[str] = []
    for part in reversed(parts):
        if re.fullmatch(r"[A-Za-z0-9_.:/+%-]+", part):
            logical_parts.append(part)
        else:
            logical_parts.append(
                part[::-1] if _presentation_direction_score(part) > 0 else part
            )
    return "".join(logical_parts)


def _repair_visual_order_persian(text: str) -> str:
    """Recover logical Persian from PDFs that store shaped glyphs visually.

    Processes each presentation form match run independently so surrounding LTR text
    or code blocks are not reversed.
    """
    repaired_lines: list[str] = []
    for line in text.split("\n"):
        presentation_count = sum(
            len(match.group(0))
            for match in ARABIC_PRESENTATION_FORM_RUN_PATTERN.finditer(line)
        )
        if presentation_count < 2:
            repaired_lines.append(line)
            continue

        mixed = _MIXED_VISUAL_PERSIAN_LATIN.fullmatch(line.strip())
        if mixed and ARABIC_PRESENTATION_FORM_RUN_PATTERN.search(
            mixed.group("persian")
        ):
            persian = _reverse_visual_glyph_token(mixed.group("persian").strip())
            repaired_lines.append(f"{persian} ({mixed.group('latin').strip()})")
            continue

        words = re.findall(r"\S+", line)
        if not words:
            repaired_lines.append(line)
            continue

        logical_words = [
            _reverse_visual_glyph_token(word)
            if ARABIC_PRESENTATION_FORM_RUN_PATTERN.search(word)
            else word
            for word in reversed(words)
        ]
        repaired_lines.append(" ".join(logical_words))

    return "\n".join(repaired_lines)


class PersianTextNormalizer:
    """Deterministic Unicode normalization shared by ingestion and retrieval."""

    def normalize(self, text: str) -> str:
        if text is None:
            return ""
        if not isinstance(text, str):
            text = str(text)

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = _repair_visual_order_persian(text)
        text = unicodedata.normalize("NFKC", text)
        text = "\n".join(
            (
                f"{match.group('persian').strip()} " f"({match.group('latin').strip()})"
                if (match := _MIXED_VISUAL_PERSIAN_LATIN.match(line))
                else re.sub(
                    r"(?<=[\u0600-\u06ff؟])(?=[A-Za-z])",
                    " ",
                    line,
                )
            )
            for line in text.split("\n")
        )
        text = text.translate(_CHAR_TRANSLATION)
        text = _CROSS_SCRIPT_BOUNDARY.sub(" ", text)
        text = _MISSING_SENTENCE_SPACE.sub(" ", text)
        text = _MISSING_DOT_SPACE.sub(". ", text)
        text = text.replace("\u0640", "")
        text = _BIDI_AND_FORMATTING_MARKS.sub("", text)
        text = _ARABIC_DIACRITICS.sub("", text)
        text = re.sub(r"[ \t]*\u200c[ \t]*", "\u200c", text)
        text = _INLINE_WHITESPACE.sub(" ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = _EXCESS_NEWLINES.sub("\n\n", text)
        return text.strip()

    def clean_query_variation(self, text: str) -> str:
        """Remove list numbering/bullets without deleting numbers inside a query."""
        normalized = self.normalize(text)
        return _QUERY_PREFIX.sub("", normalized).strip()


def normalize_unicode_text(text: str) -> str:
    """Apply safe document normalization without changing language letters."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text).replace("\x00", " ")
    text = _BIDI_AND_FORMATTING_MARKS.sub("", text)
    text = _INLINE_WHITESPACE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    return _EXCESS_NEWLINES.sub("\n\n", text).strip()


def normalize_document_text(
    text: str,
    languages: list[str] | tuple[str, ...] | None = None,
) -> str:
    """Normalize Persian/English documents, including mixed-script content.

    Only Persian hints affect routing. English and unknown hints use safe
    Unicode normalization unless the text itself contains Persian evidence.
    Other language hints are intentionally ignored; this project does not
    promise language-specific normalization outside Persian and English.
    """
    raw = "" if text is None else str(text)
    hints = {language.strip().lower() for language in (languages or [])}
    if hints & _PERSIAN_LANGUAGE_HINTS or _PERSIAN_SPECIFIC.search(raw):
        return _persian_normalizer.normalize(raw)
    return normalize_unicode_text(raw)


_persian_normalizer = PersianTextNormalizer()


def normalize_persian_text(text: str) -> str:
    """Normalize Unicode/Persian variants identically across the RAG pipeline."""
    return _persian_normalizer.normalize(text)


def to_ascii_digits(text: object) -> str:
    """Convert Persian and Arabic-Indic digits without changing other text."""
    return str("" if text is None else text).translate(_ASCII_DIGIT_TRANSLATION)


def normalize_search_text(
    text: object,
    *,
    ascii_digits: bool = False,
    split_joiners: bool = False,
) -> str:
    """Return the canonical comparison/index form shared by RAG components.

    The document/query normalizer remains the single source of Unicode and
    Persian-script behavior. Search-specific callers can additionally request
    ASCII digits and treat ZWNJ as a token boundary without reimplementing the
    normalization pipeline.
    """
    normalized = normalize_persian_text("" if text is None else str(text))
    if ascii_digits:
        normalized = to_ascii_digits(normalized)
    if split_joiners:
        normalized = normalized.replace("\u200c", " ")
    return " ".join(normalized.casefold().split())


def normalize_relational_text(text: object) -> str:
    """Canonical text form shared by spreadsheet indexing and Text-to-SQL."""
    return normalize_search_text(text, ascii_digits=True, split_joiners=True)


def clean_persian_query_variation(text: str) -> str:
    """Normalize an LLM-generated query variation and remove list prefixes."""
    return _persian_normalizer.clean_query_variation(text)
