"""Deterministic structural markers shared by document parsers.

These helpers deliberately inspect text only.  They do not attempt to infer
page layout or visual semantics; callers should combine them with parser
metadata when that information is available.
"""

from __future__ import annotations

import re
import unicodedata

_TOC_HEADINGS = frozenset(
    {
        # English
        "table of contents",
        "contents",
        "toc",
        # Persian
        "فهرست مطالب",
        "فهرست مندرجات",
        "فهرست عناوین",
        "فهرست موضوعات",
        "فهرست کل",
        "فهرست سرفصل ها",
        "فهرست سرفصلها",
        "فهرست فصل ها",
        "فهرست فصلها",
        "فهرست بخش ها",
        "فهرست بخشها",
        "فهرست عمومی",
        "فهرست اشکال",
        "فهرست شکل ها",
        "فهرست شکلها",
        "فهرست تصاویر",
        "فهرست نمودارها",
        "فهرست جداول",
        "فهرست جدول ها",
        "فهرست جدولها",
        "فهرست نقشه ها",
        "فهرست",
        # Arabic
        "جدول المحتويات",
        "المحتويات",
        "فهرس المحتويات",
        "فهرس",
    }
)
_TOC_PAGE_SUFFIX = re.compile(r"[\s:_\-–—]+\d+\s*$")
_CAPTION_PREFIX = re.compile(
    r"(?im)^\s*(?:fig\.?|figure|diagram|chart|table|شکل|نمودار|تصویر|جدول|نقشه|دیاگرام|فلوچارت|طرح|عکس|پیوست|"
    r"شكل|مخطط|صورة)\b"
    r"(?:\s*(?:شماره\s*)?[\d۰-۹٠-٩]+(?:\s*[-–—.]\s*[\d۰-۹٠-٩]+)*\b|\s*[:.\-–—])"
)
_IMAGE_PLACEHOLDER = re.compile(
    r"(?i)^\s*(?:document\s+figure|image|figure|table|تصویر|شکل|نمودار|جدول|عکس|نقشه|طرح)"
    r"\s*(?:شماره\s*)?[\d۰-۹٠-٩]*"
    r"(?:\s+(?:on\s+)?page|\s+در\s+صفحه|\s+صفحه)?\s*[\d۰-۹٠-٩]*\s*$"
)


def normalize_marker_text(text: str) -> str:
    """Normalize Unicode, case, whitespace and Persian joining characters."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = normalized.replace("\u200c", " ")
    return " ".join(normalized.split())


def is_toc_marker(text: str) -> bool:
    """Return whether a line is a known TOC marker, optionally with a page."""
    clean = normalize_marker_text(text)
    if not clean:
        return False
    marker = _TOC_PAGE_SUFFIX.sub("", clean)
    return marker in _TOC_HEADINGS


def is_toc_heading(text: str) -> bool:
    """Return whether a short line is exactly a known TOC heading."""
    clean = normalize_marker_text(text)
    return bool(clean and len(clean) <= 80 and clean in _TOC_HEADINGS)


def is_figure_caption(text: str) -> bool:
    """Detect numbered or explicitly delimited figure captions."""
    return bool(text and _CAPTION_PREFIX.search(text))


def is_caption_placeholder(text: str) -> bool:
    """Detect a line that names an image but carries no descriptive content."""
    return bool(text and _IMAGE_PLACEHOLDER.fullmatch(text.strip()))
