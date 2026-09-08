"""PyMuPDF4LLM PDF Partitioning Module.

Converts LLM-ready Markdown into canonical Unstructured elements,
handling layout detection, tables, headings, and embedded base64 images.
"""

import base64
import binascii
import importlib
import inspect
import re
from html import escape
from typing import Any

from unstructured.documents.elements import (
    ElementMetadata,
    Image,
    NarrativeText,
    Table,
    Title,
)

from src.config.index import appConfig
from src.config.logging import get_logger
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)

# ─────────────────────────── Constants ───────────────────────────

# ─────────────────────────── Regex Patterns ───────────────────────────

_DATA_IMAGE = re.compile(
    r"(?:"
    r"!\[(?P<alt>[^\]]*)\]\(data:(?P<mime>image/[a-zA-Z0-9.+-]+);base64,(?P<data>[A-Za-z0-9+/=\s]+?)\)"
    r"|<img[^>]+src=[\"']?data:(?P<mime_html>image/[a-zA-Z0-9.+-]+);base64,(?P<data_html>[A-Za-z0-9+/=\s]+?)[\"' >]"
    r"|data:(?P<mime_bare>image/[a-zA-Z0-9.+-]+);base64,(?P<data_bare>[A-Za-z0-9+/=\s]+)"
    r")",
    re.IGNORECASE,
)

_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")

_INLINE_MARKUP = re.compile(
    r"\*{1,3}([^*]+)\*{1,3}" r"|\[([^\]]+)\]\([^)]+\)" r"|`([^`]+)`"
)

_TABLE_SEPARATOR = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")

_BLANK_LINE = re.compile(r"^\s*$")


# ─────────────────────────── Helpers ───────────────────────────


def _activate_pymupdf_layout(pymupdf: Any) -> bool:
    """Activate pymupdf.layout and return whether layout extraction is available."""
    try:
        importlib.import_module("pymupdf.layout")
        return getattr(pymupdf, "_get_layout", None) is not None
    except (ImportError, ModuleNotFoundError):
        return False


def _strip_inline_markup(text: str) -> str:
    """Strip inline markdown markup (bold, italic, links, code) while retaining text."""

    def _replacer(m: re.Match) -> str:
        return next(g for g in m.groups() if g is not None)

    return _INLINE_MARKUP.sub(_replacer, text).strip()


def _clean_heading(text: str) -> str:
    text = _strip_inline_markup(text)
    return normalize_persian_text(text)


def _split_markdown_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    cells = re.split(r"(?<!\\)\|", stripped)
    return [normalize_persian_text(cell.replace(r"\|", "|").strip()) for cell in cells]


def _markdown_table(lines: list[str]) -> tuple[str, str]:
    rows = [
        _split_markdown_row(line) for line in lines if not _TABLE_SEPARATOR.match(line)
    ]
    rows = [row for row in rows if any(cell for cell in row)]
    if not rows:
        return "", ""

    text = "\n".join(" | ".join(row) for row in rows)

    html_rows = []
    for row_index, row in enumerate(rows):
        tag = "th" if row_index == 0 else "td"
        cells_html = "".join(f"<{tag}>{escape(cell)}</{tag}>" for cell in row)
        html_rows.append(f"<tr>{cells_html}</tr>")

    html = "<table>" + "".join(html_rows) + "</table>"
    return text, html


def _decode_base64_image(
    encoded: str,
    page_number: int,
    max_bytes: int,
) -> bytes | None:
    """Validate and decode base64 image data string."""
    padding = encoded.count("=")
    estimated_bytes = (len(encoded) * 3) // 4 - padding

    if estimated_bytes <= 0:
        logger.warning(
            "pymupdf4llm_image_skipped_empty",
            page_number=page_number,
        )
        return None

    if estimated_bytes > max_bytes:
        logger.warning(
            "pymupdf4llm_image_skipped_size_limit",
            page_number=page_number,
            estimated_bytes=estimated_bytes,
            max_bytes=max_bytes,
        )
        return None

    try:
        return base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        logger.warning(
            "pymupdf4llm_invalid_base64_image_skipped",
            page_number=page_number,
            error=str(exc),
        )
        return None


def _extract_embedded_images(
    markdown: str,
    page_number: int,
    max_bytes: int | None = None,
    max_images: int | None = None,
) -> tuple[dict[str, Image], str]:
    """Extract base64 data URIs from markdown text, replace with markers, and return map of Image elements."""
    max_bytes = max_bytes or appConfig.get("pdf_max_image_bytes", 5_000_000)
    max_images = max_images or appConfig.get("pdf_max_images_per_page", 12)
    image_map: dict[str, Image] = {}
    seen: set[str] = set()

    def _replace_match(match: re.Match) -> str:
        if len(image_map) >= max_images:
            return ""
        groups = match.groupdict()
        raw_data = (
            groups.get("data")
            or groups.get("data_html")
            or groups.get("data_bare")
            or ""
        )
        mime_type = (
            groups.get("mime")
            or groups.get("mime_html")
            or groups.get("mime_bare")
            or "image/png"
        )
        encoded = re.sub(r"\s+", "", raw_data)

        if not encoded or encoded in seen:
            return ""
        seen.add(encoded)

        decoded = _decode_base64_image(encoded, page_number, max_bytes)
        if decoded is None:
            return ""

        alt_raw = groups.get("alt") or ""
        alt = normalize_persian_text(alt_raw)
        marker = f"__PYMUPDF_IMAGE_{len(image_map)}__"

        image_map[marker] = Image(
            text=alt or f"Document figure on page {page_number}",
            metadata=ElementMetadata(
                page_number=page_number,
                image_base64=encoded,
                image_mime_type=mime_type,
            ),
        )
        return f"\n{marker}\n"

    cleaned_markdown = _DATA_IMAGE.sub(_replace_match, markdown)
    return image_map, cleaned_markdown


# ─────────────────────────── Core Parser ───────────────────────────


class _TableAccumulator:
    """Accumulate markdown table lines reliably."""

    def __init__(self):
        self.lines: list[str] = []

    def reset(self):
        self.lines = []

    def is_table_row(self, line: str) -> bool:
        return "|" in line and bool(line.strip())

    def collect(self, lines: list[str], start_index: int) -> int:
        self.lines = [lines[start_index]]
        index = start_index + 1

        if index < len(lines) and _TABLE_SEPARATOR.match(lines[index]):
            self.lines.append(lines[index])
            index += 1
        else:
            self.lines = []
            return start_index + 1

        while index < len(lines) and self.is_table_row(lines[index]):
            if _TABLE_SEPARATOR.match(lines[index]):
                break
            self.lines.append(lines[index])
            index += 1

        return index


def markdown_page_to_elements(
    markdown: str,
    page_number: int,
) -> list:
    """Convert LLM-ready Markdown into structure-preserving Unstructured elements."""
    markdown = markdown or ""
    image_map, markdown = _extract_embedded_images(markdown, page_number)

    lines = markdown.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    elements = []
    paragraph_lines: list[str] = []
    table_acc = _TableAccumulator()

    def flush_paragraph():
        nonlocal paragraph_lines
        if not paragraph_lines:
            return
        text = normalize_persian_text(" ".join(paragraph_lines))
        paragraph_lines = []
        if text:
            elements.append(
                NarrativeText(
                    text=text,
                    metadata=ElementMetadata(page_number=page_number),
                )
            )

    index = 0
    while index < len(lines):
        line = lines[index]

        # ── Inline Image Marker ─────────────────────────
        stripped_line = line.strip()
        if stripped_line in image_map:
            flush_paragraph()
            elements.append(image_map[stripped_line])
            index += 1
            continue

        # ── Heading ──────────────────────────────────────
        heading_match = _HEADING.match(line)
        if heading_match:
            flush_paragraph()
            title = _clean_heading(heading_match.group(2))
            level = len(heading_match.group(1).strip())
            if title:
                meta = ElementMetadata(page_number=page_number)
                meta.heading_level = level
                elements.append(
                    Title(
                        text=title,
                        metadata=meta,
                    )
                )
            index += 1
            continue

        # ── Table ─────────────────────────────────────────
        if table_acc.is_table_row(line):
            next_index = index + 1
            if next_index < len(lines) and _TABLE_SEPARATOR.match(lines[next_index]):
                flush_paragraph()
                index = table_acc.collect(lines, index)
                if table_acc.lines:
                    text, html = _markdown_table(table_acc.lines)
                    if text:
                        table_el = Table(
                            text=text,
                            metadata=ElementMetadata(
                                page_number=page_number,
                                text_as_html=html,
                            ),
                        )
                        elements.append(table_el)
                continue

        # ── Blank line ────────────────────────────────────
        if _BLANK_LINE.match(line):
            flush_paragraph()
            index += 1
            continue

        # ── Regular text ─────────────────────────────────
        paragraph_lines.append(line.strip())
        index += 1

    flush_paragraph()
    return elements


# ─────────────────────────── PDF Partitioner ───────────────────────────


def _get_pymupdf4llm_kwargs(languages: list[str]) -> dict:
    """Return kwargs for pymupdf4llm.to_markdown after inspecting runtime signature."""
    import pymupdf4llm

    base_kwargs = {
        "page_chunks": True,
        "embed_images": True,
        "show_progress": False,
    }

    optional_kwargs = {
        "header": False,
        "footer": False,
        "force_text": True,
        "use_ocr": True,
        "ocr_language": "+".join(languages),
        "ocr_dpi": appConfig.get("pdf_ocr_dpi", 240),
    }

    try:
        sig = inspect.signature(pymupdf4llm.to_markdown)
        supported = set(sig.parameters.keys())
        for key, val in optional_kwargs.items():
            if key in supported:
                base_kwargs[key] = val
            else:
                logger.debug(
                    "pymupdf4llm_unsupported_param_skipped",
                    param=key,
                )
    except (TypeError, ValueError):
        base_kwargs.update(optional_kwargs)

    return base_kwargs


def partition_pdf_pymupdf4llm(
    filename: str,
    languages: list[str],
    require_layout: bool = True,
    page_numbers: list[int] | None = None,
) -> list:
    """Run the PyMuPDF4LLM layout/OCR parser with no network calls."""
    import pymupdf

    layout_available = _activate_pymupdf_layout(pymupdf)

    if require_layout and not layout_available:
        raise RuntimeError(
            "pymupdf-layout is not installed; refusing legacy mode because it "
            "does not provide the required layout/OCR quality guarantees"
        )

    if not layout_available:
        logger.warning(
            "pymupdf4llm_running_without_layout",
            filename=filename,
            note="Layout quality may be degraded",
        )

    import pymupdf4llm

    kwargs = _get_pymupdf4llm_kwargs(languages)
    selected_pages = None
    if page_numbers is not None:
        selected_pages = sorted({int(page) for page in page_numbers if int(page) >= 1})
        if not selected_pages:
            raise ValueError("PyMuPDF4LLM received no valid PDF page numbers")
        # pymupdf4llm accepts zero-based page indices while the ingestion
        # contract and source citations use one-based page numbers.
        kwargs["pages"] = [page - 1 for page in selected_pages]

    try:
        chunks = pymupdf4llm.to_markdown(filename, **kwargs)
    except Exception as exc:
        logger.error(
            "pymupdf4llm_extraction_failed",
            filename=filename,
            error=str(exc),
        )
        raise

    if isinstance(chunks, str):
        chunks = [{"metadata": {"page_number": 1}, "text": chunks}]
    elif isinstance(chunks, dict):
        chunks = [chunks]

    elements = []
    for chunk_index, chunk in enumerate(chunks):
        fallback_page_number = (
            selected_pages[chunk_index]
            if selected_pages is not None and chunk_index < len(selected_pages)
            else chunk_index + 1
        )
        if not isinstance(chunk, dict):
            logger.warning(
                "pymupdf4llm_unexpected_chunk_type",
                chunk_type=type(chunk).__name__,
                fallback_page=fallback_page_number,
            )
            continue

        metadata = chunk.get("metadata") or {}
        try:
            page_number = int(
                metadata.get("page_number")
                or metadata.get("page")
                or fallback_page_number
            )
        except (TypeError, ValueError):
            page_number = fallback_page_number

        page_elements = markdown_page_to_elements(
            chunk.get("text") or "",
            page_number,
        )
        elements.extend(page_elements)

    from src.rag.ingestion.element_context import normalize_elements_context

    return normalize_elements_context(elements, filename)
