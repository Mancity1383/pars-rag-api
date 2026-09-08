"""DOCX Document Partitioning with Image Extraction.

This module partitions DOCX/DOC documents into canonical Unstructured elements,
including NarrativeText, Title, Table, ListItem, and Image elements with base64 payloads.
"""

import base64
import hashlib
import io
import mimetypes
import os
import posixpath
import re
import shutil
import tempfile
import zipfile
from typing import Any

from lxml import etree
from PIL import Image as PILImage
from unstructured.documents.elements import (
    ElementMetadata,
    Footer,
    Header,
    Image,
    ListItem,
    NarrativeText,
    PageBreak,
    Table,
    Title,
)
from unstructured.partition.docx import partition_docx

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.element_context import normalize_elements_context
from src.rag.ingestion.office_common import (
    infer_header_row_count,
    rows_to_table_element,
)
from src.utils.document_heuristics import is_toc_marker
from src.utils.persian_normalizer import (
    normalize_document_text as normalize_persian_text,
)

logger = get_logger(__name__)

_IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
    ".tiff": "image/tiff",
    ".svg": "image/svg+xml",
}

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W_DEL = f"{{{W_NS}}}del"
W_INS = f"{{{W_NS}}}ins"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

_HARD_SENTENCE_ENDINGS = frozenset({".", "؟", "!", "?"})
_SOFT_SENTENCE_ENDINGS = frozenset({":", "؛"})
_SENTENCE_TERMINATOR = re.compile(r"[.!؟!?]+(?=\s|$)")
_BULLET_CHARS = frozenset({"•", "-", "–", "—", "●", "○", "▪", "◦", "☐", "☑", "✓"})

_DIGITS = r"0-9۰-۹٠-٩"
_LIST_PATTERN = re.compile(
    rf"""
    ^\s*
    (?:
        [•●○▪◦☐☑✓]
      |
        \(?[{_DIGITS}]+
        (?:[.\-][{_DIGITS}]+){{0,5}}
        \)?
        [.)\-]
      |
        \(?[A-Za-zآ-ی]\)?
        [.)\-]
      |
        \(?[IVXLCDMivxlcdm]{{1,6}}\)?
        [.)]
    )
    \s+
    """,
    re.VERBOSE,
)

_MIN_IMAGE_SIZE_PX = 15
_MIN_IMAGE_BYTES = 30
_DEFAULT_MIME = "image/png"


def _process_document_xml(
    data: bytes,
    filename: str,
    rev_found: bool,
) -> tuple[bytes, bool]:
    """Process document XML data to strip tracked deletions and unwrap insertions safely."""
    try:
        parser = etree.XMLParser(recover=True, remove_comments=True)
        tree = etree.fromstring(data, parser=parser)

        dels = tree.findall(f".//{W_DEL}")
        inss = tree.findall(f".//{W_INS}")

        if not (dels or inss):
            return data, rev_found

        for del_elem in dels:
            parent = del_elem.getparent()
            if parent is not None:
                parent.remove(del_elem)

        for ins_elem in inss:
            parent = ins_elem.getparent()
            if parent is not None:
                idx = list(parent).index(ins_elem)
                for child in list(ins_elem):
                    parent.insert(idx, child)
                    idx += 1
                parent.remove(ins_elem)

        return (
            etree.tostring(tree, xml_declaration=True, encoding="utf-8"),
            True,
        )
    except etree.XMLSyntaxError as exc:
        logger.warning("docx_xml_parse_failed", filename=filename, error=str(exc))
        return data, rev_found
    except Exception as exc:
        logger.warning("docx_xml_process_failed", filename=filename, error=str(exc))
        return data, rev_found


def accept_all_revisions(filename: str) -> tuple[str, bool]:
    """Accept track changes in DOCX (remove w:del, unwrap w:ins) and return cleaned file path."""
    if not os.path.exists(filename) or not zipfile.is_zipfile(filename):
        return filename, False

    temp_dir = tempfile.mkdtemp()
    try:
        clean_filename = os.path.join(temp_dir, f"cleaned_{os.path.basename(filename)}")
        rev_found = False

        with zipfile.ZipFile(filename, "r") as zin:
            with zipfile.ZipFile(clean_filename, "w", zipfile.ZIP_DEFLATED) as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if (
                        item.filename == "word/document.xml"
                        or re.fullmatch(
                            r"word/(?:header|footer)\d+\.xml",
                            item.filename,
                        )
                        or item.filename in {"word/footnotes.xml", "word/endnotes.xml"}
                    ):
                        data, rev_found = _process_document_xml(
                            data, filename, rev_found
                        )
                    zout.writestr(item, data)

        if rev_found:
            return clean_filename, True

        shutil.rmtree(temp_dir, ignore_errors=True)
        return filename, False

    except Exception as exc:
        logger.warning("accept_all_revisions_failed", filename=filename, error=str(exc))
        shutil.rmtree(temp_dir, ignore_errors=True)
        return filename, False


def _looks_like_narrative(text: str) -> bool:
    """Return True if title text looks like narrative text rather than a concise heading."""
    stripped = text.strip()
    if not stripped:
        return False
    word_count = len(stripped.split())
    sentence_count = len(_SENTENCE_TERMINATOR.findall(stripped))

    if len(stripped) > appConfig.get("docx_title_max_chars", 160):
        return True

    if stripped[-1] in _HARD_SENTENCE_ENDINGS:
        return True

    if sentence_count >= 2:
        return True

    if stripped[-1] in _SOFT_SENTENCE_ENDINGS and word_count >= 14:
        return True

    return False


def _looks_like_list_item(text: str) -> bool:
    """Return True if text begins with a bullet character or numbering format."""
    return text[0] in _BULLET_CHARS or bool(_LIST_PATTERN.match(text))


def _reclassify_element(el: Any) -> Any:
    """Reclassify element based on text length, sentence endings, or list markers."""
    text = getattr(el, "text", "") or ""
    text = text.strip()

    if not text:
        return el

    if isinstance(el, Title):
        if _looks_like_narrative(text):
            return NarrativeText(text=el.text, metadata=el.metadata)

    if not isinstance(el, ListItem):
        if _looks_like_list_item(text):
            return ListItem(text=el.text, metadata=el.metadata)

    return el


def _fix_element_types(elements: list) -> list:
    """Post-process elements to correct misclassified Title and ListItem elements."""
    result = []
    for el in elements:
        text = getattr(el, "text", "") or ""
        is_image = isinstance(el, Image)
        is_page_break = isinstance(el, PageBreak)

        if not text.strip() and not is_image and not is_page_break:
            continue

        result.append(_reclassify_element(el))

    return result


def _normalize_elements(elements: list, filename: str) -> list:
    """Delegate element normalization and metadata enrichment to shared element_context module."""
    return normalize_elements_context(elements, filename)


def _cleanup_temp(target_filename: str, is_temp: bool) -> None:
    """Clean up temporary directory used for cleaned docx."""
    if not is_temp or not os.path.exists(target_filename):
        return
    try:
        shutil.rmtree(os.path.dirname(target_filename), ignore_errors=True)
    except Exception:
        pass


def _extract_docx_media_images(filename: str) -> list:
    """Extract embedded images from a DOCX zip archive as Image elements."""
    image_elements = []
    seen_digests = set()
    base_name = os.path.basename(filename)
    max_bytes = appConfig.get("docling_max_image_bytes", 5_000_000)

    try:
        if not zipfile.is_zipfile(filename):
            return []

        with zipfile.ZipFile(filename, "r") as docx_zip:
            media_pages = _docx_media_page_map(docx_zip)
            media_files = [
                name
                for name in docx_zip.namelist()
                if name.startswith("word/media/") and not name.endswith("/")
            ]

            for index, media_name in enumerate(media_files, start=1):
                try:
                    ext = os.path.splitext(media_name)[1].lower()
                    mime_type = (
                        _IMAGE_MIME_TYPES.get(ext)
                        or mimetypes.guess_type(media_name)[0]
                        or _DEFAULT_MIME
                    )

                    image_bytes = docx_zip.read(media_name)
                    if (
                        not image_bytes
                        or len(image_bytes) < _MIN_IMAGE_BYTES
                        or len(image_bytes) > max_bytes
                    ):
                        continue

                    # Verify valid image using PIL
                    try:
                        with PILImage.open(io.BytesIO(image_bytes)) as pil_img:
                            width, height = pil_img.size
                            if (
                                width < _MIN_IMAGE_SIZE_PX
                                or height < _MIN_IMAGE_SIZE_PX
                            ):
                                continue
                    except Exception:
                        if mime_type not in _IMAGE_MIME_TYPES.values():
                            continue

                    encoded = base64.b64encode(image_bytes).decode("ascii")
                    digest = hashlib.sha256(image_bytes).hexdigest()
                    if digest in seen_digests:
                        continue
                    seen_digests.add(digest)

                    image_elements.append(
                        Image(
                            text=f"Embedded document image {index}",
                            metadata=ElementMetadata(
                                filename=base_name,
                                page_number=media_pages.get(media_name, 1),
                                image_base64=encoded,
                                image_mime_type=mime_type,
                            ),
                        )
                    )
                except Exception as exc:
                    logger.warning(
                        "docx_media_image_extraction_failed",
                        filename=filename,
                        media_name=media_name,
                        error=str(exc),
                    )
    except Exception as exc:
        logger.warning(
            "docx_zip_read_failed",
            filename=filename,
            error=str(exc),
        )

    return image_elements


def _docx_media_page_map(docx_zip: zipfile.ZipFile) -> dict[str, int]:
    """Map embedded media to rendered pages using document-order page breaks."""
    try:
        document = etree.fromstring(
            docx_zip.read("word/document.xml"),
            parser=etree.XMLParser(recover=True),
        )
        relationships = etree.fromstring(
            docx_zip.read("word/_rels/document.xml.rels"),
            parser=etree.XMLParser(recover=True),
        )
    except Exception:
        return {}
    rel_targets = {}
    for relationship in relationships:
        rel_id = relationship.get("Id")
        target = relationship.get("Target") or ""
        if rel_id and target:
            rel_targets[rel_id] = posixpath.normpath(
                posixpath.join("word", target.lstrip("/"))
            )

    page = 1
    result = {}
    for node in document.iter():
        if node.tag == f"{{{W_NS}}}lastRenderedPageBreak" or (
            node.tag == f"{{{W_NS}}}br"
            and node.get(f"{{{W_NS}}}type") == "page"
        ):
            page += 1
        elif node.tag == f"{{{A_NS}}}blip":
            rel_id = node.get(f"{{{R_NS}}}embed")
            target = rel_targets.get(rel_id)
            if target:
                result.setdefault(target, page)
    return result


def _enrich_docx_tables(elements: list, filename: str) -> list:
    """Render table rows as header-aware sentences for stronger retrieval."""
    enriched = []
    table_index = 0
    for element in elements:
        if not isinstance(element, Table):
            enriched.append(element)
            continue
        table_index += 1
        html_text = getattr(element.metadata, "text_as_html", None) or ""
        try:
            root = etree.HTML(html_text)
            row_nodes = root.xpath("//tr")
            rows = [
                ["".join(cell.itertext()) for cell in row.xpath("./th|./td")]
                for row in row_nodes
            ]
            explicit_header_rows = 0
            for row in row_nodes:
                if row.xpath("./th"):
                    explicit_header_rows += 1
                else:
                    break
            header_row_count = _docx_header_row_count(
                rows,
                explicit_header_rows,
            )
            page_number = element.metadata.page_number or 1
            if (
                len(rows) == 1
                and len(rows[0]) == 1
                and normalize_persian_text(rows[0][0])
            ):
                enriched.append(
                    NarrativeText(
                        text=normalize_persian_text(rows[0][0]),
                        metadata=element.metadata,
                    )
                )
                continue
            replacement = rows_to_table_element(
                rows,
                filename=filename,
                page_number=page_number,
                page_name=f"Document page {page_number}",
                table_id=f"docx:{table_index}",
                header_row_count=header_row_count,
            )
            if replacement is not None:
                # Preserve original metadata fields not produced by the native
                # serializer while improving searchable table text.
                replacement.metadata.orig_elements = [element]
                enriched.append(replacement)
                continue
        except Exception as exc:
            logger.debug(
                "docx_table_enrichment_skipped",
                table_index=table_index,
                error=str(exc),
            )
        enriched.append(element)
    return enriched


def _unstructured_docx_ready() -> bool:
    """Return whether the DOCX partition function itself is callable.

    Unstructured versions differ in their optional NLP dependencies. The
    actual call is the authoritative readiness check and already has a native
    fallback, so an English spaCy package must not gate non-English DOCX files.
    """
    return callable(partition_docx)


def _is_toc_content_control(element) -> bool:
    """Avoid indexing a generated table-of-contents as duplicate content."""
    values = [
        str(value).lower()
        for value in element.xpath(
            ".//w:sdtPr//w:docPartGallery/@w:val"
            " | .//w:sdtPr//w:alias/@w:val"
            " | .//w:sdtPr//w:tag/@w:val",
            namespaces={"w": W_NS},
        )
    ]
    return any(is_toc_marker(value) for value in values)


def _iter_native_blocks(container, parent):
    """Yield paragraphs/tables in document order, including content controls."""
    from docx.table import Table as DocxTable
    from docx.text.paragraph import Paragraph

    for child in container.iterchildren():
        local_name = etree.QName(child).localname
        if local_name == "p":
            yield Paragraph(child, parent)
        elif local_name == "tbl":
            yield DocxTable(child, parent)
        elif local_name == "sdt":
            if _is_toc_content_control(child):
                continue
            content = child.find(f"{{{W_NS}}}sdtContent")
            if content is not None:
                yield from _iter_native_blocks(content, parent)
        elif local_name in {"customXml", "smartTag"}:
            yield from _iter_native_blocks(child, parent)


def _native_cell_text(cell) -> str:
    """Read all visible cell paragraphs, including nested content controls."""
    paragraphs = []
    for paragraph in cell._tc.xpath(".//w:p"):
        text = "".join(paragraph.xpath(".//w:t/text()"))
        if text:
            paragraphs.append(text)
    return normalize_persian_text("\n".join(paragraphs))


def _docx_header_row_count(
    rows: list[list[str]],
    explicit_header_rows: int = 0,
) -> int:
    """Resolve Word's inherently ambiguous table-header convention."""
    if explicit_header_rows:
        return explicit_header_rows
    mode = appConfig.get("docx_table_header_mode", "first")
    if mode == "none":
        return 0
    if mode == "auto":
        return infer_header_row_count(rows)
    return int(bool(rows))


def _native_paragraph_class(paragraph, text: str):
    """Classify native paragraphs from OOXML semantics before style labels."""
    node = paragraph._p
    if node.xpath("./w:pPr/w:outlineLvl"):
        return Title
    if node.xpath("./w:pPr/w:numPr"):
        return ListItem

    style = getattr(paragraph, "style", None)
    style_id = (getattr(style, "style_id", "") or "").casefold()
    style_name = (getattr(style, "name", "") or "").casefold()
    if any(marker in style_id for marker in ("heading", "title", "subtitle")):
        return Title
    if any(marker in style_id for marker in ("list", "bullet", "number")):
        return ListItem
    # Style names remain a last-resort compatibility fallback for documents
    # whose producers omit outline/numbering OOXML.
    if style_name.startswith(("heading", "title", "subtitle")):
        return Title
    if "list" in style_name or _looks_like_list_item(text):
        return ListItem
    return NarrativeText


def _native_paragraph_heading_level(paragraph) -> int:
    """Resolve OOXML/style heading depth for the dependency-light fallback."""
    levels = paragraph._p.xpath("./w:pPr/w:outlineLvl")
    if levels:
        from docx.oxml.ns import qn

        try:
            return max(1, min(6, int(levels[0].get(qn("w:val"))) + 1))
        except (TypeError, ValueError):
            return 1
    style = getattr(paragraph, "style", None)
    descriptor = " ".join(
        str(value or "")
        for value in (
            getattr(style, "style_id", ""),
            getattr(style, "name", ""),
        )
    ).casefold()
    match = re.search(r"heading\D*(\d+)", descriptor)
    if match:
        return max(1, min(6, int(match.group(1))))
    return 1


def _native_docx_elements(filename: str, original_filename: str) -> list:
    """Dependency-light DOCX fallback preserving block order and tables."""
    from docx import Document
    from docx.table import Table as DocxTable
    from docx.text.paragraph import Paragraph

    document = Document(filename)
    base_name = os.path.basename(original_filename)
    elements = []
    page_number = 1
    table_index = 0

    seen_headers = set()
    seen_footers = set()
    for section in document.sections:
        for paragraph in section.header.paragraphs:
            text = normalize_persian_text(paragraph.text or "")
            if text and text not in seen_headers:
                seen_headers.add(text)
                elements.append(
                    Header(
                        text=text,
                        metadata=ElementMetadata(
                            filename=base_name,
                            page_number=1,
                        ),
                    )
                )

    for block in _iter_native_blocks(document.element.body, document):
        if isinstance(block, Paragraph):
            text = normalize_persian_text(block.text or "")
            if text:
                metadata = ElementMetadata(
                    filename=base_name,
                    page_number=page_number,
                )
                element_class = _native_paragraph_class(block, text)
                if element_class is Title:
                    metadata.heading_level = _native_paragraph_heading_level(block)
                elements.append(element_class(text=text, metadata=metadata))

            page_breaks = sum(
                node.tag == f"{{{W_NS}}}lastRenderedPageBreak"
                or (
                    node.tag == f"{{{W_NS}}}br"
                    and node.get(f"{{{W_NS}}}type") == "page"
                )
                for node in block._p.iter()
            )
            page_number += page_breaks
            continue

        if isinstance(block, DocxTable):
            table_index += 1
            rows = [
                [_native_cell_text(cell) for cell in row.cells] for row in block.rows
            ]
            explicit_header_rows = 0
            for row in block.rows:
                if row._tr.xpath("./w:trPr/w:tblHeader"):
                    explicit_header_rows += 1
                else:
                    break
            header_row_count = _docx_header_row_count(
                rows,
                explicit_header_rows,
            )
            if len(rows) == 1 and len(rows[0]) == 1 and rows[0][0]:
                elements.append(
                    NarrativeText(
                        text=rows[0][0],
                        metadata=ElementMetadata(
                            filename=base_name,
                            page_number=page_number,
                        ),
                    )
                )
                continue
            table = rows_to_table_element(
                rows,
                filename=original_filename,
                page_number=page_number,
                page_name=f"Document page {page_number}",
                table_id=f"docx-native:{table_index}",
                header_row_count=header_row_count,
            )
            if table is not None:
                elements.append(table)

    for section in document.sections:
        for paragraph in section.footer.paragraphs:
            text = normalize_persian_text(paragraph.text or "")
            if text and text not in seen_footers:
                seen_footers.add(text)
                elements.append(
                    Footer(
                        text=text,
                        metadata=ElementMetadata(
                            filename=base_name,
                            page_number=page_number,
                        ),
                    )
                )

    logger.info(
        "docx_native_fallback_completed",
        filename=original_filename,
        element_count=len(elements),
    )
    return elements


def partition_docx_with_images(filename: str) -> list:
    """Partition a DOCX file into structured text, table, and image elements."""
    target_filename, is_temp = accept_all_revisions(filename)
    elements: list = []

    try:
        if _unstructured_docx_ready():
            raw_elements = partition_docx(
                filename=target_filename,
                infer_table_structure=True,
                include_page_breaks=True,
            )

            if raw_elements:
                fixed = _fix_element_types(raw_elements)
                elements = _normalize_elements(fixed, filename)
                elements = _enrich_docx_tables(elements, filename)
        else:
            logger.info(
                "docx_unstructured_spacy_unavailable_using_native",
                filename=filename,
            )
            elements = _native_docx_elements(target_filename, filename)
    except Exception as exc:
        logger.warning(
            "partition_docx_base_failed",
            filename=filename,
            error=str(exc),
        )
        try:
            elements = _native_docx_elements(target_filename, filename)
        except Exception as fallback_exc:
            logger.warning(
                "partition_docx_native_fallback_failed",
                filename=filename,
                error=str(fallback_exc),
                exc_info=True,
            )
    else:
        if not elements:
            elements = _native_docx_elements(target_filename, filename)
    finally:
        _cleanup_temp(target_filename, is_temp)

    # Extract images from DOCX package
    image_elements = _extract_docx_media_images(filename)
    if image_elements:
        elements.extend(image_elements)

    # Stable sort by page_number while preserving element document order
    elements_with_idx = list(enumerate(elements))
    elements_with_idx.sort(
        key=lambda pair: (
            getattr(pair[1].metadata, "page_number", 1) or 1,
            pair[0],
        )
    )
    elements = [el for _, el in elements_with_idx]
    elements = _normalize_elements(elements, filename)

    logger.info(
        "docx_partition_completed",
        filename=filename,
        total_elements=len(elements),
        image_count=len(image_elements),
    )

    return elements


def _convert_legacy_doc_with_word(filename: str) -> tuple[str, str]:
    """Convert binary DOC to DOCX with Microsoft Word on Windows.

    Returns ``(docx_path, temp_dir)``.  The caller owns cleanup.
    """
    if os.name != "nt":
        raise RuntimeError("Microsoft Word conversion is only available on Windows")
    temp_dir = tempfile.mkdtemp(prefix="legacy_doc_")
    output_path = os.path.join(
        temp_dir,
        f"{os.path.splitext(os.path.basename(filename))[0]}.docx",
    )
    word = None
    document = None
    pythoncom = None
    try:
        import pythoncom as _pythoncom
        from win32com.client import DispatchEx

        pythoncom = _pythoncom
        pythoncom.CoInitialize()
        word = DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        document = word.Documents.Open(
            os.path.abspath(filename),
            ReadOnly=True,
            AddToRecentFiles=False,
            ConfirmConversions=False,
        )
        # 16 = wdFormatDocumentDefault (.docx)
        document.SaveAs2(os.path.abspath(output_path), FileFormat=16)
        document.Close(False)
        document = None
        if not os.path.exists(output_path):
            raise RuntimeError("Microsoft Word did not create the DOCX output")
        return output_path, temp_dir
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    finally:
        if document is not None:
            try:
                document.Close(False)
            except Exception:
                pass
        if word is not None:
            try:
                word.Quit()
            except Exception:
                pass
        if pythoncom is not None:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass


def partition_legacy_doc(filename: str) -> list:
    """Partition binary Word documents with controlled platform fallbacks."""
    from unstructured.partition.doc import partition_doc

    try:
        return partition_doc(filename=filename)
    except Exception as primary_exc:
        logger.warning(
            "legacy_doc_unstructured_failed",
            filename=filename,
            error=str(primary_exc),
        )
        converted_path = None
        temp_dir = None
        try:
            converted_path, temp_dir = _convert_legacy_doc_with_word(filename)
            logger.info(
                "legacy_doc_converted_with_word",
                filename=filename,
            )
            return partition_docx_with_images(converted_path)
        except Exception as word_exc:
            raise RuntimeError(
                "Legacy DOC partitioning failed. Install LibreOffice so "
                "`soffice` is available, or install Microsoft Word with "
                "pywin32 on Windows. "
                f"Unstructured error: {primary_exc}; Word fallback: {word_exc}"
            ) from word_exc
        finally:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)
