"""Document-format dispatch and parser fallback orchestration."""

from unstructured.partition.ppt import partition_ppt
from unstructured.partition.pptx import partition_pptx

from src.config.logging import get_logger
from src.rag.ingestion.env_setup import configure_environment
from src.rag.ingestion.html_partitioning import partition_html_file
from src.rag.ingestion.image_partitioning import (
    SUPPORTED_IMAGE_EXTENSIONS,
    partition_image_file,
)
from src.rag.ingestion.json_partitioning import partition_json_file
from src.rag.ingestion.pdf_dispatch import partition_pdf_with_fallback
from src.rag.ingestion.text_partitioning import (
    partition_markdown_file,
    partition_plain_text_file,
)

logger = get_logger(__name__)


def _partition_pptx_with_fallback(filename: str):
    from src.rag.ingestion.pptx_partitioning import partition_pptx_native

    try:
        return partition_pptx_native(filename)
    except Exception as exc:
        logger.warning(
            "pptx_native_partition_failed_using_unstructured",
            filename=filename,
            error=str(exc),
            exc_info=True,
        )
        return partition_pptx(
            filename=filename,
            infer_table_structure=True,
        )


def _format_dispatch(filename: str, image_ocr_mode: str | None = None):
    from src.rag.ingestion.docx_partitioning import (
        partition_docx_with_images,
        partition_legacy_doc,
    )
    from src.rag.ingestion.spreadsheet_partitioning import partition_spreadsheet

    dispatch = {
        "pdf": lambda: partition_pdf_with_fallback(filename),
        "docx": lambda: partition_docx_with_images(filename),
        "doc": lambda: partition_legacy_doc(filename),
        "pptx": lambda: _partition_pptx_with_fallback(filename),
        "ppt": lambda: partition_ppt(filename=filename),
        "xlsx": lambda: partition_spreadsheet(filename),
        "xlsm": lambda: partition_spreadsheet(filename),
        "xltx": lambda: partition_spreadsheet(filename),
        "xltm": lambda: partition_spreadsheet(filename),
        "xls": lambda: partition_spreadsheet(filename),
        "csv": lambda: partition_spreadsheet(filename),
        "tsv": lambda: partition_spreadsheet(filename),
        "txt": lambda: partition_plain_text_file(filename),
        "md": lambda: partition_markdown_file(filename),
        "html": lambda: partition_html_file(filename),
        "htm": lambda: partition_html_file(filename),
        "json": lambda: partition_json_file(filename),
    }
    dispatch.update(
        {
            extension: lambda: partition_image_file(
                filename,
                ocr_mode=image_ocr_mode,
            )
            for extension in SUPPORTED_IMAGE_EXTENSIONS
        }
    )
    return dispatch


def partition_document(
    temp_file: str,
    file_type: str,
    source_type: str = "file",
    *,
    image_ocr_mode: str | None = None,
):
    """Partition one document and normalize tables at the shared boundary."""

    # This mutates process-wide OCR/thread configuration, so it belongs at an
    # explicit execution boundary rather than module import time.
    configure_environment()
    from src.rag.ingestion.element_context import normalize_elements_context
    from src.rag.ingestion.table_structure import canonicalize_table_elements

    def finalize(elements):
        canonical = canonicalize_table_elements(elements)
        return normalize_elements_context(canonical, temp_file)

    if (source_type or "file").lower() == "url":
        return finalize(partition_html_file(temp_file))

    kind = (file_type or "").lower()
    dispatch = _format_dispatch(temp_file, image_ocr_mode=image_ocr_mode)
    if kind not in dispatch:
        raise ValueError(f"Unsupported file_type: {file_type}")
    return finalize(dispatch[kind]())
