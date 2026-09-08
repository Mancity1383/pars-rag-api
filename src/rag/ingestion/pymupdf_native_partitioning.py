"""Fast, deterministic PDF text-layer baseline with no OCR or layout model.

This module intentionally stays small.  It exists as the paper's native-text
single-parser control, not as a replacement for the structure-aware production
parser.  Keeping it separate prevents an OCR-capable library default from
silently contaminating the baseline.
"""

from unstructured.documents.elements import ElementMetadata, NarrativeText

from src.rag.ingestion.pdf_rtl import spatial_blocks_to_logical_text
from src.utils.persian_normalizer import normalize_persian_text


def partition_pdf_pymupdf_native(
    filename: str,
    page_numbers: list[int] | None = None,
) -> list:
    """Extract sorted native text blocks only; never rasterize or invoke OCR."""
    import fitz

    elements = []
    with fitz.open(filename) as document:
        if page_numbers is None:
            selected_pages = list(range(1, len(document) + 1))
        else:
            selected_pages = sorted(
                {
                    int(page)
                    for page in page_numbers
                    if 1 <= int(page) <= len(document)
                }
            )
            if not selected_pages:
                raise ValueError("PyMuPDF native parser received no valid page numbers")

        for page_number in selected_pages:
            page = document[page_number - 1]
            words = page.get_text("words", sort=False) or []
            logical_blocks = spatial_blocks_to_logical_text(words)
            if not logical_blocks:
                logical_blocks = [
                    str(block[4] or "")
                    for block in (page.get_text("blocks", sort=True) or [])
                    if len(block) <= 6 or int(block[6]) == 0
                ]
            for block_index, block_text in enumerate(logical_blocks):
                text = normalize_persian_text(block_text)
                if not text:
                    continue
                metadata = ElementMetadata(page_number=page_number)
                metadata.native_block_index = block_index
                elements.append(NarrativeText(text=text, metadata=metadata))

    from src.rag.ingestion.element_context import normalize_elements_context

    return normalize_elements_context(elements, filename)


__all__ = ["partition_pdf_pymupdf_native"]
