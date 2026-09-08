"""Text and Markdown partitioning utilities."""

import os
import re

from unstructured.documents.elements import ElementMetadata, NarrativeText

from src.utils.persian_normalizer import normalize_persian_text


def _read_text_file(filename: str) -> str:
    payload = open(filename, "rb").read()
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        from charset_normalizer import from_bytes

        detected = from_bytes(payload).best()
        if detected is None:
            return payload.decode("utf-8", errors="replace")
        return str(detected)


def partition_plain_text_file(filename: str):
    """Parse plain text without Unstructured's optional spaCy model."""
    text = normalize_persian_text(_read_text_file(filename))
    if not text:
        return []
    blocks = [block.strip() for block in re.split(r"\n\s*\n+", text) if block.strip()]
    base_name = os.path.basename(filename)
    return [
        NarrativeText(
            text=block,
            metadata=ElementMetadata(filename=base_name, page_number=1),
        )
        for block in blocks
    ]


def partition_markdown_file(filename: str):
    """Use the canonical markdown adapter without NLP model dependencies."""
    from src.rag.ingestion.pymupdf4llm_partitioning import (
        markdown_page_to_elements,
    )

    elements = markdown_page_to_elements(_read_text_file(filename), 1)
    base_name = os.path.basename(filename)
    for element in elements:
        element.metadata.filename = base_name
    return elements
