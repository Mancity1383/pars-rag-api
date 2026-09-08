"""Element analysis and enrichment helpers used by ingestion."""

# Public compatibility imports below are intentional façade exports.
# ruff: noqa: F401

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.document_partitioning import partition_document
from src.rag.ingestion.json_partitioning import partition_json_file
from src.rag.ingestion.text_partitioning import (
    partition_markdown_file,
    partition_plain_text_file,
)
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)

__all__ = [
    "analyze_elements",
    "create_ai_summary",
    "get_page_number",
    "partition_document",
    "partition_json_file",
    "partition_markdown_file",
    "partition_plain_text_file",
    "separate_content_types",
]


def analyze_elements(elements):
    """Analyze the elements and return the summary"""

    text_count = 0
    table_count = 0
    image_count = 0
    title_count = 0
    other_count = 0
    code_count = 0
    structured_count = 0
    pages = set()
    total_characters = 0

    from src.rag.ingestion.chunking import classify_element

    # Go through each element and count what type it is
    for element in elements:
        content_class = classify_element(element)
        if content_class == "code":
            code_count += 1
        elif content_class == "structured":
            structured_count += 1
        total_characters += len(getattr(element, "text", "") or "")
        page_number = getattr(getattr(element, "metadata", None), "page_number", None)
        if page_number is not None:
            pages.add(page_number)
        element_name = type(
            element
        ).__name__  # __name__ is a special attribute that returns the class name like "Table" or "NarrativeText"

        if element_name == "Table":
            table_count += 1
        elif element_name == "Image":
            image_count += 1
        elif element_name in ["Title", "Header"]:
            title_count += 1
        elif element_name in ["NarrativeText", "Text", "ListItem", "FigureCaption"]:
            text_count += 1
        else:
            other_count += 1

    from src.rag.ingestion.pdf_quality import evaluate_partition

    quality = evaluate_partition(
        elements,
        total_pages=None,
        minimum_page_quality=appConfig["pdf_page_min_quality"],
    )

    return {
        "text": text_count,
        "tables": table_count,
        "images": image_count,
        "titles": title_count,
        "code": code_count,
        "structured": structured_count,
        "other": other_count,
        "pages": len(pages),
        "total_characters": total_characters,
        "quality_score": quality["score"],
        "low_quality_pages": len(quality["bad_pages"]),
        "dominant_content": max(
            {
                "text": text_count,
                "table": table_count,
                "image": image_count,
                "code": code_count,
                "structured": structured_count,
            },
            key={
                "text": text_count,
                "table": table_count,
                "image": image_count,
                "code": code_count,
                "structured": structured_count,
            }.get,
        ),
    }


def separate_content_types(chunk, source_type="file"):
    """Analyze what types of content are in a chunk"""
    is_url_source = source_type == "url"

    content_data = {
        "text": chunk.text,  # By default every chunk will have text so chunk.text will not be None.
        "tables": [],
        "images": [],
        "image_texts": [],
        "captions": [],
        "section_titles": [],
        "types": ["text"],
    }

    # Check for tables and images in original elements
    orig_elements = getattr(getattr(chunk, "metadata", None), "orig_elements", None)
    if orig_elements:
        for element in orig_elements:
            element_type = type(element).__name__

            # Handle tables
            if element_type == "Table":
                content_data["types"].append("table")
                table_html = (
                    getattr(element.metadata, "text_as_html", None) or element.text
                )
                content_data["tables"].append(table_html)

            elif element_type in {"Title", "Header"}:
                title = normalize_persian_text(
                    getattr(element, "text", "") or ""
                ).strip()
                if title:
                    content_data["section_titles"].append(title)

            elif element_type == "FigureCaption":
                caption = normalize_persian_text(
                    getattr(element, "text", "") or ""
                ).strip()
                if caption:
                    content_data["captions"].append(caption)

            # Handle images (skip for URL sources)
            elif (
                element_type in {"Image", "UnstructuredImage"}
                or getattr(getattr(element, "metadata", None), "image_base64", None)
            ) and not is_url_source:
                image_caption = normalize_persian_text(
                    getattr(getattr(element, "metadata", None), "caption", "") or ""
                ).strip()
                if image_caption:
                    content_data["captions"].append(image_caption)
                visible_text = normalize_persian_text(
                    getattr(element, "text", "") or ""
                ).strip()
                if visible_text:
                    content_data["image_texts"].append(visible_text)
                image_base64 = getattr(
                    getattr(element, "metadata", None), "image_base64", None
                )
                if image_base64:
                    content_data["types"].append("image")
                    mime_type = (
                        getattr(element.metadata, "image_mime_type", None)
                        or "image/jpeg"
                    )
                    content_data["images"].append(
                        f"data:{mime_type};base64,{image_base64}"
                    )

    # Atomic image chunks normally retain the Image in ``orig_elements``.
    # This fallback also covers adapters that copy visual metadata directly
    # onto the composite chunk.
    chunk_caption = normalize_persian_text(
        getattr(getattr(chunk, "metadata", None), "caption", "") or ""
    ).strip()
    if content_data["images"] and chunk_caption:
        content_data["captions"].append(chunk_caption)

    type_order = {
        "text": 0,
        "structured": 1,
        "table": 2,
        "image": 3,
        "code": 4,
    }
    content_data["types"] = sorted(
        set(content_data["types"]),
        key=lambda value: (type_order.get(value, 99), value),
    )
    for key in ("image_texts", "captions", "section_titles"):
        content_data[key] = list(dict.fromkeys(content_data[key]))
    return content_data


def get_page_number(chunk, chunk_index):
    """Get page number from chunk or use fallback"""
    if hasattr(chunk, "metadata"):
        page_number = getattr(chunk.metadata, "page_number", None)
        if page_number is not None:
            return page_number

    # A chunk index is not a page number. Non-paginated formats are one
    # logical page, which keeps citations deterministic and honest.
    return 1


def create_ai_summary(
    text: str,
    tables_html: list = None,
    images_base64: list = None,
    content_type: str = "text",
) -> str:
    """Backward-compatible string view of grounded retrieval enrichment.

    Images are intentionally never sent to a text-only model. Callers that need
    the full structured payload should use ``create_grounded_enrichment``.
    """
    if not text and not tables_html and not images_base64:
        return text or ""

    tables_html = tables_html or []
    images_base64 = images_base64 or []
    from src.rag.ingestion.enrichment import (
        create_grounded_enrichment,
        create_visual_surrogate,
        render_enrichment_for_index,
    )

    if images_base64 and not tables_html and content_type == "image":
        enrichment = create_visual_surrogate(
            visible_text=text,
            image_count=len(images_base64),
        )
    else:
        enrichment = create_grounded_enrichment(
            text,
            content_type=content_type,
            tables=tables_html,
        )
    return render_enrichment_for_index(enrichment)
