"""Native, reading-order-aware PPTX parser.

Shape ordering, recursive group handling and bullet preservation are adapted
from the Apache-2.0 RAGFlow DeepDoc PPT parser. This implementation additionally
preserves tables, pictures, charts and speaker notes as canonical elements.
"""

import os

from unstructured.documents.elements import (
    ElementMetadata,
    Image,
    ListItem,
    NarrativeText,
    Table,
    Title,
)

from src.config.logging import get_logger
from src.rag.ingestion.office_common import (
    image_bytes_to_element,
    rows_to_table_element,
)
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)


def _shape_position(shape) -> tuple[int, int]:
    return (
        int(getattr(shape, "top", 0) or 0),
        int(getattr(shape, "left", 0) or 0),
    )


def _iter_shapes(shapes):
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    for shape in sorted(shapes, key=_shape_position):
        try:
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                yield from _iter_shapes(shape.shapes)
            else:
                yield shape
        except (AttributeError, NotImplementedError):
            yield shape


def _paragraph_is_bullet(paragraph) -> bool:
    try:
        return bool(
            paragraph._p.xpath("./a:pPr/a:buChar")
            or paragraph._p.xpath("./a:pPr/a:buAutoNum")
            or paragraph._p.xpath("./a:pPr/a:buBlip")
        )
    except Exception as exc:
        logger.debug("pptx_bullet_detection_failed", error=str(exc))
        return False


def _shape_alt_text(shape) -> str:
    try:
        properties = shape._element.xpath(".//p:cNvPr")
        if properties:
            return normalize_persian_text(
                properties[0].get("descr") or properties[0].get("title") or ""
            )
    except Exception as exc:
        logger.debug("pptx_alt_text_extraction_failed", error=str(exc))
    return ""


def _chart_text(shape, slide_name: str) -> str:
    try:
        chart = shape.chart
    except Exception as exc:
        logger.debug("pptx_chart_access_failed", error=str(exc))
        return ""
    lines = [f"Chart in {slide_name}"]
    try:
        if chart.has_title:
            title = chart.chart_title.text_frame.text
            if title:
                lines[0] = normalize_persian_text(title)
    except Exception as exc:
        logger.debug("pptx_chart_title_extraction_failed", error=str(exc))
    try:
        categories = [
            normalize_persian_text(str(value)) for value in chart.plots[0].categories
        ]
    except Exception as exc:
        logger.debug("pptx_chart_categories_failed", error=str(exc))
        categories = []
    try:
        for series in chart.series:
            name = normalize_persian_text(str(series.name or "Series"))
            values = list(series.values)
            if categories and len(categories) == len(values):
                lines.append(
                    name
                    + ": "
                    + "; ".join(
                        f"{category}={value}"
                        for category, value in zip(categories, values, strict=True)
                    )
                )
            else:
                lines.append(name + ": " + ", ".join(map(str, values)))
    except Exception as exc:
        logger.debug("pptx_chart_series_extraction_failed", error=str(exc))
    return "\n".join(lines) if len(lines) > 1 else ""


def partition_pptx_native(filename: str) -> list:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    presentation = Presentation(filename)
    elements = []
    seen_images: set[str] = set()
    base_name = os.path.basename(filename)

    for slide_number, slide in enumerate(presentation.slides, start=1):
        slide_name = f"Slide {slide_number}"
        for shape in _iter_shapes(slide.shapes):
            metadata = ElementMetadata(
                filename=base_name,
                page_number=slide_number,
                page_name=slide_name,
            )
            try:
                if getattr(shape, "has_table", False):
                    rows = [
                        [cell.text for cell in row.cells] for row in shape.table.rows
                    ]
                    table = rows_to_table_element(
                        rows,
                        filename=filename,
                        page_number=slide_number,
                        page_name=slide_name,
                        table_id=f"slide:{slide_number}:{shape.shape_id}",
                    )
                    if table is not None:
                        elements.append(table)
                    continue

                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    element = image_bytes_to_element(
                        shape.image.blob,
                        filename=filename,
                        page_number=slide_number,
                        page_name=slide_name,
                        description=(
                            _shape_alt_text(shape) or f"Embedded image in {slide_name}"
                        ),
                        seen=seen_images,
                    )
                    if element is not None:
                        elements.append(element)
                    continue

                if getattr(shape, "has_chart", False):
                    text = _chart_text(shape, slide_name)
                    if text:
                        elements.append(NarrativeText(text=text, metadata=metadata))
                    continue

                if getattr(shape, "has_text_frame", False):
                    is_title = False
                    try:
                        is_title = shape == slide.shapes.title
                    except Exception as exc:
                        logger.debug(
                            "pptx_title_shape_check_failed",
                            slide_number=slide_number,
                            error=str(exc),
                        )
                    for paragraph in shape.text_frame.paragraphs:
                        text = normalize_persian_text(paragraph.text or "")
                        if not text:
                            continue
                        if is_title:
                            metadata.heading_level = 1
                            elements.append(Title(text=text, metadata=metadata))
                        elif _paragraph_is_bullet(paragraph):
                            prefix = "  " * max(0, int(paragraph.level or 0))
                            elements.append(
                                ListItem(
                                    text=f"{prefix}{text}",
                                    metadata=metadata,
                                )
                            )
                        else:
                            elements.append(NarrativeText(text=text, metadata=metadata))
            except Exception as exc:
                logger.warning(
                    "pptx_shape_parse_failed",
                    slide_number=slide_number,
                    shape_id=getattr(shape, "shape_id", None),
                    error=str(exc),
                )

        try:
            notes = slide.notes_slide.notes_text_frame.text
            notes = normalize_persian_text(notes or "")
            # python-pptx may expose the slide image placeholder as notes text.
            if notes and notes.lower() not in {"slide image", slide_name.lower()}:
                elements.append(
                    NarrativeText(
                        text=f"Speaker notes:\n{notes}",
                        metadata=ElementMetadata(
                            filename=base_name,
                            page_number=slide_number,
                            page_name=slide_name,
                        ),
                    )
                )
        except Exception as exc:
            logger.debug(
                "pptx_notes_extraction_failed",
                slide_number=slide_number,
                error=str(exc),
            )

    if not elements:
        raise RuntimeError("Native PPTX parser returned no usable elements")
    logger.info(
        "pptx_native_partition_completed",
        filename=filename,
        slide_count=len(presentation.slides),
        element_count=len(elements),
        images=sum(isinstance(element, Image) for element in elements),
        tables=sum(isinstance(element, Table) for element in elements),
    )
    from src.rag.ingestion.element_context import normalize_elements_context

    return normalize_elements_context(elements, filename)
