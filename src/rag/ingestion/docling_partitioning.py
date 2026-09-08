"""Optional Docling PDF backend.

This module deliberately exposes Unstructured elements to the rest of the
application.  Docling is therefore an interchangeable parser backend rather
than a data-model dependency for chunking, storage, or retrieval.
"""

import base64
import gc
import hashlib
import io
import os
from typing import Any, Callable, List, Optional, Tuple, Union

from PIL import Image as PILImage
from unstructured.documents.elements import (
    ElementMetadata,
    FigureCaption,
    Formula,
    Image,
    ListItem,
    NarrativeText,
    Table,
    Title,
)

from src.config.logging import get_logger

# Import normalizer dynamically if available, otherwise fallback to passthrough
try:
    from src.utils.persian_normalizer import normalize_document_text
except ImportError:

    def normalize_document_text(text: str, languages=None) -> str:
        del languages
        return text


logger = get_logger(__name__)

_TITLE_LABELS = {"title", "section_header"}
_TABLE_LABELS = {"table", "document_index"}
_PICTURE_LABELS = {"picture", "chart"}
_FORMULA_LABELS = {"formula", "equation"}
_CAPTION_LABELS = {
    "caption",
    "figure_caption",
    "picture_caption",
    "table_caption",
}
_LIST_LABELS = {"list_item"}
_IGNORED_LABELS = {"page_header", "page_footer"}
_OCR_LANGUAGE_MAP = {
    "fas": "fa",
    "per": "fa",
    "eng": "en",
    "ara": "ar",
    "urd": "ur",
    "pus": "ps",
    "deu": "de",
    "fra": "fr",
    "spa": "es",
    "rus": "ru",
}


def _label_value(item: Any) -> str:
    label = getattr(item, "label", "")
    value = getattr(label, "value", label)
    return str(value).lower().rsplit(".", 1)[-1]


def _page_number(item: Any) -> int:
    provenance = getattr(item, "prov", None) or []
    if not provenance:
        return 1
    try:
        return max(1, int(provenance[0].page_no))
    except (AttributeError, TypeError, ValueError):
        return 1


def _call_document_method(
    item: Any, method_name: str, document: Any, default: Any = ""
) -> Any:
    method = getattr(item, method_name, None)
    if not callable(method):
        return default
    try:
        return method(doc=document)
    except TypeError:
        try:
            return method(document)
        except Exception:
            return default
    except Exception:
        return default


def _table_content(
    item: Any, document: Any, normalizer: Callable[[str], str]
) -> Tuple[str, Optional[str]]:
    markdown = _call_document_method(
        item,
        "export_to_markdown",
        document,
    )
    text = normalizer(markdown or getattr(item, "text", "") or "")
    html = _call_document_method(item, "export_to_html", document)
    return text, html or None


def _picture_text(
    item: Any, document: Any, page_number: int, normalizer: Callable[[str], str]
) -> str:
    candidates = [
        getattr(item, "text", ""),
        _call_document_method(item, "caption_text", document),
    ]
    annotations = getattr(item, "annotations", None) or []
    for annotation in annotations:
        candidates.extend(
            [
                getattr(annotation, "text", ""),
                getattr(annotation, "description", ""),
            ]
        )
    text = normalizer("\n".join(str(value) for value in candidates if value))
    return text or f"Document figure on page {page_number}"


def _is_full_page_ocr_wrapper(item: Any, document: Any, page_number: int) -> bool:
    """Do not store a scanned page wrapper as a standalone figure."""
    if not (getattr(item, "children", None) or []):
        return False
    provenance = getattr(item, "prov", None) or []
    if not provenance:
        return False
    bbox = getattr(provenance[0], "bbox", None)
    pages = getattr(document, "pages", None) or {}
    page = pages.get(page_number) if hasattr(pages, "get") else None
    size = getattr(page, "size", None)
    try:
        bbox_area = abs(float(bbox.r) - float(bbox.l)) * abs(
            float(bbox.b) - float(bbox.t)
        )
        page_area = float(size.width) * float(size.height)
        return page_area > 0 and bbox_area / page_area >= 0.90
    except (AttributeError, TypeError, ValueError):
        return False


def _provenance_bbox(
    item: Any,
    document: Any,
    page_number: int,
) -> tuple[float, float, float, float] | None:
    """Convert Docling provenance to the canonical top-left coordinate system."""
    provenance = getattr(item, "prov", None) or []
    bbox = getattr(provenance[0], "bbox", None) if provenance else None
    if bbox is None:
        return None
    try:
        left = float(bbox.l)
        right = float(bbox.r)
        top = float(bbox.t)
        bottom = float(bbox.b)
    except (AttributeError, TypeError, ValueError):
        return None

    origin = str(getattr(bbox, "coord_origin", "")).casefold()
    if "bottom" in origin:
        pages = getattr(document, "pages", None) or {}
        page = pages.get(page_number) if hasattr(pages, "get") else None
        height = getattr(getattr(page, "size", None), "height", None)
        try:
            top, bottom = (
                float(height) - max(top, bottom),
                float(height) - min(top, bottom),
            )
        except (TypeError, ValueError):
            return None
    return min(left, right), min(top, bottom), max(left, right), max(top, bottom)


def _docling_metadata(
    item: Any,
    document: Any,
    filename: str,
    page_number: int,
) -> ElementMetadata:
    metadata = ElementMetadata(filename=filename, page_number=page_number)
    bbox = _provenance_bbox(item, document, page_number)
    if bbox is not None:
        metadata.bbox = bbox
    return metadata


def _encode_picture(
    image: Optional[PILImage.Image],
    max_pixels: int = 2097152,
    max_bytes: int = 1048576,
) -> Tuple[Optional[str], Optional[str]]:
    """Encode a bounded visual payload, preferring lossless PNG for diagrams."""
    if image is None:
        return None, None
    rendered = image.copy()
    pixel_count = max(1, rendered.width * rendered.height)
    if pixel_count > max_pixels:
        scale = (max_pixels / pixel_count) ** 0.5
        rendered.thumbnail(
            (
                max(1, int(rendered.width * scale)),
                max(1, int(rendered.height * scale)),
            )
        )

    output = io.BytesIO()
    rendered.save(output, format="PNG", optimize=True)
    payload = output.getvalue()
    mime_type = "image/png"
    if len(payload) > max_bytes:
        output = io.BytesIO()
        if rendered.mode not in {"RGB", "L"}:
            background = rendered.convert("RGBA")
            flattened = PILImage.new("RGB", background.size, "white")
            flattened.paste(background, mask=background.getchannel("A"))
            rendered = flattened
        elif rendered.mode != "RGB":
            rendered = rendered.convert("RGB")
        rendered.save(output, format="JPEG", quality=88, optimize=True)
        payload = output.getvalue()
        mime_type = "image/jpeg"
    if not payload or len(payload) > max_bytes:
        return None, None
    return base64.b64encode(payload).decode("ascii"), mime_type


def docling_document_to_elements(
    document: Any,
    filename: str,
    normalizer: Callable[[str], str] = normalize_document_text,
    max_image_pixels: int = 2097152,
    max_image_bytes: int = 1048576,
) -> List[Union[Title, NarrativeText, Table, Image]]:
    """Adapt a DoclingDocument to the application's canonical element model."""
    elements = []
    seen_images = set()
    base_name = os.path.basename(filename)

    for item, _level in document.iterate_items():
        label = _label_value(item)
        if not label or label in _IGNORED_LABELS:
            continue
        page_number = _page_number(item)
        metadata = _docling_metadata(item, document, base_name, page_number)

        if label in _TABLE_LABELS:
            text, html = _table_content(item, document, normalizer)
            if text:
                elements.append(
                    Table(
                        text=text,
                        metadata=metadata,
                    )
                )
                elements[-1].metadata.text_as_html = html
            continue

        if label in _PICTURE_LABELS:
            if _is_full_page_ocr_wrapper(item, document, page_number):
                continue
            picture = _call_document_method(
                item,
                "get_image",
                document,
                default=None,
            )
            encoded, mime_type = _encode_picture(
                picture,
                max_pixels=max_image_pixels,
                max_bytes=max_image_bytes,
            )
            if not encoded:
                logger.warning(
                    "docling_picture_without_payload_skipped",
                    page_number=page_number,
                    label=label,
                )
                continue
            digest = hashlib.sha256(encoded.encode("ascii")).hexdigest()
            dedupe_key = (page_number, digest)
            if dedupe_key in seen_images:
                continue
            seen_images.add(dedupe_key)
            elements.append(
                Image(
                    text=_picture_text(item, document, page_number, normalizer),
                    metadata=metadata,
                )
            )
            elements[-1].metadata.image_base64 = encoded
            elements[-1].metadata.image_mime_type = mime_type
            continue

        text = normalizer(getattr(item, "text", "") or "")
        if not text:
            continue
        if label in _FORMULA_LABELS:
            element_class = Formula
        elif label in _CAPTION_LABELS:
            element_class = FigureCaption
        elif label in _LIST_LABELS:
            element_class = ListItem
        elif label in _TITLE_LABELS:
            element_class = Title
        else:
            element_class = NarrativeText
        elements.append(
            element_class(
                text=text,
                metadata=metadata,
            )
        )
        if element_class is Title and _level is not None:
            try:
                elements[-1].metadata.heading_level = max(1, min(6, int(_level) or 1))
            except (TypeError, ValueError):
                pass

    from src.rag.ingestion.element_context import normalize_elements_context

    return normalize_elements_context(elements, filename)


def _docling_languages(languages: List[str]) -> List[str]:
    mapped = []
    for language in languages or []:
        code = _OCR_LANGUAGE_MAP.get(language.lower(), language.lower())
        if code and code not in mapped:
            mapped.append(code)
    return mapped or ["en"]


def _activate_system_trust_store() -> None:
    """Use the Windows/system CA store for model downloads when available."""
    try:
        import truststore

        truststore.inject_into_ssl()
    except (ImportError, NotImplementedError):
        pass


def _build_converter(
    languages: List[str],
    device: str = "auto",
    ocr_enabled: bool = True,
    image_scale: float = 2.0,
    timeout_seconds: int = 300,
    num_threads: int = 4,
    batch_size: int = 8,
    queue_size: int = 16,
) -> Any:
    _activate_system_trust_store()
    try:
        from docling.datamodel.accelerator_options import (
            AcceleratorDevice,
            AcceleratorOptions,
        )
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            EasyOcrOptions,
            PdfPipelineOptions,
            TableFormerMode,
        )
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as exc:
        raise RuntimeError(
            "Docling backend is not installed. Sync the supported environment with "
            "`py -3.12 scripts/bootstrap.py --profile full --models none`."
        ) from exc

    devices = {
        "auto": AcceleratorDevice.AUTO,
        "cpu": AcceleratorDevice.CPU,
        "cuda": AcceleratorDevice.CUDA,
        "mps": AcceleratorDevice.AUTO,
    }

    if device not in devices:
        raise ValueError(f"Device must be one of: {list(devices.keys())}")

    options = PdfPipelineOptions()
    options.do_ocr = ocr_enabled
    options.do_table_structure = True
    options.generate_picture_images = True
    options.images_scale = image_scale
    options.document_timeout = timeout_seconds
    options.enable_remote_services = False
    options.accelerator_options = AcceleratorOptions(
        num_threads=num_threads,
        device=devices[device],
    )

    options.ocr_batch_size = batch_size
    options.layout_batch_size = batch_size
    options.table_batch_size = batch_size
    options.queue_max_size = queue_size

    if options.do_ocr:
        options.ocr_options = EasyOcrOptions(
            lang=_docling_languages(languages),
            force_full_page_ocr=False,
        )
    if getattr(options, "table_structure_options", None) is not None:
        options.table_structure_options.do_cell_matching = True
        options.table_structure_options.mode = TableFormerMode.ACCURATE

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options),
        }
    )


def partition_pdf_docling(
    filename: str,
    languages: List[str],
    device: str = "auto",
    ocr_enabled: bool = True,
    image_scale: float = 2.0,
    timeout_seconds: int = 300,
    num_threads: int = 4,
    batch_size: int = 8,
    queue_size: int = 16,
    page_batch_size: int = 10,
    max_image_pixels: int = 2097152,
    max_image_bytes: int = 1048576,
    text_normalizer: Optional[Callable[[str], str]] = None,
    page_numbers: Optional[List[int]] = None,
) -> List[Union[Title, NarrativeText, Table, Image]]:
    """Parse one PDF locally with Docling and return canonical elements."""
    import fitz

    with fitz.open(filename) as source_document:
        total_pages = len(source_document)

    normalizer = text_normalizer or (
        lambda text: normalize_document_text(text, languages)
    )

    converter = _build_converter(
        languages=languages,
        device=device,
        ocr_enabled=ocr_enabled,
        image_scale=image_scale,
        timeout_seconds=timeout_seconds,
        num_threads=num_threads,
        batch_size=batch_size,
        queue_size=queue_size,
    )

    try:
        requested_pages = sorted(
            {
                page
                for page in (page_numbers or range(1, total_pages + 1))
                if 1 <= page <= total_pages
            }
        )
        if not requested_pages:
            raise ValueError("Docling received no valid PDF page numbers")

        page_ranges = []
        range_start = requested_pages[0]
        range_end = range_start
        for page_number in requested_pages[1:]:
            if (
                page_number == range_end + 1
                and page_number - range_start < page_batch_size
            ):
                range_end = page_number
                continue
            page_ranges.append((range_start, range_end))
            range_start = range_end = page_number
        page_ranges.append((range_start, range_end))

        elements = []
        for start_page, end_page in page_ranges:
            result = converter.convert(
                filename,
                raises_on_error=False,
                page_range=(start_page, end_page),
            )
            document = getattr(result, "document", None)
            errors = getattr(result, "errors", None) or []
            if errors:
                logger.warning(
                    "docling_page_batch_failed",
                    filename=filename,
                    page_range=[start_page, end_page],
                    errors=[str(error) for error in errors],
                )
                raise RuntimeError(
                    "Docling reported conversion errors for pages "
                    f"{start_page}-{end_page}; refusing partial output"
                )
            if document is None:
                raise RuntimeError(
                    "Docling conversion returned no document for pages "
                    f"{start_page}-{end_page}"
                )
            elements.extend(
                docling_document_to_elements(
                    document=document,
                    filename=filename,
                    normalizer=normalizer,
                    max_image_pixels=max_image_pixels,
                    max_image_bytes=max_image_bytes,
                )
            )
            del result
            del document
            gc.collect()

        if not elements:
            raise RuntimeError("Docling conversion returned no usable elements")

        logger.info(
            "docling_partition_completed",
            filename=filename,
            device=device,
            page_batch_size=page_batch_size,
            requested_pages=requested_pages,
            element_count=len(elements),
            images=sum(type(element).__name__ == "Image" for element in elements),
            tables=sum(type(element).__name__ == "Table" for element in elements),
        )
        return elements
    finally:
        del converter
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
