"""Safe standalone-image ingestion with OCR and multimodal payload preservation."""

from __future__ import annotations

import base64
import io
import os
import re
from pathlib import Path

from PIL import Image as PILImage
from PIL import ImageOps, UnidentifiedImageError
from unstructured.documents.elements import ElementMetadata, Image

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.pdf_ocr import _ocr_figure_caption, normalize_image_ocr_mode
from src.utils.persian_normalizer import normalize_document_text

logger = get_logger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = frozenset(
    {"png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff"}
)
_SUPPORTED_PIL_FORMATS = frozenset(
    {"PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF"}
)
_UNHELPFUL_STEM = re.compile(r"^(?:img|image|photo|picture|scan|screenshot)[-_ ]*\d*$", re.I)


def _filename_caption(filename: str) -> str:
    stem = re.sub(r"[_-]+", " ", Path(filename).stem).strip()
    if not stem or _UNHELPFUL_STEM.fullmatch(stem):
        return ""
    return normalize_document_text(stem)


def validate_image_upload(payload: bytes, filename: str) -> tuple[str, int, int]:
    """Fast request-boundary validation without running OCR or re-encoding."""

    extension = Path(filename or "").suffix.casefold().lstrip(".")
    if extension not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {extension or 'none'}")
    max_file_bytes = max(
        100_000, int(appConfig.get("image_ingestion_max_file_bytes", 25_000_000))
    )
    if not payload:
        raise ValueError("Uploaded image is empty")
    if len(payload) > max_file_bytes:
        raise OverflowError(
            f"Uploaded image exceeds the {max_file_bytes}-byte ingestion limit"
        )
    try:
        with PILImage.open(io.BytesIO(payload)) as image:
            image_format = str(image.format or "").upper()
            width, height = image.size
            image.verify()
    except (UnidentifiedImageError, OSError, PILImage.DecompressionBombError) as exc:
        raise ValueError("Uploaded file is not a valid supported image") from exc
    if image_format not in _SUPPORTED_PIL_FORMATS:
        raise ValueError(f"Unsupported image format: {image_format or 'unknown'}")
    max_pixels = max(
        1_000_000, int(appConfig.get("image_ingestion_max_pixels", 40_000_000))
    )
    if width < 2 or height < 2:
        raise ValueError("Uploaded image dimensions are too small")
    if width * height > max_pixels:
        raise OverflowError(
            f"Uploaded image exceeds the {max_pixels}-pixel ingestion limit"
        )
    return image_format, width, height


def _has_alpha(image: PILImage.Image) -> bool:
    return image.mode in {"RGBA", "LA"} or (
        image.mode == "P" and "transparency" in image.info
    )


def _flatten_to_rgb(image: PILImage.Image) -> PILImage.Image:
    if not _has_alpha(image):
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    background = PILImage.new("RGBA", rgba.size, "white")
    return PILImage.alpha_composite(background, rgba).convert("RGB")


def _encode_for_rag(image: PILImage.Image, *, prefer_png: bool) -> tuple[bytes, str]:
    """Create a bounded static payload suitable for storage/provider input."""

    max_dimension = max(256, int(appConfig.get("image_ingestion_max_dimension", 2560)))
    max_bytes = max(100_000, int(appConfig.get("image_payload_max_bytes", 5_000_000)))
    working = image.copy()
    working.thumbnail((max_dimension, max_dimension), PILImage.Resampling.LANCZOS)

    if prefer_png:
        output = io.BytesIO()
        working.save(output, format="PNG", optimize=True)
        if output.tell() <= max_bytes:
            return output.getvalue(), "image/png"

    rgb = _flatten_to_rgb(working)
    quality = 90
    while True:
        output = io.BytesIO()
        rgb.save(output, format="JPEG", quality=quality, optimize=True, progressive=True)
        if output.tell() <= max_bytes:
            return output.getvalue(), "image/jpeg"
        if quality > 55:
            quality -= 10
            continue
        if min(rgb.size) <= 384:
            raise ValueError("Image cannot be reduced to the configured payload limit")
        rgb.thumbnail(
            (max(384, int(rgb.width * 0.8)), max(384, int(rgb.height * 0.8))),
            PILImage.Resampling.LANCZOS,
        )
        quality = 82


def partition_image_file(
    filename: str,
    *,
    ocr_mode: str | None = None,
) -> list[Image]:
    """Validate, normalize, OCR, and return one retrievable image element."""

    file_size = os.path.getsize(filename)
    max_file_bytes = max(
        100_000, int(appConfig.get("image_ingestion_max_file_bytes", 25_000_000))
    )
    if file_size <= 0:
        raise ValueError("Uploaded image is empty")
    if file_size > max_file_bytes:
        raise ValueError(
            f"Uploaded image exceeds the {max_file_bytes}-byte ingestion limit"
        )

    try:
        with PILImage.open(filename) as probe:
            image_format = str(probe.format or "").upper()
            width, height = probe.size
            probe.verify()
        if image_format not in _SUPPORTED_PIL_FORMATS:
            raise ValueError(f"Unsupported image format: {image_format or 'unknown'}")
        max_pixels = max(
            1_000_000, int(appConfig.get("image_ingestion_max_pixels", 40_000_000))
        )
        if width < 2 or height < 2:
            raise ValueError("Uploaded image dimensions are too small")
        if width * height > max_pixels:
            raise ValueError(
                f"Uploaded image exceeds the {max_pixels}-pixel ingestion limit"
            )

        with PILImage.open(filename) as opened:
            opened.seek(0)  # Animated/multi-frame inputs use a deterministic first frame.
            image = ImageOps.exif_transpose(opened).copy()
    except (UnidentifiedImageError, OSError, PILImage.DecompressionBombError) as exc:
        raise ValueError("Uploaded file is not a valid supported image") from exc

    configured_mode = appConfig.get("image_ocr_mode", "auto")
    if not appConfig.get("image_ocr_enabled", True):
        configured_mode = "disabled"
    selected_mode = normalize_image_ocr_mode(ocr_mode, configured_mode)
    ocr_text = ""
    ocr_result: dict[str, object] = {
        "mode": selected_mode,
        "engine": "none",
        "confidence": 0.0,
    }
    if selected_mode != "disabled":
        try:
            ocr_text = _ocr_figure_caption(
                image,
                list(appConfig.get("ocr_languages", ["fas", "eng"])),
                page_number=1,
                mode=selected_mode,
                result_metadata=ocr_result,
            )
        except Exception as exc:
            logger.warning(
                "standalone_image_ocr_failed",
                filename=os.path.basename(filename),
                error=str(exc),
            )

    payload, mime_type = _encode_for_rag(
        image,
        prefer_png=image_format == "PNG" or _has_alpha(image),
    )
    caption = _filename_caption(filename)
    metadata = ElementMetadata(
        filename=os.path.basename(filename),
        page_number=1,
        image_base64=base64.b64encode(payload).decode("ascii"),
        image_mime_type=mime_type,
    )
    metadata.caption = caption
    metadata.image_width = image.width
    metadata.image_height = image.height
    metadata.image_source_format = image_format.casefold()
    metadata.image_ocr_mode = selected_mode
    metadata.image_ocr_engine = str(ocr_result["engine"])
    metadata.image_ocr_confidence = float(ocr_result["confidence"])
    metadata.ocr_applied = selected_mode != "disabled"
    metadata.ocr_text_available = bool(ocr_text)
    return [Image(text=normalize_document_text(ocr_text), metadata=metadata)]
