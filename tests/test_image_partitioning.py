from __future__ import annotations

import base64
import io
import re

import pytest
from PIL import Image as PILImage
from pydantic import ValidationError

from src.config.index import appConfig
from src.models.index import ProjectSettings
from src.rag.ingestion import image_partitioning, pdf_ocr
from src.rag.ingestion.chunking import chunk_elements_advanced
from src.rag.ingestion.document_partitioning import partition_document
from src.rag.ingestion.pdf_ocr import normalize_image_ocr_mode
from src.rag.ingestion.utils import separate_content_types

pytestmark = [pytest.mark.unit, pytest.mark.contract]


class _Tokenizer:
    def __call__(self, value: str, **_kwargs):
        matches = list(re.finditer(r"\w+|[^\w\s]", value, flags=re.UNICODE))
        return {
            "offset_mapping": [(match.start(), match.end()) for match in matches],
            "input_ids": list(range(len(matches))),
        }


def _write_image(path, *, size=(320, 180), image_format="PNG"):
    image = PILImage.new("RGB", size, "white")
    image.save(path, format=image_format)


def test_standalone_png_preserves_payload_ocr_and_filename_caption(tmp_path, monkeypatch):
    path = tmp_path / "فاکتور فروش.png"
    _write_image(path)
    monkeypatch.setattr(
        image_partitioning,
        "_ocr_figure_caption",
        lambda *_args, **_kwargs: "مبلغ کل Total 4200",
    )

    [element] = image_partitioning.partition_image_file(str(path))

    assert element.text == "مبلغ کل Total 4200"
    assert element.metadata.caption == "فاکتور فروش"
    assert element.metadata.image_mime_type == "image/png"
    assert element.metadata.image_width == 320
    assert element.metadata.image_height == 180
    decoded = base64.b64decode(element.metadata.image_base64, validate=True)
    with PILImage.open(io.BytesIO(decoded)) as stored:
        assert stored.size == (320, 180)


def test_image_ocr_mode_is_forwarded_and_engine_provenance_is_saved(
    tmp_path, monkeypatch
):
    path = tmp_path / "diagram.png"
    _write_image(path)
    observed = {}

    def fake_ocr(*_args, **kwargs):
        observed["mode"] = kwargs["mode"]
        kwargs["result_metadata"].update(
            {"engine": "tesseract-psm-6", "confidence": 0.91}
        )
        return "Architecture Gateway"

    monkeypatch.setattr(image_partitioning, "_ocr_figure_caption", fake_ocr)

    [element] = partition_document(
        str(path),
        "png",
        image_ocr_mode="tesseract",
    )

    assert observed["mode"] == "tesseract"
    assert element.metadata.image_ocr_mode == "tesseract"
    assert element.metadata.image_ocr_engine == "tesseract-psm-6"
    assert element.metadata.image_ocr_confidence == 0.91


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("fallback", "auto"),
        ("best", "best-quality"),
        ("PaddleOCR", "paddle"),
        ("off", "disabled"),
        ("invalid", "auto"),
    ],
)
def test_image_ocr_mode_aliases_are_canonical(value, expected):
    assert normalize_image_ocr_mode(value) == expected


def test_auto_skips_second_engine_for_strong_paddle_but_best_quality_compares(
    monkeypatch,
):
    from src.rag.ingestion.paddleocr_local import local_paddleocr

    monkeypatch.setattr(local_paddleocr, "available", lambda: True)
    monkeypatch.setattr(
        local_paddleocr,
        "recognize",
        lambda _payload: [
            {
                "text": "Reliable OCR result",
                "score": 0.95,
                "bbox": [0, 0, 100, 20],
            }
        ],
    )
    tesseract_checks = 0

    def tesseract_ready(_languages):
        nonlocal tesseract_checks
        tesseract_checks += 1
        return False

    monkeypatch.setattr(pdf_ocr, "_tesseract_ready", tesseract_ready)
    image = PILImage.new("RGB", (200, 80), "white")

    auto_details = {}
    auto_text = pdf_ocr._ocr_figure_caption(
        image,
        ["fas", "eng"],
        1,
        mode="auto",
        result_metadata=auto_details,
    )
    assert auto_text == "Reliable OCR result"
    assert auto_details["engine"] == "paddleocr"
    assert tesseract_checks == 0

    best_details = {}
    best_text = pdf_ocr._ocr_figure_caption(
        image,
        ["fas", "eng"],
        1,
        mode="best-quality",
        result_metadata=best_details,
    )
    assert best_text == "Reliable OCR result"
    assert best_details["engine"] == "paddleocr"
    assert tesseract_checks == 1


def test_disabled_ocr_does_not_touch_any_engine(monkeypatch):
    from src.rag.ingestion.paddleocr_local import local_paddleocr

    def unexpected(*_args, **_kwargs):
        raise AssertionError("OCR engine must not be touched in disabled mode")

    monkeypatch.setattr(local_paddleocr, "available", unexpected)
    monkeypatch.setattr(pdf_ocr, "_tesseract_ready", unexpected)

    details = {}
    result = pdf_ocr._ocr_figure_caption(
        PILImage.new("RGB", (40, 40), "white"),
        ["eng"],
        1,
        mode="disabled",
        result_metadata=details,
    )

    assert result == ""
    assert details == {"mode": "disabled", "engine": "none", "confidence": 0.0}


def test_project_settings_reject_unknown_image_ocr_policy():
    values = {
        "embedding_model": "local",
        "rag_strategy": "hybrid",
        "chunks_per_search": 20,
        "final_context_size": 8,
        "similarity_threshold": 0.3,
        "number_of_queries": 3,
        "reranking_enabled": True,
        "reranking_model": "local",
        "vector_weight": 0.7,
        "keyword_weight": 0.3,
    }

    settings = ProjectSettings(**values, image_ocr_mode="best-quality")
    assert settings.image_ocr_mode == "best-quality"
    with pytest.raises(ValidationError):
        ProjectSettings(**values, image_ocr_mode="silent-fallback")


def test_image_dispatch_reaches_chunking_and_multimodal_payload(tmp_path, monkeypatch):
    path = tmp_path / "network diagram.jpg"
    _write_image(path, image_format="JPEG")
    monkeypatch.setattr(
        image_partitioning,
        "_ocr_figure_caption",
        lambda *_args, **_kwargs: "Gateway API Database",
    )

    elements = partition_document(str(path), "jpg")
    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=_Tokenizer(),
        max_tokens=64,
        overlap_tokens=0,
    )

    assert len(chunks) == 1
    assert metrics["content_types"] == {"image": 1}
    content = separate_content_types(chunks[0])
    assert content["types"] == ["text", "image"]
    assert content["images"][0].startswith("data:image/jpeg;base64,")
    assert "Gateway API Database" in content["image_texts"]


def test_corrupt_image_is_rejected(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not-an-image")

    with pytest.raises(ValueError, match="valid supported image"):
        image_partitioning.partition_image_file(str(path))


def test_upload_preflight_uses_real_image_bytes_not_only_extension(tmp_path):
    path = tmp_path / "valid.png"
    _write_image(path, size=(64, 32))

    image_format, width, height = image_partitioning.validate_image_upload(
        path.read_bytes(), "renamed.JPG"
    )

    assert (image_format, width, height) == ("PNG", 64, 32)
    with pytest.raises(ValueError, match="valid supported image"):
        image_partitioning.validate_image_upload(b"fake", "fake.png")
    with pytest.raises(ValueError, match="Unsupported image extension"):
        image_partitioning.validate_image_upload(path.read_bytes(), "image.svg")


def test_image_pixel_bomb_limit_is_enforced_before_ocr(tmp_path, monkeypatch):
    path = tmp_path / "large.png"
    _write_image(path, size=(1100, 1000))
    monkeypatch.setitem(appConfig, "image_ingestion_max_pixels", 1_000_000)
    called = False

    def unexpected_ocr(*_args, **_kwargs):
        nonlocal called
        called = True
        return ""

    monkeypatch.setattr(image_partitioning, "_ocr_figure_caption", unexpected_ocr)

    with pytest.raises(ValueError, match="pixel ingestion limit"):
        image_partitioning.partition_image_file(str(path))
    assert called is False
