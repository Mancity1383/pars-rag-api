from types import SimpleNamespace

import pytest
from PIL import Image as PILImage
from unstructured.documents.elements import ElementMetadata, NarrativeText

from src.rag.ingestion.docling_partitioning import (
    _docling_languages,
    _encode_picture,
    docling_document_to_elements,
    partition_pdf_docling,
)

pytestmark = pytest.mark.unit


def test_encode_picture_returns_valid_payload():
    img = PILImage.new("RGB", (100, 100), color="blue")
    encoded, mime_type = _encode_picture(img, max_pixels=50000, max_bytes=100000)
    assert encoded is not None
    assert mime_type in {"image/png", "image/jpeg"}


def test_docling_languages_mapping():
    mapped = _docling_languages(["fas", "eng", "ara"])
    assert mapped == ["fa", "en", "ar"]


def test_docling_preserves_formula_caption_and_list_semantics():
    class Document:
        def iterate_items(self):
            return iter(
                [
                    (SimpleNamespace(label="formula", text="E = mc²", prov=[]), 0),
                    (
                        SimpleNamespace(
                            label="figure_caption",
                            text="شکل معماری",
                            prov=[],
                        ),
                        0,
                    ),
                    (
                        SimpleNamespace(
                            label="list_item",
                            text="مرحله اول",
                            prov=[],
                        ),
                        0,
                    ),
                ]
            )

    elements = docling_document_to_elements(Document(), "sample.pdf")

    assert [type(element).__name__ for element in elements] == [
        "Formula",
        "FigureCaption",
        "ListItem",
    ]


def test_docling_can_process_only_requested_page_ranges(tmp_path, monkeypatch):
    import pytest

    fitz = pytest.importorskip("fitz")
    from src.rag.ingestion import docling_partitioning

    pdf_path = tmp_path / "five-pages.pdf"
    pdf = fitz.open()
    for _ in range(5):
        pdf.new_page()
    pdf.save(pdf_path)
    pdf.close()

    calls = []

    class Converter:
        def convert(self, filename, raises_on_error, page_range):
            calls.append(page_range)
            return SimpleNamespace(
                document=SimpleNamespace(page_number=page_range[0]),
                errors=[],
            )

    monkeypatch.setattr(
        docling_partitioning,
        "_build_converter",
        lambda **kwargs: Converter(),
    )
    monkeypatch.setattr(
        docling_partitioning,
        "docling_document_to_elements",
        lambda document, **kwargs: [
            NarrativeText(
                f"Page {document.page_number}",
                metadata=ElementMetadata(
                    page_number=document.page_number,
                ),
            )
        ],
    )

    elements = partition_pdf_docling(
        str(pdf_path),
        ["eng"],
        page_batch_size=2,
        page_numbers=[2, 3, 5],
    )

    assert calls == [(2, 3), (5, 5)]
    assert [element.metadata.page_number for element in elements] == [2, 5]
