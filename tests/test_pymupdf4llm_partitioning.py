import sys
from types import SimpleNamespace

import pytest

from src.rag.ingestion.element_context import normalize_elements_context
from src.rag.ingestion.pymupdf4llm_partitioning import markdown_page_to_elements

pytestmark = pytest.mark.unit


def test_pymupdf4llm_inline_image_reading_order():
    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    md_text = (
        "پاراگراف اولیه اول.\n\n"
        f"![لوگو](data:image/png;base64,{png_b64})\n\n"
        "پاراگراف ثانویه دوم."
    )

    elements = markdown_page_to_elements(md_text, page_number=5)

    assert len(elements) == 3
    assert type(elements[0]).__name__ == "NarrativeText"
    assert "پاراگراف اولیه" in elements[0].text
    assert type(elements[1]).__name__ in {"Image", "UnstructuredImage"}
    assert type(elements[2]).__name__ == "NarrativeText"
    assert "پاراگراف ثانویه" in elements[2].text
    assert elements[1].metadata.page_number == 5


def test_pymupdf4llm_exact_heading_hierarchy_content():
    md_text = "# فصل اول\n\n" "## احراز هویت\n\n" "توضیحات استفاده از کدهای دسترسی."

    elements = markdown_page_to_elements(md_text, page_number=2)
    normalized = normalize_elements_context(elements, "doc.pdf")

    text_el = next(el for el in normalized if type(el).__name__ == "NarrativeText")
    assert hasattr(text_el.metadata, "section_path")
    assert text_el.metadata.section_path == "فصل اول > احراز هویت"
    assert text_el.metadata.section_title == "احراز هویت"
    assert text_el.metadata.section_id.startswith("sec-")


def test_pymupdf4llm_image_receives_section_context():
    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    md_text = (
        "# سیستم طراحی\n\n"
        "## معماری شبکه\n\n"
        f"![دیاگرام شبکه](data:image/png;base64,{png_b64})"
    )

    elements = markdown_page_to_elements(md_text, page_number=3)
    normalized = normalize_elements_context(elements, "architecture.pdf")

    img_el = next(
        el for el in normalized if type(el).__name__ in {"Image", "UnstructuredImage"}
    )
    assert hasattr(img_el.metadata, "context_text")
    assert "Section: سیستم طراحی > معماری شبکه" in img_el.metadata.context_text


def test_pymupdf4llm_existing_metadata_preserved():
    md_text = "# عنوان صفحه\n\nمتن نمونه با صفحه"
    elements = markdown_page_to_elements(md_text, page_number=7)
    normalized = normalize_elements_context(elements, "sample.pdf")

    text_el = next(el for el in normalized if type(el).__name__ == "NarrativeText")
    assert text_el.metadata.page_number == 7


def test_pymupdf4llm_selected_pages_keep_source_page_numbers(monkeypatch):
    from src.rag.ingestion import pymupdf4llm_partitioning as module

    captured = {}

    def fake_to_markdown(
        _filename,
        *,
        pages=None,
        page_chunks=False,
        embed_images=False,
        show_progress=False,
        **_kwargs,
    ):
        captured["pages"] = pages
        return [
            {
                "metadata": {"page": 5},
                "text": "# Selected page\n\nSource-page content.",
            }
        ]

    monkeypatch.setitem(sys.modules, "pymupdf", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "pymupdf4llm",
        SimpleNamespace(to_markdown=fake_to_markdown),
    )
    monkeypatch.setattr(module, "_activate_pymupdf_layout", lambda _module: True)

    elements = module.partition_pdf_pymupdf4llm(
        "selected.pdf",
        ["eng"],
        page_numbers=[5],
    )

    assert captured["pages"] == [4]
    assert {element.metadata.page_number for element in elements} == {5}
