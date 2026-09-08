"""Unit tests for lightweight text formats (TXT, Markdown, HTML)."""

import pytest
from unstructured.documents.elements import ListItem, NarrativeText, Table, Title

from src.rag.ingestion.utils import partition_document

pytestmark = [pytest.mark.unit]


@pytest.fixture(autouse=True)
def monkeypatch_spacy_missing(monkeypatch):
    """Simulate spacy missing or uninstalled to test lightweight fallback."""
    import sys

    monkeypatch.setitem(sys.modules, "spacy", None)


def test_plain_text_partition_does_not_require_spacy(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text(
        "بخش اول درباره بازیابی اطلاعات است.\n\n" "بخش دوم درباره تولید پاسخ است.",
        encoding="utf-8",
    )

    elements = partition_document(str(path), "txt")

    assert len(elements) == 2
    assert all(isinstance(element, NarrativeText) for element in elements)
    assert all(element.metadata.page_number == 1 for element in elements)


def test_plain_text_crlf_and_empty_lines(tmp_path):
    path = tmp_path / "crlf_notes.txt"
    path.write_text(
        "سطر اول\r\n\r\nسطر دوم با CRLF\r\n\r\nسطر سوم\r\n",
        encoding="utf-8",
    )
    elements = partition_document(str(path), "txt")
    assert len(elements) >= 2
    full_text = " ".join(e.text for e in elements)
    assert "سطر اول" in full_text
    assert "سطر دوم با CRLF" in full_text


def test_plain_text_empty_and_whitespace_only(tmp_path):
    empty_path = tmp_path / "empty.txt"
    empty_path.write_text("", encoding="utf-8")
    elements = partition_document(str(empty_path), "txt")
    assert isinstance(elements, list)

    space_path = tmp_path / "whitespace.txt"
    space_path.write_text("   \n\t  \n", encoding="utf-8")
    elements_space = partition_document(str(space_path), "txt")
    assert isinstance(elements_space, list)


def test_markdown_partition_preserves_heading_and_table(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text(
        "# راهنمای سامانه\n\n"
        "متن توضیحی فارسی.\n\n"
        "| نام | وضعیت |\n"
        "| --- | --- |\n"
        "| بازیابی | فعال |\n",
        encoding="utf-8",
    )

    elements = partition_document(str(path), "md")

    assert any(isinstance(element, Title) for element in elements)
    table = next(element for element in elements if isinstance(element, Table))
    assert "[SCHEMA] نام | وضعیت" in table.text
    assert "[ROW 1] نام: بازیابی; وضعیت: فعال" in table.text
    # Robust assertion: check '<table' in text_as_html instead of rigid startswith("<table>")
    assert "<table" in table.metadata.text_as_html.lower()


def test_markdown_code_block_and_lists(tmp_path):
    path = tmp_path / "code.md"
    path.write_text(
        "## کد نمونه\n\n"
        "```python\n"
        "def hello():\n"
        "    return 'World'\n"
        "```\n\n"
        "- آیتم ۱\n"
        "- آیتم ۲\n",
        encoding="utf-8",
    )
    elements = partition_document(str(path), "md")
    assert len(elements) >= 2
    full_text = " ".join(e.text for e in elements)
    assert "hello" in full_text or "def" in full_text


def test_html_partition_preserves_structure_without_spacy(tmp_path):
    path = tmp_path / "page.html"
    path.write_text(
        "<html><body>"
        "<h1>عنوان صفحه</h1>"
        "<p>این یک پاراگراف قابل جستجو است.</p>"
        "<ul><li>گزینه اول</li></ul>"
        "<table><tr><th>نام</th><th>مقدار</th></tr>"
        "<tr><td>RAG</td><td>فعال</td></tr></table>"
        "</body></html>",
        encoding="utf-8",
    )

    elements = partition_document(str(path), "html", source_type="url")

    assert any(isinstance(element, Title) for element in elements)
    assert any(isinstance(element, NarrativeText) for element in elements)
    assert any(isinstance(element, ListItem) for element in elements)
    table = next(element for element in elements if isinstance(element, Table))
    assert "[SCHEMA] نام | مقدار" in table.text
    assert "[ROW 1] نام: RAG; مقدار: فعال" in table.text
