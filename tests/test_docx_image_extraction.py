import base64
import os
import shutil
import tempfile
import zipfile

import pytest
from unstructured.documents.elements import (
    ListItem,
    NarrativeText,
    Title,
)

from src.rag.ingestion.chunking import _composite
from src.rag.ingestion.docx_partitioning import (
    _fix_element_types,
    accept_all_revisions,
    partition_docx_with_images,
)
from src.rag.ingestion.utils import separate_content_types

pytestmark = pytest.mark.integration


def _create_sample_png_bytes():
    # 16x16 PNG image bytes
    return (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x10\x00\x00\x00\x10\x08\x02\x00\x00\x00\xc5\x60\xb8\x8d"
        b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0"
        b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )


def test_docx_partitioning_extracts_embedded_images():
    png_bytes = _create_sample_png_bytes()
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        content_types_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>"
        )
        document_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Test document with image</w:t></w:r></w:p></w:body>"
            "</w:document>"
        )

        with zipfile.ZipFile(tmp_path, "w") as zf:
            zf.writestr("[Content_Types].xml", content_types_xml)
            zf.writestr("word/document.xml", document_xml)
            zf.writestr("word/media/image1.png", png_bytes)

        elements = partition_docx_with_images(tmp_path)

        image_elements = [
            el for el in elements if type(el).__name__ in {"Image", "UnstructuredImage"}
        ]
        assert len(image_elements) >= 1

        img_el = image_elements[0]
        assert hasattr(img_el.metadata, "image_base64")
        assert img_el.metadata.image_base64 == base64.b64encode(png_bytes).decode(
            "ascii"
        )
        assert img_el.metadata.image_mime_type == "image/png"

        # Verify chunking and separate_content_types
        chunk = _composite("Test document with image", [img_el], "image", page_number=1)
        content_data = separate_content_types(chunk)
        assert "image" in content_data["types"]
        assert len(content_data["images"]) == 1
        assert content_data["images"][0].startswith("data:image/png;base64,")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_fix_element_types():
    long_title_text = "این یک عنوان بسیار طولانی است که باید به متن عادی تبدیل شود چون بیشتر از هشتاد کاراکتر دارد و توضیحات مفصلی ارائه میدهد."
    short_title_text = "عنوان بخش اول"
    sentence_title_text = "عنوان با نقطه در پایان."
    bullet_text = "• آیتم اول از لیست"
    numbered_text = "۱. آیتم شماره دار فارسی"

    elements = [
        Title(text=long_title_text),
        Title(text=short_title_text),
        Title(text=sentence_title_text),
        NarrativeText(text=bullet_text),
        NarrativeText(text=numbered_text),
    ]

    fixed = _fix_element_types(elements)

    assert isinstance(fixed[0], NarrativeText)
    assert isinstance(fixed[1], Title)
    assert isinstance(fixed[2], NarrativeText)
    assert isinstance(fixed[3], ListItem)
    assert isinstance(fixed[4], ListItem)


def test_accept_all_revisions():
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        document_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body>"
            "<w:p><w:r><w:t>Hello </w:t></w:r>"
            "<w:del><w:r><w:delText>Old World</w:delText></w:r></w:del>"
            "<w:ins><w:r><w:t>New World</w:t></w:r></w:ins>"
            "</w:p>"
            "</w:body>"
            "</w:document>"
        )
        with zipfile.ZipFile(tmp_path, "w") as zf:
            zf.writestr("word/document.xml", document_xml)

        clean_path, is_temp = accept_all_revisions(tmp_path)
        assert is_temp is True
        assert os.path.exists(clean_path)

        with zipfile.ZipFile(clean_path, "r") as zf:
            cleaned_xml = zf.read("word/document.xml").decode("utf-8")
            assert "Old World" not in cleaned_xml
            assert "New World" in cleaned_xml
            assert "<w:del>" not in cleaned_xml

        if is_temp:
            shutil.rmtree(os.path.dirname(clean_path), ignore_errors=True)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_docx_table_is_serialized_as_header_aware_records(tmp_path):
    from docx import Document

    path = tmp_path / "table.docx"
    document = Document()
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "نام"
    table.cell(0, 1).text = "وضعیت"
    table.cell(1, 0).text = "علی"
    table.cell(1, 1).text = "فعال"
    document.save(path)

    elements = partition_docx_with_images(str(path))
    table_element = next(
        element for element in elements if type(element).__name__ == "Table"
    )

    assert "نام: علی" in table_element.text
    assert "وضعیت: فعال" in table_element.text
    assert table_element.metadata.table_extraction_method == "native-office"


def test_docx_single_cell_layout_table_is_text_not_relational_table(tmp_path):
    from docx import Document

    path = tmp_path / "layout-table.docx"
    document = Document()
    table = document.add_table(rows=1, cols=1)
    table.cell(0, 0).text = "این کادر فقط برای چیدمان یک توضیح متنی استفاده شده است."
    document.save(path)

    elements = partition_docx_with_images(str(path))

    assert not any(type(element).__name__ == "Table" for element in elements)
    assert any(
        type(element).__name__ == "NarrativeText" and "فقط برای چیدمان" in element.text
        for element in elements
    )


def test_docx_native_fallback_preserves_text_and_tables(tmp_path, monkeypatch):
    from docx import Document

    from src.rag.ingestion import docx_partitioning

    path = tmp_path / "fallback.docx"
    document = Document()
    document.add_heading("عنوان فارسی", level=1)
    document.add_paragraph("این متن باید بدون وابستگی به مدل spaCy حفظ شود.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "نام"
    table.cell(0, 1).text = "مقدار"
    table.cell(1, 0).text = "آزمون"
    table.cell(1, 1).text = "موفق"
    document.save(path)

    monkeypatch.setattr(
        docx_partitioning,
        "partition_docx",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("spaCy unavailable")),
    )

    elements = partition_docx_with_images(str(path))

    assert any(
        type(element).__name__ == "Title" and "عنوان فارسی" in element.text
        for element in elements
    )
    assert any(
        type(element).__name__ == "NarrativeText" and "بدون وابستگی" in element.text
        for element in elements
    )
    assert any(
        type(element).__name__ == "Table" and "نام: آزمون" in element.text
        for element in elements
    )


def test_docx_native_fallback_preserves_content_controls_and_header(tmp_path):
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    from src.rag.ingestion.docx_partitioning import _native_docx_elements

    path = tmp_path / "content-control.docx"
    document = Document()
    document.sections[0].header.paragraphs[0].text = "عنوان سربرگ سند"
    paragraph = document.add_paragraph("محتوای واقعی داخل کنترل")
    body = document.element.body
    body.remove(paragraph._p)
    content_control = OxmlElement("w:sdt")
    properties = OxmlElement("w:sdtPr")
    tag = OxmlElement("w:tag")
    tag.set(qn("w:val"), "business-content")
    properties.append(tag)
    content = OxmlElement("w:sdtContent")
    content.append(paragraph._p)
    content_control.append(properties)
    content_control.append(content)
    body.insert(0, content_control)
    document.save(path)

    elements = _native_docx_elements(str(path), str(path))

    assert any(
        type(element).__name__ == "Header" and element.text == "عنوان سربرگ سند"
        for element in elements
    )
    assert any(
        type(element).__name__ == "NarrativeText"
        and element.text == "محتوای واقعی داخل کنترل"
        for element in elements
    )


def test_docx_native_fallback_skips_generated_toc_content_control(tmp_path):
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    from src.rag.ingestion.docx_partitioning import _native_docx_elements

    path = tmp_path / "toc.docx"
    document = Document()
    paragraph = document.add_paragraph("فهرست تکراری ساختگی")
    body = document.element.body
    body.remove(paragraph._p)
    content_control = OxmlElement("w:sdt")
    properties = OxmlElement("w:sdtPr")
    gallery = OxmlElement("w:docPartGallery")
    gallery.set(qn("w:val"), "Table of Contents")
    properties.append(gallery)
    content = OxmlElement("w:sdtContent")
    content.append(paragraph._p)
    content_control.append(properties)
    content_control.append(content)
    body.insert(0, content_control)
    document.add_paragraph("متن اصلی")
    document.save(path)

    elements = _native_docx_elements(str(path), str(path))
    text = "\n".join(element.text for element in elements)

    assert "فهرست تکراری ساختگی" not in text
    assert "متن اصلی" in text


def test_legacy_doc_falls_back_to_converted_docx(tmp_path, monkeypatch):
    from docx import Document
    from unstructured.partition import doc as unstructured_doc

    from src.rag.ingestion import docx_partitioning

    legacy_path = tmp_path / "legacy.doc"
    legacy_path.write_bytes(b"legacy placeholder")
    converted_path = tmp_path / "converted.docx"
    converted = Document()
    converted.add_paragraph("متن نمونه قدیمی")
    converted.save(converted_path)

    monkeypatch.setattr(
        unstructured_doc,
        "partition_doc",
        lambda **_kwargs: (_ for _ in ()).throw(
            FileNotFoundError("soffice command was not found")
        ),
    )
    monkeypatch.setattr(
        docx_partitioning,
        "_convert_legacy_doc_with_word",
        lambda _filename: (str(converted_path), str(tmp_path / "unused")),
    )

    elements = docx_partitioning.partition_legacy_doc(str(legacy_path))

    assert any("متن نمونه قدیمی" in element.text for element in elements)


def test_docx_heading_hierarchy_and_caption_binding(tmp_path):
    from docx import Document

    from src.rag.ingestion.docx_partitioning import partition_docx_with_images

    path = tmp_path / "hierarchy_test.docx"
    doc = Document()
    doc.add_heading("بخش اول: امنیت سیستم", level=1)
    doc.add_paragraph("جدول ۱: مشخصات الگوریتم رمزنگاری")

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "الگوریتم"
    table.cell(0, 1).text = "طول کلید"
    table.cell(1, 0).text = "AES"
    table.cell(1, 1).text = "256"

    doc.add_paragraph("توضیحات تکمیلی پاراگراف.")
    doc.save(path)

    elements = partition_docx_with_images(str(path))

    # Check narrative text carries heading hierarchy
    narrative = next(
        el for el in elements if "توضیحات تکمیلی" in getattr(el, "text", "")
    )
    assert hasattr(narrative.metadata, "section_title")
    assert narrative.metadata.section_title == "بخش اول: امنیت سیستم"
    assert "sec-" in narrative.metadata.section_id

    # Check table caption propagation
    table_el = next(el for el in elements if type(el).__name__ == "Table")
    assert "[Table Caption: جدول ۱" in getattr(
        table_el.metadata, "embedding_prefix", ""
    )
