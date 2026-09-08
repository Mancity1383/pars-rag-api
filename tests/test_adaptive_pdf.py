import pytest

pytestmark = pytest.mark.integration


def test_adaptive_pdf_preserves_title_text_and_table(tmp_path):
    fitz = pytest.importorskip("fitz")
    from src.rag.ingestion.pdf_partitioning import partition_pdf_adaptive

    pdf_path = tmp_path / "structured.pdf"
    document = fitz.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((50, 55), "Quarterly Financial Report", fontsize=19)
    page.insert_text(
        (50, 95),
        "This report contains revenue values for two regions.",
        fontsize=11,
    )

    x_positions = [50, 220, 360]
    y_positions = [150, 185, 220, 255]
    for x in x_positions:
        page.draw_line((x, y_positions[0]), (x, y_positions[-1]))
    for y in y_positions:
        page.draw_line((x_positions[0], y), (x_positions[-1], y))
    page.insert_text((60, 173), "Region", fontsize=10)
    page.insert_text((230, 173), "Revenue", fontsize=10)
    page.insert_text((60, 208), "North", fontsize=10)
    page.insert_text((230, 208), "1200", fontsize=10)
    page.insert_text((60, 243), "South", fontsize=10)
    page.insert_text((230, 243), "900", fontsize=10)

    figure_page = document.new_page(width=595, height=842)
    figure_page.insert_text((50, 60), "System Architecture", fontsize=18)
    figure_page.draw_rect((100, 150, 250, 250))
    figure_page.draw_rect((340, 150, 490, 250))
    figure_page.draw_line((250, 200), (340, 200))
    figure_page.insert_text((130, 205), "Retriever", fontsize=12)
    figure_page.insert_text((375, 205), "Reranker", fontsize=12)
    figure_page.insert_text(
        (100, 300),
        "Figure 1: Retrieval and reranking flow",
        fontsize=10,
    )
    document.save(pdf_path)
    document.close()

    elements = partition_pdf_adaptive(str(pdf_path), ["eng"])
    element_types = [type(element).__name__ for element in elements]

    assert "Title" in element_types
    assert "NarrativeText" in element_types
    assert "Table" in element_types
    table = next(element for element in elements if type(element).__name__ == "Table")
    assert "Revenue" in table.text
    assert table.metadata.text_as_html.startswith("<table>")
    image = next(element for element in elements if type(element).__name__ == "Image")
    assert image.metadata.page_number == 2
    assert image.metadata.image_mime_type == "image/jpeg"
    assert image.metadata.image_base64


def test_degraded_text_and_contents_detection_are_general():
    from src.rag.ingestion.pdf_partitioning import (
        _is_toc_page,
        _native_text_is_degraded,
    )

    broken = (
        "Thisreportprovidesacomprehensivetechnicalanalysisofthepipeline "
        "andcontainsmanyincorrectlyjoinedwordsthatdamage retrieval quality."
    )
    healthy = (
        "This report provides a comprehensive technical analysis of the "
        "pipeline and preserves normal word boundaries."
    )
    contents = (
        "Contents\n"
        "1 Introduction ........ 4\n"
        "1.1 Architecture ....... 5\n"
        "2 Retrieval ............ 8\n"
        "2.1 Reranking .......... 9\n"
        "3 Evaluation ........... 12\n"
    )

    assert _native_text_is_degraded(broken)
    assert not _native_text_is_degraded(healthy)
    assert _is_toc_page(contents)


def test_degraded_text_detects_valid_unicode_from_broken_rtl_font_map():
    from src.rag.ingestion.pdf_partitioning import _native_text_is_degraded

    broken = (
        "ع هذسک ع ای هذسک ؽواس صفح وا سا تحلیل عیغتن فش ػ ای تش تی "
        "تذ یی هغت ذ اداس فشآی ذ ای هالی فش ػ تاسیخ تص یة هذاسک هشتثط"
    )

    assert _native_text_is_degraded(broken)


def test_missing_ocr_runtime_does_not_crash_adaptive_fallback(monkeypatch):
    from src.rag.ingestion import pdf_ocr

    class Page:
        number = 6

    def unavailable_ocr(*args, **kwargs):
        raise RuntimeError("OCR runtime unavailable")

    monkeypatch.setattr(pdf_ocr, "_tesseract_ready", lambda *_args: True)
    monkeypatch.setattr(pdf_ocr, "_ocr_page", unavailable_ocr)
    monkeypatch.setattr(pdf_ocr, "_paddle_ocr_page", unavailable_ocr)

    assert pdf_ocr._safe_ocr_page(Page(), ["fas", "eng"]) == []


def test_rtl_ocr_compares_paddle_when_tesseract_is_plausible_but_incomplete(
    monkeypatch,
):
    from unstructured.documents.elements import ElementMetadata, NarrativeText

    from src.rag.ingestion import pdf_ocr

    class Page:
        number = 1

    tesseract = [
        NarrativeText(
            text=(
                "متن ظاهرا سالم استخراج شده از صفحه که بخشی از اطلاعات "
                "موجود در تصویر را نیز پوشش می‌دهد"
            ),
            metadata=ElementMetadata(page_number=2),
        )
    ]
    paddle = [
        NarrativeText(
            text=(
                "متن کامل صفحه شامل عنوان، توضیحات اصلی، اطلاعات جدول و "
                "بخش‌های پایانی که با پوشش مناسب تشخیص داده شده است."
            ),
            metadata=ElementMetadata(page_number=2),
        )
    ]
    monkeypatch.setattr(pdf_ocr, "_ocr_page", lambda *_args, **_kwargs: tesseract)
    monkeypatch.setattr(pdf_ocr, "_tesseract_ready", lambda *_args: True)
    monkeypatch.setattr(
        pdf_ocr,
        "_paddle_ocr_page",
        lambda *_args, **_kwargs: paddle,
    )

    assert pdf_ocr._safe_ocr_page(Page(), ["fas", "eng"]) == paddle
