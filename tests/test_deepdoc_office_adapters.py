import io
from copy import copy

import pytest
from PIL import Image as PILImage

from src.config.index import appConfig
from src.rag.ingestion.docx_partitioning import _native_paragraph_class
from src.rag.ingestion.office_common import infer_header_row_count
from src.rag.ingestion.paddleocr_partitioning import _response_to_elements
from src.rag.ingestion.pdf_ensemble import _detect_page_language
from src.rag.ingestion.pdf_partitioning import (
    _build_logical_cell_grid,
    _easyocr_best_orientation,
    _easyocr_candidate_score,
    _join_spans_with_geometry,
    _merge_page_elements_ordered,
    _render_figure,
    _should_replace_table_cell,
    _table_cell_needs_ocr,
)
from src.rag.ingestion.pdf_quality import evaluate_text_quality
from src.rag.ingestion.pptx_partitioning import partition_pptx_native
from src.rag.ingestion.spreadsheet_partitioning import (
    _legacy_excel_sheets,
    partition_spreadsheet,
)
from src.rag.ingestion.spreadsheet_relational import extract_relational_rows
from src.utils.persian_normalizer import normalize_document_text

pytestmark = pytest.mark.integration


def _png_bytes() -> bytes:
    output = io.BytesIO()
    PILImage.new("RGB", (80, 40), "navy").save(output, format="PNG")
    return output.getvalue()


def test_xlsx_preserves_sheet_table_formula_merged_cell_and_image(tmp_path):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as ExcelImage

    path = tmp_path / "general.xlsx"
    image_path = tmp_path / "figure.png"
    image_path.write_bytes(_png_bytes())

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "فروش"
    sheet.append(["محصول", "قیمت", "مجموع"])
    sheet.append(["شاهین", 10, "=B2*2"])
    sheet.append(["درصد موفقیت", 0.375, ""])
    sheet["B3"].number_format = "0.00%"
    sheet.merge_cells("A4:B4")
    sheet["A4"] = "یادداشت ترکیبی"
    sheet.add_image(ExcelImage(str(image_path)), "E2")
    workbook.save(path)

    elements = partition_spreadsheet(str(path))

    assert any(type(element).__name__ == "Table" for element in elements)
    table_text = "\n".join(
        element.text for element in elements if type(element).__name__ == "Table"
    )
    assert "محصول: شاهین" in table_text
    assert "=B2*2" in table_text
    assert "37.50%" in table_text
    records = extract_relational_rows(elements)
    percentage_record = next(
        record for record in records if record["values"][0] == "درصد موفقیت"
    )
    assert percentage_record["values"][1] == "37.50%"
    assert percentage_record["raw_values"][1] == 0.375
    assert percentage_record["number_formats"][1] == "0.00%"
    assert "یادداشت ترکیبی" in table_text
    assert any(type(element).__name__ == "Image" for element in elements)
    assert all(element.metadata.page_name == "فروش" for element in elements)


def test_csv_detects_delimiter_and_preserves_persian(tmp_path):
    path = tmp_path / "records.csv"
    path.write_text("نام;وضعیت\nعلی;فعال\n", encoding="utf-8")

    elements = partition_spreadsheet(str(path))
    table = next(element for element in elements if type(element).__name__ == "Table")

    assert "نام: علی" in table.text
    assert "وضعیت: فعال" in table.text


def test_headerless_delimited_file_preserves_first_record(tmp_path, monkeypatch):
    path = tmp_path / "headerless.csv"
    path.write_text("A-1;10\nA-2;20\n", encoding="utf-8")
    monkeypatch.setitem(appConfig, "office_delimited_header_mode", "absent")

    elements = partition_spreadsheet(str(path))
    table = next(element for element in elements if type(element).__name__ == "Table")

    assert "[ROW 1] Column 1: A-1; Column 2: 10" in table.text
    assert table.metadata.table_header_row_count == 1
    assert table.metadata.source_header_row_count == 0


def test_xlsx_title_and_multilevel_header_are_not_data_rows(tmp_path):
    from openpyxl import Workbook

    path = tmp_path / "multilevel.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.merge_cells("A1:C1")
    sheet["A1"] = "Generic report"
    title_font = copy(sheet["A1"].font)
    title_font.bold = True
    title_font.size = 16
    sheet["A1"].font = title_font
    sheet.merge_cells("A2:A3")
    sheet["A2"] = "Item"
    sheet.merge_cells("B2:C2")
    sheet["B2"] = "Metrics"
    sheet["B3"] = "Value"
    sheet["C3"] = "Unit"
    for cell in ("A2", "B2", "B3", "C3"):
        header_font = copy(sheet[cell].font)
        header_font.bold = True
        sheet[cell].font = header_font
    sheet.append(["A-1", 10, "kg"])
    workbook.save(path)

    elements = partition_spreadsheet(str(path))
    table = next(element for element in elements if type(element).__name__ == "Table")

    assert "Item: A-1" in table.text
    assert "Metrics / Value: 10" in table.text
    assert "Metrics / Unit: kg" in table.text
    assert "Generic report:" not in table.text
    assert table.metadata.table_row_start == 4


def test_xlsx_uniform_table_style_does_not_promote_body_rows_to_headers(tmp_path):
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill

    path = tmp_path / "uniform-style.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    rows = [
        ["Project", "Degree"],
        ["7117", "PhD"],
        ["7150", "PhD"],
        ["8101", "Masters"],
    ]
    fill = PatternFill(fill_type="solid", fgColor="D9EAF7")
    for row in rows:
        sheet.append(row)
        for cell in sheet[sheet.max_row]:
            cell.fill = fill
    workbook.save(path)

    elements = partition_spreadsheet(str(path))
    records = extract_relational_rows(elements)

    assert [record["row_number"] for record in records] == [2, 3, 4]
    assert [record["headers"] for record in records] == [
        ["Project", "Degree"],
        ["Project", "Degree"],
        ["Project", "Degree"],
    ]
    assert [record["values"][0] for record in records] == ["7117", "7150", "8101"]


def test_legacy_excel_caps_columns_after_reading_physical_width(monkeypatch):
    import pandas as pd

    captured = {}
    frame = pd.DataFrame({f"Column {index}": [index] for index in range(300)})

    def fake_read_excel(filename, **kwargs):
        captured.update(kwargs)
        return {"Data": frame}

    monkeypatch.setattr(pd, "read_excel", fake_read_excel)
    sheets = list(_legacy_excel_sheets("narrow-or-wide.xls"))

    assert "usecols" not in captured
    assert captured["sheet_name"] is None
    assert len(sheets[0][2][0]) == appConfig["office_max_columns"]
    assert len(sheets[0][2][1]) == appConfig["office_max_columns"]


def test_header_inference_keeps_ambiguous_all_text_first_row():
    assert (
        infer_header_row_count(
            [["alpha", "beta"], ["gamma", "delta"], ["epsilon", "zeta"]]
        )
        == 0
    )


def test_document_normalization_targets_persian_and_english():
    assert normalize_document_text("English API v2.0", ["en"]) == "English API v2.0"
    assert normalize_document_text("كِتاب فارسی", ["fa"]) == "کتاب فارسی"
    assert normalize_document_text("RAG و جستجو", ["en", "fa"]) == "RAG و جستجو"


def test_pdf_table_ocr_never_replaces_healthy_native_cell():
    assert not _table_cell_needs_ocr("قیمت صحیح")
    assert not _should_replace_table_cell("قیمت صحیح", "قیمت صخیح", 0.99)
    assert _should_replace_table_cell("", "recovered", 0.90)


def test_pdf_direction_detection_supports_non_persian_rtl_scripts():
    assert _detect_page_language("שלום עולם") == "rtl"
    assert _detect_page_language("plain latin text") == "english"


def test_docx_native_classification_prefers_ooxml_semantics():
    from docx import Document
    from unstructured.documents.elements import ListItem, Title

    document = Document()
    heading = document.add_heading("Localized heading", level=2)
    numbered = document.add_paragraph("Record", style="List Number")

    assert _native_paragraph_class(heading, heading.text) is Title
    assert _native_paragraph_class(numbered, numbered.text) is ListItem


def test_pptx_preserves_reading_order_bullets_table_and_picture(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches

    path = tmp_path / "slides.pptx"
    image_path = tmp_path / "slide-image.png"
    image_path.write_bytes(_png_bytes())
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    slide.shapes.title.text = "معماری سامانه"
    text_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(4), Inches(1))
    paragraph = text_box.text_frame.paragraphs[0]
    paragraph.text = "مرحله بازیابی"
    paragraph.level = 0
    table_shape = slide.shapes.add_table(
        2, 2, Inches(0.5), Inches(2.5), Inches(4), Inches(1)
    )
    table_shape.table.cell(0, 0).text = "روش"
    table_shape.table.cell(0, 1).text = "امتیاز"
    table_shape.table.cell(1, 0).text = "ترکیبی"
    table_shape.table.cell(1, 1).text = "عالی"
    slide.shapes.add_picture(str(image_path), Inches(5), Inches(1), width=Inches(1))
    presentation.save(path)

    elements = partition_pptx_native(str(path))

    assert type(elements[0]).__name__ == "Title"
    assert elements[0].text == "معماری سامانه"
    assert any(type(element).__name__ == "Table" for element in elements)
    assert any(type(element).__name__ == "Image" for element in elements)
    assert "روش: ترکیبی" in "\n".join(element.text for element in elements)


def test_paddle_response_maps_layout_labels_without_ragflow_dependencies():
    payload = {
        "layoutParsingResults": [
            {
                "prunedResult": {
                    "parsing_res_list": [
                        {
                            "block_label": "title",
                            "block_content": "عنوان فارسی",
                        },
                        {
                            "block_label": "text",
                            "block_content": "متن بدنه",
                        },
                        {
                            "block_label": "table",
                            "block_content": "ستون | مقدار",
                        },
                    ]
                }
            }
        ]
    }

    elements = _response_to_elements(payload, "sample.pdf")

    assert [type(element).__name__ for element in elements] == [
        "Title",
        "NarrativeText",
        "Table",
    ]
    assert all(element.metadata.page_number == 1 for element in elements)


def test_pdf_quality_rejects_cid_placeholders():
    quality = evaluate_text_quality("normal text " * 20 + "(cid:123)" * 20)

    assert "invalid_or_mojibake_glyphs" in quality["reasons"]
    assert quality["score"] < 0.8


def test_pdf_span_geometry_recovers_missing_ltr_and_rtl_spaces():
    ltr = _join_spans_with_geometry(
        [
            {"text": "hello", "bbox": (0, 0, 25, 10)},
            {"text": "world", "bbox": (30, 0, 55, 10)},
        ]
    )
    rtl = _join_spans_with_geometry(
        [
            {"text": "سلام", "bbox": (60, 0, 80, 10)},
            {"text": "دنیا", "bbox": (35, 0, 55, 10)},
        ]
    )

    assert ltr == "hello world"
    assert rtl == "سلام دنیا"


def test_table_orientation_uses_highest_ocr_confidence():
    class Reader:
        calls = 0

        def readtext(self, _image, **_kwargs):
            self.calls += 1
            confidence = [0.1, 0.2, 0.9, 0.3][self.calls - 1]
            return [([], f"rotation-{self.calls}", confidence)]

    text, angle, confidence = _easyocr_best_orientation(
        Reader(),
        PILImage.new("RGB", (100, 30), "white"),
        allow_rotation=True,
    )

    assert text == "rotation-3"
    assert angle == 180
    assert confidence == 0.9


def test_table_orientation_does_not_reward_long_noisy_text_over_accuracy():
    accurate = _easyocr_candidate_score("A12", 0.78)
    noisy = _easyocr_candidate_score("Ã" * 120, 0.60)
    assert accurate > noisy


def test_table_logical_rows_are_authoritative_for_merged_cells():
    class LogicalRow:
        def __init__(self, cells):
            self.cells = cells

    class Table:
        rows = [
            LogicalRow([(0, 0, 20, 10), None, (20, 0, 30, 10)]),
            LogicalRow([(0, 10, 10, 20), (10, 10, 20, 20), (20, 10, 30, 20)]),
        ]
        # Deliberately shuffled: spatial fallback would not preserve the
        # logical None placeholder used for a spanning header cell.
        cells = [
            (20, 10, 30, 20),
            (0, 0, 20, 10),
            (20, 0, 30, 10),
            (0, 10, 10, 20),
            (10, 10, 20, 20),
        ]

    grid = _build_logical_cell_grid(Table(), row_count=2, column_count=3)
    assert grid[(0, 0)] == (0, 0, 20, 10)
    assert (0, 1) not in grid
    assert grid[(0, 2)] == (20, 0, 30, 10)


def test_page_element_order_is_column_aware_for_rtl_layout():
    from unstructured.documents.elements import ElementMetadata, NarrativeText

    def element(text, bbox):
        metadata = ElementMetadata(page_number=1)
        metadata.bbox = bbox
        return NarrativeText(text=text, metadata=metadata)

    heading = element("heading", (0, 0, 600, 40))
    right_top = element("right top", (330, 60, 580, 100))
    left_top = element("left top", (20, 65, 270, 105))
    right_bottom = element("right bottom", (330, 120, 580, 160))
    left_bottom = element("left bottom", (20, 125, 270, 165))

    ordered = _merge_page_elements_ordered(
        [left_top, right_bottom, right_top, heading, left_bottom],
        [],
        [],
        page_width=600,
        right_to_left=True,
    )
    assert [item.text for item in ordered] == [
        "heading",
        "right top",
        "right bottom",
        "left top",
        "left bottom",
    ]


def test_vector_figure_crop_does_not_absorb_side_paragraph(monkeypatch):
    import fitz

    document = fitz.open()
    page = document.new_page(width=600, height=800)
    for offset in (0, 35, 70, 105):
        page.draw_rect((40 + offset, 120, 70 + offset, 180))
    page.insert_text((45, 210), "Figure 1: process flow", fontsize=10)
    page.insert_textbox(
        (350, 125, 580, 240),
        "This paragraph is beside the diagram and must remain outside its crop.",
        fontsize=10,
    )
    monkeypatch.setattr(
        "src.rag.ingestion.pdf_partitioning._ocr_figure_caption",
        lambda *_args, **_kwargs: "",
    )

    images = _render_figure(page, page.get_text("text"), ["eng"])
    assert len(images) == 1
    assert images[0].metadata.bbox[2] < 330
    document.close()
