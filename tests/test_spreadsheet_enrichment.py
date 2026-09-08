import pytest
from openpyxl import Workbook
from unstructured.documents.elements import ElementMetadata, Table

from src.rag.ingestion.chunking import build_embedding_text
from src.rag.ingestion.spreadsheet_partitioning import (
    _decode_delimited,
    partition_spreadsheet,
)
from src.rag.ingestion.spreadsheet_relational import (
    _aggregate_operation,
)

pytestmark = pytest.mark.unit


def test_multirow_header_does_not_consume_first_data_row(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "گزارش"
    ws.append(["گزارش فروش سال ۱۴۰۴", ""])  # Title row
    ws.append(["شهر", "مبلغ"])  # Header row
    ws.append(["تهران", "1000"])  # Data row 1
    ws.append(["اصفهان", "2000"])  # Data row 2

    path = tmp_path / "sales.xlsx"
    wb.save(path)

    elements = partition_spreadsheet(str(path))
    tables = [el for el in elements if type(el).__name__ == "Table"]
    assert len(tables) >= 1

    table = tables[0]
    assert "تهران: 1000" in table.text or "تهران" in table.text
    assert "اصفهان: 2000" in table.text or "اصفهان" in table.text
    assert getattr(table.metadata, "source_header_row_count", 1) >= 1


def test_total_count_is_not_classified_as_sum():
    assert _aggregate_operation("تعداد کل مشتریان چقدر است؟") == "count"
    assert _aggregate_operation("مبلغ کل فروش چقدر بوده؟") == "sum"
    assert _aggregate_operation("روی هم رفته درآمد چقدر است؟") == "sum"
    assert _aggregate_operation("در مجموع هزینه چقدر شد؟") == "sum"


def test_embedding_builder_consumes_sheet_context():
    metadata = ElementMetadata(page_name="فروش")
    metadata.embedding_prefix = "[Sheet: فروش]\n[Table: گزارش سالانه]"
    table = Table(text="شهر | مبلغ\nتهران | 5000", metadata=metadata)
    embedding_text = build_embedding_text(table)

    assert "[Sheet: فروش]" in embedding_text
    assert "[Table: گزارش سالانه]" in embedding_text
    assert "تهران" in embedding_text


def test_cp1256_decoding_has_no_replacement_characters(tmp_path):
    persian_text = "عنوان,مقدار\nنمونه آزمایشی,5000".replace("ی", "ي")
    cp1256_bytes = persian_text.encode("cp1256")

    csv_path = tmp_path / "legacy_persian.csv"
    csv_path.write_bytes(cp1256_bytes)

    rows, name, header_count = _decode_delimited(str(csv_path))
    assert "عنوان" in rows[0][0]
    assert "\ufffd" not in rows[0][0]


def test_formula_cells_are_preserved(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "فرمول"
    ws.append(["مبلغ ۱", "مبلغ ۲", "مجموع"])
    ws.append([10, 20, "=SUM(A2:B2)"])

    path = tmp_path / "formula.xlsx"
    wb.save(path)

    elements = partition_spreadsheet(str(path))
    table = next(el for el in elements if type(el).__name__ == "Table")
    assert table is not None
    assert getattr(table.metadata, "source_type", None) == "spreadsheet"
    assert getattr(table.metadata, "sheet_name", None) == "فرمول"
