from __future__ import annotations

import re

import pytest
from unstructured.documents.elements import ElementMetadata, NarrativeText, Table, Title

from src.rag.ingestion import spreadsheet_partitioning
from src.rag.ingestion.chunking import chunk_elements_advanced, count_tokens
from src.rag.ingestion.table_structure import canonicalize_table
from src.rag.ingestion.utils import (
    partition_document,
    partition_json_file,
    partition_plain_text_file,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def sample_corrupt_file(tmp_path):
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(b"%PDF-1.7\nthis is not a valid PDF body")
    return path


class _WhitespaceTokenizer:
    def __call__(
        self,
        text,
        add_special_tokens=False,
        return_offsets_mapping=False,
        truncation=False,
    ):
        matches = list(re.finditer(r"\S+", text))
        payload = {"input_ids": list(range(len(matches)))}
        if return_offsets_mapping:
            payload["offset_mapping"] = [
                (match.start(), match.end()) for match in matches
            ]
        return payload


def test_zero_byte_text_is_a_clean_empty_document(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_bytes(b"")

    assert partition_plain_text_file(str(path)) == []


def test_invalid_json_falls_back_to_searchable_text(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text(
        '{"عنوان": "گزارش", "مقدار": ۱۲۳, trailing data',
        encoding="utf-8",
    )

    elements = partition_json_file(str(path))

    assert len(elements) == 1
    assert "عنوان" in elements[0].text
    assert "۱۲۳" in elements[0].text


def test_corrupt_pdf_exhausts_fallbacks_with_controlled_error(
    sample_corrupt_file,
    monkeypatch,
):
    from src.rag.ingestion import utils

    monkeypatch.setitem(utils.appConfig, "pdf_partition_strategies", ["pypdf"])
    with pytest.raises(ValueError, match="All configured PDF partition strategies"):
        partition_document(str(sample_corrupt_file), "pdf")


def test_unknown_file_type_is_rejected_explicitly(tmp_path):
    path = tmp_path / "payload.bin"
    path.write_bytes(b"arbitrary")

    with pytest.raises(ValueError, match="Unsupported file_type"):
        partition_document(str(path), "bin")


def test_shared_dispatch_canonicalizes_table_from_spreadsheet_backend(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "generic.xlsx"
    path.write_bytes(b"fixture handled by mocked parser")
    raw_table = Table(
        "کد | مقدار\n--- | ---\nA-1 | 12.500",
        metadata=ElementMetadata(page_number=1),
    )
    monkeypatch.setattr(
        spreadsheet_partitioning,
        "partition_spreadsheet",
        lambda _path: [raw_table],
    )

    elements = partition_document(str(path), "xlsx")

    assert len(elements) == 1
    assert "[SCHEMA] کد | مقدار" in elements[0].text
    assert "[ROW 1] کد: A-1; مقدار: 12.500" in elements[0].text


def test_large_mixed_document_preserves_page_and_title_metadata():
    tokenizer = _WhitespaceTokenizer()
    elements = [
        Title("بخش اول", metadata=ElementMetadata(page_number=1)),
        NarrativeText(
            " ".join(f"واژه{i}" for i in range(90)),
            metadata=ElementMetadata(page_number=1),
        ),
        Title("Section Two", metadata=ElementMetadata(page_number=2)),
        NarrativeText(
            " ".join(f"token{i}" for i in range(90)),
            metadata=ElementMetadata(page_number=2),
        ),
    ]

    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=tokenizer,
        max_tokens=24,
        overlap_tokens=4,
    )

    assert len(chunks) > 2
    assert metrics["max_tokens"] <= 24
    assert all(count_tokens(tokenizer, chunk.text) <= 24 for chunk in chunks)
    for chunk in chunks:
        pages = {
            original.metadata.page_number for original in chunk.metadata.orig_elements
        }
        assert len(pages) == 1


@pytest.mark.persian
def test_mixed_rtl_ltr_table_keeps_identifier_and_numeric_precision():
    canonical = canonicalize_table(
        """
        <table>
          <tr><th rowspan="2">کد قطعه</th><th colspan="2">ابعاد</th></tr>
          <tr><th>عرض mm</th><th>طول mm</th></tr>
          <tr><td>ZX-104</td><td>0.7000000001</td><td>12.50</td></tr>
        </table>
        """
    )

    assert canonical.headers == [
        "کد قطعه",
        "ابعاد / عرض mm",
        "ابعاد / طول mm",
    ]
    assert canonical.rows == [["ZX-104", "0.7000000001", "12.50"]]
    assert "ZX-104" in canonical.text
    assert "0.7000000001" in canonical.text
