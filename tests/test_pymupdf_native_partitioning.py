import sys
from types import SimpleNamespace

import pytest

from src.rag.ingestion.pymupdf_native_partitioning import (
    partition_pdf_pymupdf_native,
)

pytestmark = pytest.mark.unit


def test_native_parser_falls_back_to_text_blocks_and_keeps_source_pages(monkeypatch):
    class Page:
        def __init__(self, page_number):
            self.page_number = page_number

        def get_text(self, mode, sort=False):
            if mode == "words":
                assert sort is False
                return []
            assert mode == "blocks"
            assert sort is True
            return [
                (0, 0, 10, 10, f"Native page {self.page_number}", 0, 0),
                (0, 0, 10, 10, "image placeholder", 1, 1),
            ]

    class Document:
        def __init__(self):
            self.pages = [Page(1), Page(2), Page(3)]

        def __len__(self):
            return len(self.pages)

        def __getitem__(self, index):
            return self.pages[index]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    fake_fitz = SimpleNamespace(open=lambda _filename: Document())
    monkeypatch.setitem(sys.modules, "fitz", fake_fitz)

    elements = partition_pdf_pymupdf_native("sample.pdf", page_numbers=[3, 1, 3])

    assert [element.text for element in elements] == ["Native page 1", "Native page 3"]
    assert [element.metadata.page_number for element in elements] == [1, 3]
    assert [element.metadata.native_block_index for element in elements] == [0, 0]


def test_native_parser_rejects_empty_valid_page_selection(monkeypatch):
    class Document:
        def __len__(self):
            return 2

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setitem(
        sys.modules,
        "fitz",
        SimpleNamespace(open=lambda _filename: Document()),
    )

    with pytest.raises(ValueError, match="no valid page numbers"):
        partition_pdf_pymupdf_native("sample.pdf", page_numbers=[0, 9])
