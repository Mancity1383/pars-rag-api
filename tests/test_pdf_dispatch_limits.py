from __future__ import annotations

import fitz
import pytest

from src.rag.ingestion import pdf_dispatch

pytestmark = [pytest.mark.unit]


def _write_pdf(path, *, pages: int) -> None:
    document = fitz.open()
    try:
        for _ in range(pages):
            document.new_page()
        document.save(path)
    finally:
        document.close()


def test_pdf_page_limit_rejects_oversized_document(tmp_path, monkeypatch):
    pdf_path = tmp_path / "too-many-pages.pdf"
    _write_pdf(pdf_path, pages=3)
    monkeypatch.setitem(pdf_dispatch.appConfig, "pdf_ingestion_max_pages", 2)

    with pytest.raises(ValueError, match=r"3 pages.*maximum is 2"):
        pdf_dispatch._validate_pdf_resource_limits(str(pdf_path))


def test_pdf_page_limit_runs_before_any_parser(tmp_path, monkeypatch):
    pdf_path = tmp_path / "too-many-pages.pdf"
    _write_pdf(pdf_path, pages=2)
    monkeypatch.setitem(pdf_dispatch.appConfig, "pdf_ingestion_max_pages", 1)
    parser_started = False

    def unexpected_strategy(*_args, **_kwargs):
        nonlocal parser_started
        parser_started = True
        return []

    monkeypatch.setattr(pdf_dispatch, "_run_strategy", unexpected_strategy)

    with pytest.raises(ValueError, match="configured maximum"):
        pdf_dispatch.partition_pdf_with_fallback(str(pdf_path))

    assert parser_started is False
