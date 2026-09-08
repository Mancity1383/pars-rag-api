from __future__ import annotations

import builtins

import pytest
from pypdf import PdfReader

pytestmark = pytest.mark.unit


def test_pdf_factory_reportlab_fallback_produces_valid_pdf(
    sample_pdf_factory,
    monkeypatch,
):
    real_import = builtins.__import__

    def without_fitz(name, *args, **kwargs):
        if name == "fitz":
            raise ImportError("fitz intentionally unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_fitz)
    path = sample_pdf_factory(content_pages=["First page", "Second page"])
    reader = PdfReader(path)

    assert len(reader.pages) == 2
    assert "First page" in (reader.pages[0].extract_text() or "")
    assert "Second page" in (reader.pages[1].extract_text() or "")
