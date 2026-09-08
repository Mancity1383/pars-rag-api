from __future__ import annotations

import pytest

from src.utils.document_heuristics import (
    detect_visual_type,
    is_caption_placeholder,
    is_toc_marker,
)
from src.utils.text_analysis import TEXT_ANALYZER

pytestmark = pytest.mark.unit


def test_text_analyzer_normalization_and_verb_stems():
    # Persian Unicode normalization
    assert TEXT_ANALYZER.normalize("يك كتاب") == "یک کتاب"

    # Verb stems (می‌نویسیم -> نوشت, نویس)
    forms = TEXT_ANALYZER.canonical_forms("می‌نویسیم")
    assert "نویس" in forms or "نوشت" in forms

    # Plural suffixes (کتاب‌ها -> کتاب)
    forms_plural = TEXT_ANALYZER.canonical_forms("کتاب‌ها")
    assert "کتاب" in forms_plural


def test_domain_protected_stopwords():
    # Structural domain terms like 'سال', 'تاریخ', 'قیمت' must NOT be stripped
    tokens = TEXT_ANALYZER.analyze("فروش سال ۱۴۰۲", remove_stopwords=True)
    assert "سال" in tokens
    assert "فروش" in tokens


def test_analyzer_equivalence():
    # Index and Query tokens must match identically
    query_tokens = TEXT_ANALYZER.analyze("قیمت کالاها", remove_stopwords=True)
    index_tokens = TEXT_ANALYZER.analyze("قیمت کالاها", remove_stopwords=True)
    assert query_tokens == index_tokens


def test_document_heuristics_toc_markers():
    assert is_toc_marker("فهرست مطالب") is True
    assert is_toc_marker("فهرست عناوین") is True
    assert is_toc_marker("فهرست جداول") is True
    assert is_toc_marker("فهرست اشکال") is True
    assert is_toc_marker("Table of Contents") is True
    assert is_toc_marker("TOC") is True
    assert is_toc_marker("مقدمه") is False
    assert is_toc_marker("Table of Contents: 3") is True
    assert is_toc_marker("protocol") is False


def test_document_heuristics_caption_placeholder():
    assert is_caption_placeholder("شکل ۱") is True
    assert is_caption_placeholder("تصویر شماره ۲ در صفحه ۱۰") is True
    assert is_caption_placeholder("Figure 2 on page 5") is True
    assert is_caption_placeholder("یک متن معمولی") is False


def test_detect_visual_type():
    assert detect_visual_type("نمودار فروش سالانه") == "chart"
    assert detect_visual_type("فلوچارت فرایند سفارش") == "flowchart"
    assert detect_visual_type("فرمول محاسباتی") == "formula"
    assert detect_visual_type("Screenshot of page") == "screenshot"
    assert detect_visual_type("یک تصویر", visible_text="x" * 350) == "scanned_text"
    assert detect_visual_type("دیگرام ساده") == "diagram"
