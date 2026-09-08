import pytest

from src.utils.persian_normalizer import (
    clean_persian_query_variation,
    normalize_document_text,
    normalize_persian_text,
    normalize_relational_text,
    normalize_search_text,
    to_ascii_digits,
)

pytestmark = [pytest.mark.unit, pytest.mark.persian]


def test_persian_normalization_is_deterministic_and_preserves_structure():
    source = "  كِتاب\u200f  يكي\r\nمي\u200c رود  ١٢٣  "

    normalized = normalize_persian_text(source)

    assert normalized == "کتاب یکی\nمی‌رود ۱۲۳"
    assert normalize_persian_text(normalized) == normalized


def test_query_prefix_cleanup_does_not_remove_numbers_inside_query():
    query = "۲. شرایط ماده ۱۲۳ قانون چیست؟"

    assert clean_persian_query_variation(query) == "شرایط ماده ۱۲۳ قانون چیست؟"


def test_normalizer_is_safe_for_non_persian_content():
    text = "English API v2.0\nSecond paragraph."

    assert normalize_persian_text(text) == text


def test_normalizer_repairs_unambiguous_pdf_script_boundaries():
    text = "ChatGPTمدل پاسخ داد.سپس RAGوارد مرحله بعد شد."

    assert normalize_persian_text(text) == (
        "ChatGPT مدل پاسخ داد. سپس RAG وارد مرحله بعد شد."
    )


def test_document_normalizer_ignores_unsupported_language_hints():
    text = "RAG برای جستجوی فارسی"

    assert normalize_document_text(text, ["unsupported"]) == text


def test_search_normalizer_centralizes_case_whitespace_and_optional_digits():
    source = "  API  كد ١٢۳\nمقدار  "

    assert normalize_search_text(source) == "api کد ۱۲۳ مقدار"
    assert normalize_search_text(source, ascii_digits=True) == "api کد 123 مقدار"


def test_relational_normalizer_splits_zwnj_and_uses_ascii_digits():
    assert normalize_relational_text("پیش\u200cفاکتور ١٢۳") == "پیش فاکتور 123"
    assert to_ascii_digits("نسخه ۱۲٣") == "نسخه 123"
