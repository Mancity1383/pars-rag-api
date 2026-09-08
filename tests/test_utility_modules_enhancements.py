import pytest

from src.utils.document_heuristics import (
    classify_visual_type,
    detect_visual_type,
    is_figure_caption,
    is_toc_heading,
    is_toc_marker,
)
from src.utils.persian_normalizer import (
    _repair_visual_order_persian,
    clean_persian_query_variation,
    normalize_persian_text,
)
from src.utils.text_analysis import TEXT_ANALYZER

pytestmark = pytest.mark.unit


def test_toc_marker_does_not_match_protocol():
    assert is_toc_marker("protocol") is False
    assert is_toc_marker("table of contents") is True
    assert is_toc_marker("فهرست مطالب") is True


def test_toc_heading_accepts_exact_fehrest():
    assert is_toc_heading("فهرست") is True
    assert is_toc_heading("فهرست مطالب") is True


def test_caption_rejects_persian_word_prefix():
    assert is_figure_caption("شکلگیری بازار در فصل بهار") is False
    assert is_figure_caption("شکل ۱: نمودار فروش سالانه") is True


def test_caption_rejects_schematic():
    assert is_figure_caption("schematic overview of the system architecture") is False
    assert is_figure_caption("Figure 2: Architecture Overview") is True


def test_flowchart_precedes_chart_detection():
    assert detect_visual_type("نمودار جریان کار سیستم") == "flowchart"
    assert detect_visual_type("نمودار میزان فروش") == "chart"


def test_empty_visual_evidence_returns_unknown():
    assert detect_visual_type("", "") == "unknown"


def test_visual_decision_explains_flowchart_classification():
    decision = classify_visual_type(
        "فرایند ثبت سفارش",
        "شروع → بررسی موجودی → پرداخت → پایان",
    )

    assert decision.label == "flowchart"
    assert decision.confidence >= 0.7
    assert "multiple_arrows" in decision.reasons
    assert dict(decision.scores)["flowchart"] >= 0.7


def test_visual_decision_keeps_generic_evidence_uncertain():
    decision = classify_visual_type("تصویر محصول")

    assert decision.label == "image"
    assert decision.confidence < 0.5
    assert decision.reasons == ("insufficient_specific_evidence",)


def test_explicit_visual_signal_beats_dense_ocr_fallback():
    visible_text = " ".join(["مقدار فروش سالانه"] * 50)
    decision = classify_visual_type("نمودار ستونی فروش", visible_text)

    assert decision.label == "chart"
    assert dict(decision.scores)["scanned_text"] > 0.5


def test_single_arrow_does_not_imply_flowchart():
    decision = classify_visual_type("تصویر مسیر", "تهران → شیراز")

    assert decision.label == "image"


def test_formula_can_be_detected_from_visible_symbols():
    decision = classify_visual_type("نتیجه محاسبات", "x = y + z")

    assert decision.label == "formula"
    assert "multiple_formula_symbols" in decision.reasons


def test_visual_order_repairs_runs_independently():
    # Surrounding LTR code/text should remain intact
    line = "تست API-123 سیستم"
    repaired = _repair_visual_order_persian(line)
    assert "API-123" in repaired


def test_persian_normalization_is_idempotent():
    text = "متن تست فارسی با ك و ي عربی و  فاصله‌های    اضافی."
    norm1 = normalize_persian_text(text)
    norm2 = normalize_persian_text(norm1)
    assert norm1 == norm2


def test_query_prefix_preserves_four_digit_year():
    text = "1403: گزارش سالانه نمونه"
    cleaned = clean_persian_query_variation(text)
    assert "1403" in cleaned


def test_analyzer_output_is_deterministic():
    tokens1 = TEXT_ANALYZER.analyze("نویسنده کتاب مطالب را نوشت", profile="general")
    tokens2 = TEXT_ANALYZER.analyze("نویسنده کتاب مطالب را نوشت", profile="general")
    assert tokens1 == tokens2


def test_bm25_analysis_does_not_expand_document_length():
    text = "نویسنده مقاله را نوشت"
    # Single canonical token per word when expand_forms=False
    tokens = TEXT_ANALYZER.analyze(text, expand_forms=False)
    word_count = len(text.split())
    assert len(tokens) <= word_count


def test_relational_profile_preserves_az_ta():
    tokens = TEXT_ANALYZER.analyze(
        "از سال 1400 تا 1403", profile="relational", remove_stopwords=True
    )
    assert "از" in tokens
    assert "تا" in tokens


def test_general_profile_removes_common_stopwords():
    tokens = TEXT_ANALYZER.analyze(
        "از سال 1400 تا 1403", profile="general", remove_stopwords=True
    )
    assert "از" not in tokens
    assert "تا" not in tokens
