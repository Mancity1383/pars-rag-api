import pytest

from src.rag.ingestion.ocr_quality import assess_visual_ocr_text
from src.rag.ingestion.pdf_ocr import _sort_ocr_lines_reading_order
from src.rag.retrieval.neighbor_selection import is_heading_anchor_chunk
from src.services.oracle_db import (
    is_meaningful_neighbor_chunk,
    select_logical_neighbors,
)

pytestmark = [pytest.mark.unit, pytest.mark.ocr]


def test_short_numeric_figure_ocr_is_rejected_without_language_bias():
    result = assess_visual_ocr_text("۷۸۹\n65 4", confidence=0.91)

    assert result["accepted"] is False
    assert "short_numeric_only_visual_text" in result["reasons"]


def test_meaningful_multilingual_figure_ocr_is_accepted():
    for text in (
        "MCP Client\nRoots\nSampling",
        "کلاینت MCP\nریشه‌ها\nنمونه‌گیری",
    ):
        result = assess_visual_ocr_text(text, confidence=0.86)
        assert result["accepted"] is True


def test_caption_nouns_and_persian_zwnj_are_not_rejected_as_noise():
    caption = assess_visual_ocr_text("شکل", confidence=0.90)
    assert "isolated_short_token" not in caption["reasons"]
    result = assess_visual_ocr_text("پیاده‌سازی", confidence=0.90)
    assert result["accepted"] is True
    assert result["symbol_ratio"] == 0.0


def test_embedded_image_placeholder_is_rejected():
    result = assess_visual_ocr_text("Embedded image on page 1", confidence=0.99)

    assert result["accepted"] is False
    assert "empty_or_placeholder" in result["reasons"]


def test_ocr_boxes_on_same_visual_row_are_sorted_left_to_right():
    lines = [
        {"text": "Sampling", "bbox": [389, 219, 453, 236]},
        {"text": "MCP Client", "bbox": [222, 46, 314, 64]},
        {"text": "Roots", "bbox": [200, 220, 238, 234]},
    ]

    ordered = _sort_ocr_lines_reading_order(lines)

    assert [line["text"] for line in ordered] == [
        "MCP Client",
        "Roots",
        "Sampling",
    ]


def test_persian_ocr_boxes_on_same_visual_row_are_sorted_right_to_left():
    lines = [
        {"text": "متن توضیحی", "bbox": [90, 100, 240, 125]},
        {"text": "کلاینت در", "bbox": [300, 101, 390, 124]},
    ]

    ordered = _sort_ocr_lines_reading_order(lines)

    assert [line["text"] for line in ordered] == ["کلاینت در", "متن توضیحی"]


def test_persian_two_column_ocr_reads_complete_right_column_first():
    lines = [
        {
            "text": f"متن راست {index}",
            "bbox": [610, 100 + index * 40, 930, 125 + index * 40],
        }
        for index in range(4)
    ] + [
        {
            "text": f"متن چپ {index}",
            "bbox": [70, 100 + index * 40, 390, 125 + index * 40],
        }
        for index in range(4)
    ]

    ordered = _sort_ocr_lines_reading_order(lines)

    assert [line["text"] for line in ordered] == [
        *(f"متن راست {index}" for index in range(4)),
        *(f"متن چپ {index}" for index in range(4)),
    ]


def test_logical_neighbors_skip_tiny_image_ocr_chunks():
    rows = [
        {
            "id": "text-before",
            "chunk_index": 22,
            "page_number": 9,
            "content": "Tools",
            "type": ["text"],
        },
        {
            "id": "image-before",
            "chunk_index": 23,
            "page_number": 9,
            "content": "F",
            "type": ["text", "image"],
        },
        {
            "id": "image-after",
            "chunk_index": 25,
            "page_number": 9,
            "content": "۷۸۹\n65 4",
            "type": ["text", "image"],
        },
        {
            "id": "text-after",
            "chunk_index": 26,
            "page_number": 9,
            "content": "امکان دسترسی کنترل شده به فایل‌های محلی فراهم می‌شود.",
            "type": ["text"],
        },
        {
            "id": "other-page",
            "chunk_index": 27,
            "page_number": 10,
            "content": "Sampling Primitive",
            "type": ["text"],
        },
    ]

    selected = select_logical_neighbors(
        rows,
        target_index=24,
        target_page=9,
        radius=1,
    )

    assert [row["id"] for row in selected] == ["text-before", "text-after"]


def test_neighbor_candidates_are_narrative_only():
    for content_type in ("image", "table", "code"):
        assert not is_meaningful_neighbor_chunk(
            {
                "content": "Meaningful-looking atomic content with enough words",
                "type": ["text", content_type],
            }
        )

    assert is_meaningful_neighbor_chunk({"content": "عنوان", "type": ["text"]})


def test_heading_anchor_requires_explicit_ingestion_provenance():
    heading = {
        "content": "مراحل اجرای الگوریتم DBSCAN",
        "type": ["text"],
        "original_content": {"section_title": "مراحل اجرای الگوریتم DBSCAN"},
    }

    assert is_heading_anchor_chunk(heading)
    assert not is_heading_anchor_chunk(
        {
            "content": "این جمله کوتاه است.",
            "type": ["text"],
            "original_content": {"section_title": "این جمله کوتاه است."},
        }
    )
    assert not is_heading_anchor_chunk(
        {"content": "مراحل اجرای الگوریتم DBSCAN", "type": ["text"]}
    )


def test_logical_neighbors_enforce_section_and_prefer_same_page():
    rows = [
        {
            "id": "closer-other-page",
            "chunk_index": 9,
            "page_number": 8,
            "section_id": "architecture",
            "content": "ادامه بخش معماری در صفحه دیگر",
            "type": ["text"],
        },
        {
            "id": "same-page",
            "chunk_index": 7,
            "page_number": 7,
            "section_id": "architecture",
            "content": "توضیح مرتبط در همین صفحه",
            "type": ["text"],
        },
        {
            "id": "wrong-section",
            "chunk_index": 11,
            "page_number": 7,
            "section_id": "security",
            "content": "متن نزدیک ولی متعلق به بخش دیگر",
            "type": ["text"],
        },
        {
            "id": "same-section-after",
            "chunk_index": 12,
            "page_number": 7,
            "section_id": "architecture",
            "content": "ادامه توضیح معماری در همین صفحه",
            "type": ["text"],
        },
    ]

    selected = select_logical_neighbors(
        rows,
        target_index=10,
        target_page=7,
        target_section="architecture",
        radius=1,
    )

    assert [row["id"] for row in selected] == [
        "same-page",
        "same-section-after",
    ]


def test_heading_can_collect_bounded_forward_children_across_sections():
    rows = [
        {
            "id": "previous-section",
            "chunk_index": 636,
            "page_number": 105,
            "section_id": "previous",
            "content": "متن بخش قبلی که نباید وارد شود.",
            "type": ["text"],
        },
        *[
            {
                "id": f"step-{number}",
                "chunk_index": 637 + number,
                "page_number": 105,
                "section_id": f"step-section-{number}",
                "content": f"{number}. توضیح کامل مرحله {number}",
                "type": ["text"],
            }
            for number in range(1, 5)
        ],
        {
            "id": "too-far",
            "chunk_index": 642,
            "page_number": 106,
            "section_id": "unrelated",
            "content": "بخش بعدی و خارج از محدوده",
            "type": ["text"],
        },
    ]

    selected = select_logical_neighbors(
        rows,
        target_index=637,
        target_page=105,
        target_section="heading",
        radius=4,
        allow_forward_section_transition=True,
        forward_only=True,
    )

    assert [row["id"] for row in selected] == [
        "step-1",
        "step-2",
        "step-3",
        "step-4",
    ]
