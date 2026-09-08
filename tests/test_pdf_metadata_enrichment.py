import pytest
from unstructured.documents.elements import (
    ElementMetadata,
    Image,
    NarrativeText,
    Table,
    Title,
)

from src.rag.ingestion.element_context import (
    _generate_stable_section_id,
    normalize_elements_context,
)

pytestmark = pytest.mark.unit


def test_element_context_hash_stable_section_id():
    sec1 = _generate_stable_section_id("doc.pdf", ["Chapter 1", "Security"], 2, 1)
    sec2 = _generate_stable_section_id("doc.pdf", ["Chapter 1", "Security"], 2, 1)
    sec3 = _generate_stable_section_id("doc.pdf", ["Chapter 2", "Settings"], 2, 1)

    assert sec1 == sec2
    assert sec1 != sec3
    assert sec1.startswith("sec-")


def test_element_context_no_section_leakage():
    elements = [
        Title(text="بخش اول: معماری"),
        NarrativeText(text="پاراگراف بخش معماری"),
        Title(text="بخش دوم: امنیت"),
        NarrativeText(text="پاراگراف بخش امنیت"),
    ]

    normalized = normalize_elements_context(elements, "test.pdf")

    p1 = normalized[1]
    p2 = normalized[3]

    assert p1.metadata.section_title == "بخش اول: معماری"
    assert p2.metadata.section_title == "بخش دوم: امنیت"
    assert p1.metadata.section_id != p2.metadata.section_id


def test_element_context_bounded_table_caption_window():
    # Table caption within 3 elements should bind
    elements_near = [
        Title(text="فصل جدول‌ها"),
        NarrativeText(text="جدول ۱: لیست کاربران فعال"),
        Table(text="نام | رول\nعلی | مدیر"),
    ]
    norm_near = normalize_elements_context(
        elements_near, "test.pdf", max_caption_window=3
    )
    table_near = norm_near[2]
    assert hasattr(table_near.metadata, "table_caption")
    assert "جدول ۱" in table_near.metadata.table_caption
    assert "[Table Caption: جدول ۱" in getattr(
        table_near.metadata, "embedding_prefix", ""
    )

    # Farther than lookback window (4 elements away) should not bind as caption
    elements_far = [
        Title(text="فصل جدول‌ها"),
        NarrativeText(text="جدول ۲: کاربران قدیم"),
        NarrativeText(text="توضیح متنی بی ارتباط ۱"),
        NarrativeText(text="توضیح متنی بی ارتباط ۲"),
        NarrativeText(text="توضیح متنی بی ارتباط ۳"),
        Table(text="نام | رول\nرضا | کاربر"),
    ]
    norm_far = normalize_elements_context(
        elements_far, "test.pdf", max_caption_window=3
    )
    table_far = norm_far[5]
    assert (
        not hasattr(table_far.metadata, "table_caption")
        or table_far.metadata.table_caption is None
    )


def test_element_context_respects_custom_caption_window():
    narrow = [
        NarrativeText(text="جدول ۳: فروش"),
        NarrativeText(text="واحد: میلیون ریال"),
        Table(text="سال | مبلغ\n۱۴۰۳ | ۱۲"),
    ]
    normalized_narrow = normalize_elements_context(
        narrow,
        "test.pdf",
        max_caption_window=1,
    )
    assert getattr(normalized_narrow[2].metadata, "table_caption", None) is None

    wide = [
        NarrativeText(text="جدول ۳: فروش"),
        NarrativeText(text="واحد: میلیون ریال"),
        Table(text="سال | مبلغ\n۱۴۰۳ | ۱۲"),
    ]
    normalized_wide = normalize_elements_context(
        wide,
        "test.pdf",
        max_caption_window=2,
    )
    assert normalized_wide[2].metadata.table_caption == "جدول ۳: فروش"


def test_element_context_image_context_binding():
    meta1 = ElementMetadata()
    meta1.heading_level = 1
    meta2 = ElementMetadata()
    meta2.heading_level = 2

    elements = [
        Title(text="سیستم طراحی", metadata=meta1),
        Title(text="معماری شبکه", metadata=meta2),
        Image(text="Embedded figure", metadata=ElementMetadata()),
    ]

    normalized = normalize_elements_context(elements, "diag.pdf")
    img = normalized[2]

    assert hasattr(img.metadata, "context_text")
    assert "Section: سیستم طراحی > معماری شبکه" in img.metadata.context_text


def test_mislabeled_figure_titles_bind_as_captions_without_polluting_sections():
    old_caption_meta = ElementMetadata(page_number=9)
    old_caption_meta.heading_level = 1
    section_meta = ElementMetadata(page_number=10)
    section_meta.heading_level = 2
    current_caption_meta = ElementMetadata(page_number=10)
    current_caption_meta.heading_level = 1
    elements = [
        Title("Figure 4. AR/VR system composition", metadata=old_caption_meta),
        Title(
            "6.1 Case Study: VR-Based Soft Skills Training",
            metadata=section_meta,
        ),
        Image(
            "Embedded chart",
            metadata=ElementMetadata(page_number=10),
        ),
        Title("Figure 6. Time to complete training", metadata=current_caption_meta),
    ]

    normalized = normalize_elements_context(elements, "case-study.pdf")
    image = normalized[2]
    current_caption = normalized[3]

    assert image.metadata.section_path == (
        "6.1 Case Study: VR-Based Soft Skills Training"
    )
    assert "Figure 4" not in image.metadata.section_path
    assert image.metadata.caption == "Figure 6. Time to complete training"
    assert current_caption.metadata.caption_bound is True
    assert current_caption.metadata.caption_bound_to == "figure"

    normalized_again = normalize_elements_context(normalized, "case-study.pdf")
    assert normalized_again[2].metadata.caption == (
        "Figure 6. Time to complete training"
    )
    assert "Figure 4" not in normalized_again[2].metadata.section_path


def test_layout_lost_short_headings_create_stable_nested_sections():
    elements = [
        Title("MCP — Model Context Protocol"),
        NarrativeText("واقعی انجام شود."),
        NarrativeText("مؤلفه\nهای سمت کلاینت"),
        NarrativeText("1\n.\n\nRoot Primitive"),
        NarrativeText("مانند اجرای یک کوئری SQL یا ایجاد فایل جدید در سیستم."),
        Image("Embedded image on page 9"),
        NarrativeText("امکان دسترسی کنترل شده به فایل‌های محلی را فراهم می‌کند."),
        NarrativeText("2\n.\n\nSampling Primitive"),
        NarrativeText("به سرور اجازه می‌دهد در صورت نیاز از مدل کمک بگیرد."),
    ]
    for element in elements:
        element.metadata.page_number = 9

    normalized = normalize_elements_context(elements, "architecture.pdf")

    client_heading = normalized[2]
    root_heading = normalized[3]
    root_body = normalized[6]
    sampling_heading = normalized[7]
    assert client_heading.metadata.section_path.endswith("مؤلفه\nهای سمت کلاینت")
    assert root_heading.metadata.section_path.endswith(
        "مؤلفه\nهای سمت کلاینت > 1\n.\n\nRoot Primitive"
    )
    assert root_body.metadata.section_id == root_heading.metadata.section_id
    assert (
        sampling_heading.metadata.heading_level == root_heading.metadata.heading_level
    )
    assert sampling_heading.metadata.section_id != root_heading.metadata.section_id


def test_short_discourse_marker_is_not_promoted_to_heading():
    elements = [
        Title("نمونه‌ها"),
        NarrativeText("روش اصلی در جمله قبل توضیح داده شد."),
        NarrativeText("برای مثال"),
        NarrativeText("این جمله یک نمونه عادی از متن پیوسته را ارائه می‌کند."),
    ]

    normalized = normalize_elements_context(elements, "examples.pdf")

    assert not getattr(normalized[2].metadata, "implicit_heading", False)
    assert normalized[2].metadata.section_title == "نمونه‌ها"
