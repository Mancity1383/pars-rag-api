import pytest
from unstructured.documents.elements import (
    ElementMetadata,
    Image,
    NarrativeText,
    PageBreak,
    Table,
    Title,
)

from src.rag.ingestion.docx_partitioning import _looks_like_narrative
from src.rag.ingestion.element_context import (
    find_caption_for_element,
    normalize_elements_context,
    parse_caption,
)
from src.rag.ingestion.spreadsheet_relational import ValueMatch, _row_filter_sql

pytestmark = pytest.mark.unit


def test_caption_false_positives_are_rejected():
    assert parse_caption("شکل‌گیری بازار در فصل سوم") is None
    assert parse_caption("Tableau dashboard analytics") is None
    assert parse_caption("اشکال سیستم و باگ‌ها") is None
    assert parse_caption("جدول‌ها و نمودارها") is None


def test_persian_figure_and_table_captions():
    c1 = parse_caption("جدول ۳-۲: نتایج فروش سالانه")
    assert c1 is not None
    assert c1["kind"] == "table"
    assert c1["number"] == "۳-۲"

    c2 = parse_caption("تصویر ۲-۱ — معماری شبکه")
    assert c2 is not None
    assert c2["kind"] == "figure"

    c3 = parse_caption("Fig. 4 — System Overview")
    assert c3 is not None
    assert c3["kind"] == "figure"


def test_caption_search_directions_are_independent():
    # Table prefers backward scan up to 3
    t_cap = NarrativeText(
        text="جدول ۱: فهرست نمونه‌ها", metadata=ElementMetadata(page_number=1)
    )
    tbl = Table(text="نام | سن\nعلی | 30", metadata=ElementMetadata(page_number=1))
    elements = [t_cap, tbl]
    assert find_caption_for_element(elements, 1, "table") == "جدول ۱: فهرست نمونه‌ها"

    # Figure prefers forward scan first (caption below image)
    img = Image(text="Diagram", metadata=ElementMetadata(page_number=1))
    fig_cap = NarrativeText(
        text="شکل ۲: دیاگرام سیستم", metadata=ElementMetadata(page_number=1)
    )
    elements2 = [img, fig_cap]
    assert find_caption_for_element(elements2, 0, "figure") == "شکل ۲: دیاگرام سیستم"


def test_caption_does_not_cross_page_boundary():
    t_cap = NarrativeText(text="جدول ۱: نتایج", metadata=ElementMetadata(page_number=1))
    pb = PageBreak(text="")
    tbl = Table(text="داده | مقدار", metadata=ElementMetadata(page_number=2))
    elements = [t_cap, pb, tbl]
    assert find_caption_for_element(elements, 2, "table") is None


def test_table_text_is_not_mutated_by_caption():
    t_cap = NarrativeText(text="جدول ۵: آمار", metadata=ElementMetadata(page_number=1))
    tbl = Table(text="شهر | واحد\nتهران | 10", metadata=ElementMetadata(page_number=1))
    elements = [t_cap, tbl]

    normalized = normalize_elements_context(elements, "doc.pdf")
    norm_table = next(el for el in normalized if isinstance(el, Table))

    assert norm_table.text == "شهر | واحد\nتهران | 10"  # Text preserved pure
    assert norm_table.metadata.table_caption == "جدول ۵: آمار"
    assert "[Table Caption: جدول ۵: آمار]" in norm_table.metadata.embedding_prefix


def make_meta(page=1, heading_level=None):
    meta = ElementMetadata(page_number=page)
    if heading_level is not None:
        meta.heading_level = heading_level
    return meta


def test_section_id_survives_page_number_change():
    h1 = Title(text="امنیتی", metadata=make_meta(page=1, heading_level=1))
    p1 = NarrativeText(text="محتوا ۱", metadata=make_meta(page=1))

    h2 = Title(text="امنیتی", metadata=make_meta(page=10, heading_level=1))
    p2 = NarrativeText(text="محتوا ۱", metadata=make_meta(page=10))

    norm1 = normalize_elements_context([h1, p1], "doc.pdf")
    norm2 = normalize_elements_context([h2, p2], "doc.pdf")

    assert norm1[0].metadata.section_id == norm2[0].metadata.section_id


def test_duplicate_heading_names_get_unique_ids():
    h1 = Title(text="فصل ۱", metadata=make_meta(page=1, heading_level=1))
    sub1 = Title(text="مقدمه", metadata=make_meta(page=1, heading_level=2))

    h2 = Title(text="فصل ۲", metadata=make_meta(page=1, heading_level=1))
    sub2 = Title(text="مقدمه", metadata=make_meta(page=1, heading_level=2))

    normalized = normalize_elements_context([h1, sub1, h2, sub2], "doc.pdf")
    ids = [el.metadata.section_id for el in normalized if isinstance(el, Title)]

    assert len(ids) == 4
    assert ids[1] != ids[3]  # Chapter 1 > Intro != Chapter 2 > Intro


def test_context_normalization_is_idempotent():
    h1 = Title(text="معماری", metadata=make_meta(page=1, heading_level=1))
    t1 = Table(text="ستون ۱ | ستون ۲", metadata=make_meta(page=1))
    elements = [h1, t1]

    once = normalize_elements_context(elements, "doc.pdf")
    prefix_once = getattr(once[1].metadata, "embedding_prefix", "")

    twice = normalize_elements_context(once, "doc.pdf")
    prefix_twice = getattr(twice[1].metadata, "embedding_prefix", "")

    assert prefix_once == prefix_twice
    assert twice[0].metadata.section_id == once[0].metadata.section_id


def test_persian_docx_colon_headings_are_titles():
    assert _looks_like_narrative("مقدمه:") is False
    assert _looks_like_narrative("نتیجه‌گیری:") is False
    assert _looks_like_narrative("روش اجرا و برنامه‌ریزی:") is False


def test_prefix_match_escapes_percent_and_underscore():
    val_match = ValueMatch(
        query_term="100%", mode="prefix", pattern=r"100\%", matched_values=("100%",)
    )
    sql, binds = _row_filter_sql("proj_1", [val_match])

    assert "LIKE :filter_0 ESCAPE '\\'" in sql
    assert binds["filter_0"] == r"100\%"
