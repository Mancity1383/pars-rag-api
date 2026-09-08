from collections import Counter
from types import SimpleNamespace

import pytest
from unstructured.documents.elements import ElementMetadata, Image, NarrativeText, Table

from src.rag.ingestion.pdf_figures import _extract_images, _repeated_image_xrefs
from src.rag.ingestion.pdf_quality import (
    _has_borderless_matrix_candidate,
    _semantic_raster_image_count,
    evaluate_partition,
    evaluate_structure_coverage,
    evaluate_text_quality,
    find_high_confidence_table_groups,
    inspect_pdf_structure,
    page_has_vector_figure,
)
from src.rag.ingestion.pdf_tables import _expand_compound_table_rows

pytestmark = [pytest.mark.unit]


def test_quality_score_rejects_garbled_spacing_and_mojibake():
    healthy = (
        "This report explains retrieval, reranking, and evaluation in complete "
        "sentences with normal word boundaries."
    )
    broken = (
        "Thisreportexplainsretrievalrerankingandevaluationwithoutvalidwordboundaries "
        "Ã© Ã© \ue123"
    )

    assert evaluate_text_quality(healthy)["score"] > 0.9
    assert evaluate_text_quality(broken)["score"] < 0.62


def test_quality_rejects_joined_prose_on_a_code_page():
    mixed = (
        "def custom_query(self, query_str):\n"
        "Thissectiondocumentskeycodeclassesandmethodswithin"
        "thepipelinewithoutvalidwordboundaries.\n"
        "return query_str"
    )

    quality = evaluate_text_quality(mixed)

    assert "suspicious_joined_words" in quality["reasons"]
    assert quality["score"] < 0.92


def test_quality_rejects_broken_rtl_font_map_fragments():
    broken = (
        "ع هذسک ع ای هذسک ؽواس صفح وا سا تحلیل عیغتن فش ػ ای تش تی "
        "تذ یی هغت ذ اداس فشآی ذ ای هالی فش ػ تاسیخ تص یة هذاسک هشتثط"
    )
    healthy = (
        "این مستند روش اجرای یک فرایند نمونه را به صورت کامل توضیح می‌دهد "
        "و نتیجه آزمایش پس از بررسی در سامانه ثبت خواهد شد."
    )

    broken_quality = evaluate_text_quality(broken)
    healthy_quality = evaluate_text_quality(healthy)

    assert "fragmented_rtl_words" in broken_quality["reasons"]
    assert broken_quality["score"] < healthy_quality["score"]
    assert "fragmented_rtl_words" not in healthy_quality["reasons"]


def test_visual_text_rejects_native_labels_when_page_text_map_is_broken():
    from src.rag.ingestion.pdf_figures import _usable_native_visual_text

    short_garbled_label = "4 -3 - پشداخت هات التفا ت USER Pass"

    assert (
        _usable_native_visual_text(
            short_garbled_label,
            page_native_degraded=True,
        )
        == ""
    )
    assert _usable_native_visual_text(
        "فرآیند پرداخت مابه‌التفاوت",
        page_native_degraded=False,
    )


def test_partition_quality_reports_missing_and_bad_pages():
    elements = [
        NarrativeText(
            "A healthy paragraph with enough readable words and normal spacing.",
            metadata=ElementMetadata(page_number=1),
        ),
        NarrativeText(
            "Thispagecontainsaverylongandclearlybrokenjoinedtokenwithoutspaces",
            metadata=ElementMetadata(page_number=2),
        ),
    ]

    quality = evaluate_partition(
        elements,
        total_pages=3,
        minimum_page_quality=0.62,
    )

    assert 3 in quality["bad_pages"]
    assert quality["coverage"] == 0.6667


def test_partition_quality_handles_invalid_page_metadata_fail_closed():
    element = NarrativeText(
        "A healthy paragraph with readable source evidence.",
        metadata=ElementMetadata(page_number="invalid"),
    )

    quality = evaluate_partition([element], total_pages=2)

    assert quality["pages_with_content"] == 1
    assert 2 in quality["bad_pages"]


def test_visual_only_page_passes_the_partition_page_threshold():
    elements = [
        Image(
            "",
            metadata=ElementMetadata(page_number=1),
        )
    ]

    quality = evaluate_partition(
        elements,
        total_pages=1,
        minimum_page_quality=0.62,
    )

    assert quality["pages"][1]["score"] == 0.72
    assert "empty_text" not in quality["pages"][1]["reasons"]
    assert quality["bad_pages"] == []


def test_selected_page_structure_inspection_counts_reused_images_globally(
    monkeypatch,
):
    import fitz

    class _Page:
        def __init__(self, number):
            self.number = number
            self.rect = SimpleNamespace(width=100.0, height=100.0)

        def get_images(self, full=True):
            assert full
            return [(7,)]

        def get_image_rects(self, _xref):
            return [SimpleNamespace(width=60.0, height=60.0)]

        def find_tables(self, **_kwargs):
            return SimpleNamespace(tables=[])

        def get_drawings(self):
            return []

        def get_text(self, mode, sort=True):
            assert mode == "blocks"
            assert sort
            return []

    class _Document:
        def __init__(self):
            self.pages = [_Page(index) for index in range(3)]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __iter__(self):
            return iter(self.pages)

    monkeypatch.setattr(fitz, "open", lambda _filename: _Document())

    expectations = inspect_pdf_structure("repeated-watermark.pdf", page_numbers=[2])

    assert expectations[2]["images"] == 0


def test_partition_quality_does_not_penalize_known_navigation_pages():
    elements = [
        NarrativeText(
            "Readable document content with complete normal word boundaries.",
            metadata=ElementMetadata(page_number=2),
        )
    ]

    quality = evaluate_partition(
        elements,
        total_pages=2,
        ignored_pages={1},
    )

    assert quality["coverage"] == 1.0
    assert quality["bad_pages"] == []
    assert quality["ignored_pages"] == [1]


def test_structure_coverage_detects_silently_dropped_figure():
    elements = [
        NarrativeText(
            "The parser returned text but silently dropped the diagram.",
            metadata=ElementMetadata(page_number=1),
        )
    ]
    coverage = evaluate_structure_coverage(
        elements,
        {1: {"tables": 0, "images": 1}},
    )

    assert coverage["score"] == 0.0
    assert coverage["missing_pages"] == {1: ["figure_or_image_not_preserved"]}


def test_structure_coverage_reports_partial_loss():
    elements = [
        NarrativeText(
            "Readable page text.",
            metadata=ElementMetadata(page_number=1),
        ),
        type(
            "Image",
            (),
            {"metadata": ElementMetadata(page_number=1), "text": "one"},
        )(),
    ]

    coverage = evaluate_structure_coverage(
        elements,
        {1: {"tables": 0, "images": 3}},
    )

    assert coverage["score"] == 0.3333
    assert coverage["missing_pages"] == {1: ["images_partially_preserved:1/3"]}


def test_structure_coverage_checks_table_identity_not_only_count():
    coverage = evaluate_structure_coverage(
        [
            Table(
                "Unrelated | values\nBeta | 20",
                metadata=ElementMetadata(page_number=1),
            )
        ],
        {
            1: {
                "tables": 1,
                "images": 0,
                "table_signatures": [["alpha", "10"]],
            }
        },
    )

    assert coverage["detected_tables"] == 1
    assert coverage["detected_table_identities"] == 0
    assert "table_identity_not_preserved:0/1" in coverage["missing_pages"][1]


def test_borderless_matrix_requires_repeated_stable_atomic_columns():
    class Table:
        def extract(self):
            return [
                ["Process", "Team A", "Team B", "Team C"],
                ["Approve", "R", "A", "I"],
                ["Review", "C", "R", "A"],
                ["Deploy", "I", "C", "R"],
                ["Support", "A", "I", "C"],
            ]

    class Finder:
        tables = [Table()]

    class Page:
        def find_tables(self, **_kwargs):
            return Finder()

    assert _has_borderless_matrix_candidate(Page())


def test_dense_raster_assets_count_as_one_composite_visual():
    class Rect:
        width = 100
        height = 100

    class PageRect:
        width = 1000
        height = 1000

    class Page:
        rect = PageRect()

        def get_images(self, full=True):
            return [(index,) for index in range(10)]

        def get_image_rects(self, _xref):
            return [Rect()]

    assert _semantic_raster_image_count(Page(), Counter()) == 1


def test_repeated_large_watermark_is_not_a_semantic_figure():
    class Rect:
        width = 700
        height = 700

    class PageRect:
        width = 1000
        height = 1000

    class Page:
        rect = PageRect()

        def get_images(self, full=True):
            return [(398,)]

        def get_image_rects(self, _xref):
            return [Rect()]

    assert _semantic_raster_image_count(Page(), Counter({398: 33})) == 0


def test_repeated_image_xrefs_counts_each_asset_once_per_page():
    class Page:
        def __init__(self, xrefs):
            self.xrefs = xrefs

        def get_images(self, full=True):
            return [(xref,) for xref in self.xrefs]

    document = [
        Page([10, 10, 20]),
        Page([10]),
        Page([10, 30]),
    ]

    assert _repeated_image_xrefs(document) == {10}


def test_full_page_scan_image_is_not_duplicated_as_image_chunk():
    class Rect:
        width = 1000
        height = 1000

        def __iter__(self):
            return iter((0, 0, self.width, self.height))

    class Page:
        rect = Rect()

        def get_images(self, full=True):
            return [(77,)]

        def get_image_rects(self, _xref):
            return [Rect()]

    class Document:
        def extract_image(self, _xref):
            raise AssertionError("full-page scan should be rejected before extraction")

    assert (
        _extract_images(
            Document(),
            Page(),
            seen_digests=set(),
            ignore_full_page_images=True,
        )
        == []
    )


def test_collapsed_multiline_table_body_is_expanded_into_records():
    rows = [
        ["2024", "2023", "Description"],
        ["10 20\n30 40\n50 60", None, "Alpha\nBeta\nGamma"],
    ]

    assert _expand_compound_table_rows(rows) == [
        ["2024", "2023", "Description"],
        ["10", "20", "Alpha"],
        ["30", "40", "Beta"],
        ["50", "60", "Gamma"],
    ]


def test_collapsed_table_preserves_interleaved_section_labels():
    rows = [
        ["Value", "Count", "Year"],
        [
            "10 20\n30 40\n50 60\n70 80",
            None,
            "First group\n1380\n1385\nSecond group\n1390\n1391",
        ],
    ]

    assert _expand_compound_table_rows(rows) == [
        ["Value", "Count", "Year"],
        ["First group", None, None],
        ["10", "20", "1380"],
        ["30", "40", "1385"],
        ["Second group", None, None],
        ["50", "60", "1390"],
        ["70", "80", "1391"],
    ]


def test_single_populated_column_flowchart_is_not_a_table():
    class Table:
        bbox = (0, 0, 100, 100)

        def extract(self):
            return [
                ["First process box", None],
                ["Second process box", ""],
                ["Third process box", None],
                ["Fourth process box", ""],
            ]

    class Finder:
        tables = [Table()]

    class Page:
        def find_tables(self):
            return Finder()

    assert find_high_confidence_table_groups(Page()) == []


def test_vector_diagram_without_caption_is_not_confused_with_table_grid(
    monkeypatch,
):
    class Page:
        def get_drawings(self):
            return [{}] * 24

        def get_text(self, mode, sort=True):
            return []

    from src.rag.ingestion import pdf_quality

    page = Page()
    monkeypatch.setattr(
        pdf_quality,
        "find_high_confidence_table_groups",
        lambda _page: [],
    )
    assert page_has_vector_figure(page)

    monkeypatch.setattr(
        pdf_quality,
        "find_high_confidence_table_groups",
        lambda _page: [{"rows": [["A"], ["B"]]}],
    )
    assert not page_has_vector_figure(page)


def test_caption_without_visual_evidence_is_not_a_figure():
    class Page:
        def get_drawings(self):
            return []

        def get_text(self, mode, sort=True):
            return [(0, 0, 10, 10, "Figure 2: referenced elsewhere")]

    assert not page_has_vector_figure(Page())


def test_structure_inspection_can_limit_work_to_selected_source_pages(tmp_path):
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "selected-structure.pdf"
    document = fitz.open()
    for page_number in range(1, 4):
        page = document.new_page()
        page.insert_text((72, 72), f"Page {page_number} content")
    document.save(pdf_path)
    document.close()

    expectations = inspect_pdf_structure(pdf_path, page_numbers=[2])

    assert set(expectations) == {2}
