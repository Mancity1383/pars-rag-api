import pytest
from unstructured.documents.elements import (
    ElementMetadata,
    FigureCaption,
    Image,
    NarrativeText,
    Table,
    Title,
)

from src.rag.ingestion.element_context import normalize_elements_context
from src.rag.ingestion.pdf_ensemble import (
    _check_quality_gate,
    _detect_page_language,
    _merge_docling_page,
    _open_pdf_safe,
    _structure_repair_pages,
    partition_pdf_ensemble,
)
from src.rag.ingestion.pdf_partitioning import (
    _bbox_intersection_ratio,
    _fix_reversed_latin_parens,
    _looks_like_spatial_toc,
)

pytestmark = [pytest.mark.unit]


def _positioned(element, bbox):
    element.metadata.bbox = bbox
    return element


def test_docling_structure_repair_preserves_section_and_caption_order():
    current = normalize_elements_context(
        [
            _positioned(
                Title("Section A", metadata=ElementMetadata(page_number=1)),
                (0, 0, 100, 10),
            ),
            _positioned(
                NarrativeText(
                    "Healthy narrative for section A.",
                    metadata=ElementMetadata(page_number=1),
                ),
                (0, 12, 100, 22),
            ),
            _positioned(
                FigureCaption(
                    "Figure 6. Architecture", metadata=ElementMetadata(page_number=1)
                ),
                (0, 34, 100, 40),
            ),
            _positioned(
                Title("Section B", metadata=ElementMetadata(page_number=1)),
                (0, 45, 100, 55),
            ),
        ],
        "sample.pdf",
    )
    image = _positioned(
        Image(
            "Architecture diagram",
            metadata=ElementMetadata(
                page_number=1,
                image_base64="aW1hZ2U=",
                image_mime_type="image/png",
            ),
        ),
        (0, 24, 100, 32),
    )

    merged, replaced = _merge_docling_page(
        current,
        [image],
        {"tables": 0, "images": 1},
        minimum_page_quality=0.92,
    )
    normalized = normalize_elements_context(merged, "sample.pdf")

    assert not replaced
    assert [type(item).__name__ for item in normalized] == [
        "Title",
        "NarrativeText",
        "Image",
        "FigureCaption",
        "Title",
    ]
    assert image.metadata.section_path == "Section A"
    assert image.metadata.caption == "Figure 6. Architecture"


def test_ensemble_replaces_only_low_quality_parser_output(tmp_path, monkeypatch):
    fitz = pytest.importorskip("fitz")
    from src.rag.ingestion import pdf_partitioning, pymupdf4llm_partitioning

    pdf_path = tmp_path / "one-page.pdf"
    document = fitz.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    broken = NarrativeText(
        "Thispagecontainsaverylongbrokenjoinedtokenandcannotbereliablysearched"
        "becauseallimportantinformationhasbeenmergedwithoutvalidboundaries",
        metadata=ElementMetadata(page_number=1),
    )
    healthy = NarrativeText(
        "This page contains readable text with normal word boundaries.",
        metadata=ElementMetadata(page_number=1),
    )
    monkeypatch.setattr(
        pymupdf4llm_partitioning,
        "partition_pdf_pymupdf4llm",
        lambda *args, **kwargs: [broken],
    )
    monkeypatch.setattr(
        pdf_partitioning,
        "partition_pdf_adaptive",
        lambda *args, **kwargs: [healthy],
    )

    elements = partition_pdf_ensemble(str(pdf_path), ["eng"])

    assert [element.text for element in elements] == [healthy.text]


def test_ensemble_prefers_geometry_aware_parser_for_healthy_persian(
    tmp_path,
    monkeypatch,
):
    fitz = pytest.importorskip("fitz")
    from src.rag.ingestion import pdf_partitioning, pymupdf4llm_partitioning

    pdf_path = tmp_path / "persian.pdf"
    document = fitz.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    scrambled = NarrativeText(
        "مدل پاسخ تولید می کند سپس سند بازیابی می شود ولی ترتیب منطقی خراب است",
        metadata=ElementMetadata(page_number=1),
    )
    ordered = NarrativeText(
        "ابتدا سند بازیابی می شود و سپس مدل پاسخ تولید می کند.",
        metadata=ElementMetadata(page_number=1),
    )
    monkeypatch.setattr(
        pymupdf4llm_partitioning,
        "partition_pdf_pymupdf4llm",
        lambda *args, **kwargs: [scrambled],
    )
    monkeypatch.setattr(
        pdf_partitioning,
        "partition_pdf_adaptive",
        lambda *args, **kwargs: [ordered],
    )

    elements = partition_pdf_ensemble(str(pdf_path), ["fas", "eng"])

    assert [element.text for element in elements] == [ordered.text]


def test_adaptive_parser_handles_multicolumn_and_rotated_pages(tmp_path):
    fitz = pytest.importorskip("fitz")
    from src.rag.ingestion.pdf_partitioning import partition_pdf_adaptive

    pdf_path = tmp_path / "layout-variety.pdf"
    document = fitz.open()
    page = document.new_page(width=595, height=842)
    page.insert_textbox(
        (45, 80, 270, 300),
        "Left column begins here. It contains the first logical section.",
        fontsize=11,
    )
    page.insert_textbox(
        (325, 80, 550, 300),
        "Right column begins here. It contains the second logical section.",
        fontsize=11,
    )
    rotated = document.new_page(width=595, height=842)
    rotated.insert_text(
        (100, 700),
        "Rotated technical annotation",
        fontsize=12,
        rotate=90,
    )
    document.save(pdf_path)
    document.close()

    elements = partition_pdf_adaptive(str(pdf_path), ["eng"])
    page_one_text = "\n".join(
        element.text for element in elements if element.metadata.page_number == 1
    )
    page_two_text = "\n".join(
        element.text for element in elements if element.metadata.page_number == 2
    )

    assert page_one_text.index("Left column") < page_one_text.index("Right column")
    assert "Rotated technical annotation" in page_two_text


def test_ensemble_replaces_fragmented_figure_crops_with_coherent_render(
    tmp_path,
    monkeypatch,
):
    fitz = pytest.importorskip("fitz")
    from src.rag.ingestion import pdf_partitioning, pymupdf4llm_partitioning

    pdf_path = tmp_path / "vector-figure.pdf"
    document = fitz.open()
    page = document.new_page()
    for index in range(60):
        x = 40 + (index % 10) * 45
        y = 80 + (index // 10) * 45
        page.draw_rect((x, y, x + 30, y + 25))
    document.save(pdf_path)
    document.close()

    text = NarrativeText(
        "A readable page containing one complete technical flowchart.",
        metadata=ElementMetadata(page_number=1),
    )
    fragmented = [
        Image(
            text=f"Internal diagram crop {index}",
            metadata=ElementMetadata(
                page_number=1,
                image_base64="YWJj",
                image_mime_type="image/png",
            ),
        )
        for index in range(4)
    ]
    coherent = Image(
        text="Complete technical flowchart",
        metadata=ElementMetadata(
            page_number=1,
            image_base64="ZGVm",
            image_mime_type="image/jpeg",
        ),
    )
    monkeypatch.setattr(
        pymupdf4llm_partitioning,
        "partition_pdf_pymupdf4llm",
        lambda *args, **kwargs: [text, *fragmented],
    )
    monkeypatch.setattr(
        pdf_partitioning,
        "partition_pdf_adaptive",
        lambda *args, **kwargs: [text, coherent],
    )

    elements = partition_pdf_ensemble(str(pdf_path), ["eng"])
    images = [element for element in elements if type(element).__name__ == "Image"]

    assert len(images) == 1
    assert images[0].text == "Complete technical flowchart"


def test_detect_page_language():
    assert _detect_page_language("این یک متن نمونه به زبان فارسی است.") == "persian"
    assert (
        _detect_page_language("This is a sample text in English language.") == "english"
    )
    assert _detect_page_language("") == "unknown"


def test_spatial_toc_survives_broken_heading_glyphs():
    class Rect:
        width = 600
        height = 800

    class Page:
        rect = Rect()

        def get_text(self, mode, sort=True):
            assert mode == "words"
            words = []
            for index, page_number in enumerate((4, 7, 10, 14), start=1):
                y = 100 + index * 40
                words.append((500, y, 515, y + 12, f"{index}."))
                words.append((70, y, 90, y + 12, str(page_number)))
            return words

    assert _looks_like_spatial_toc(Page())


def test_open_pdf_safe_empty_pdf(tmp_path):
    empty_pdf_path = tmp_path / "empty.pdf"
    empty_pdf_path.write_bytes(b"%PDF-1.4\n%EOF\n")

    with pytest.raises(Exception):
        _open_pdf_safe(str(empty_pdf_path))


def test_fix_reversed_latin_parens():
    raw = ")System( سیستم"
    fixed = _fix_reversed_latin_parens(raw)
    assert fixed == "سیستم (System)"


def test_fix_reversed_latin_parens_preserves_multiword_persian_phrase():
    raw = ")PDF( فرمت سند قابل حمل"

    assert _fix_reversed_latin_parens(raw) == "فرمت سند قابل حمل (PDF)"


def test_bbox_intersection_ratio():
    small_box = (10, 10, 50, 50)  # area = 1600
    large_box = (0, 0, 100, 100)  # area = 10000
    # Overlap area is 1600. Relative to small_box min_area (1600), ratio is 1.0
    ratio = _bbox_intersection_ratio(small_box, large_box)
    assert ratio == 1.0


def test_docling_repairs_structure_without_replacing_healthy_text():
    healthy = NarrativeText(
        "This is the correctly ordered and readable page content.",
        metadata=ElementMetadata(page_number=1),
    )
    weaker = NarrativeText(
        "Thispagecontenthaslostallimportantwordboundariesandisnotreliable",
        metadata=ElementMetadata(page_number=1),
    )
    table = Table(
        "Name | Value\nAlpha | 10",
        metadata=ElementMetadata(page_number=1),
    )
    image = Image(
        "Complete architecture diagram",
        metadata=ElementMetadata(
            page_number=1,
            image_base64="ZGlhZ3JhbQ==",
            image_mime_type="image/png",
        ),
    )

    merged, text_replaced = _merge_docling_page(
        [healthy],
        [weaker, table, image],
        {"tables": 1, "images": 1},
        minimum_page_quality=0.92,
    )

    assert not text_replaced
    assert merged[0] is healthy
    assert {type(element).__name__ for element in merged} == {
        "NarrativeText",
        "Table",
        "Image",
    }


def test_docling_repairs_material_partial_loss_not_minor_image_variance():
    pages = _structure_repair_pages(
        {
            "missing_pages": {
                1: ["tables_partially_preserved:1/2"],
                2: ["images_partially_preserved:1/2"],
                3: ["images_partially_preserved:1/3"],
            }
        }
    )

    assert pages == {1, 3}


def test_quality_gate_keeps_high_quality_best_effort_document(monkeypatch):
    from src.rag.ingestion import pdf_ensemble

    monkeypatch.setitem(pdf_ensemble.appConfig, "pdf_structure_gate_mode", "warn")
    _check_quality_gate(
        {
            "score": 0.98,
            "coverage": 1.0,
            "bad_pages": [2],
        },
        {
            "score": 0.5,
            "missing_pages": {2: ["figure_or_image_not_preserved"]},
        },
        navigation_pages=set(),
        context="test",
    )


def test_quality_gate_rejects_material_structure_loss(monkeypatch):
    from src.rag.ingestion import pdf_ensemble

    monkeypatch.setitem(pdf_ensemble.appConfig, "pdf_structure_gate_mode", "reject")
    monkeypatch.setitem(pdf_ensemble.appConfig, "pdf_min_structure_quality", 0.75)
    with pytest.raises(ValueError, match="failed structure quality gate"):
        _check_quality_gate(
            {"score": 0.98, "coverage": 1.0, "bad_pages": []},
            {
                "score": 0.5,
                "missing_pages": {2: ["figure_or_image_not_preserved"]},
            },
            navigation_pages=set(),
            context="test",
        )


def test_healthy_document_does_not_run_docling_for_one_weak_page(
    tmp_path,
    monkeypatch,
):
    fitz = pytest.importorskip("fitz")
    from src.rag.ingestion import (
        pdf_ensemble,
        pdf_partitioning,
        pymupdf4llm_partitioning,
    )

    pdf_path = tmp_path / "mostly-healthy.pdf"
    document = fitz.open()
    document.new_page()
    document.new_page()
    document.save(pdf_path)
    document.close()

    healthy = NarrativeText(
        (
            "This is a long, readable technical explanation with normal word "
            "boundaries and enough content to dominate document-level quality. "
        )
        * 8,
        metadata=ElementMetadata(page_number=1),
    )
    weak = NarrativeText(
        "�",
        metadata=ElementMetadata(page_number=2),
    )
    monkeypatch.setattr(
        pymupdf4llm_partitioning,
        "partition_pdf_pymupdf4llm",
        lambda *args, **kwargs: [healthy, weak],
    )
    monkeypatch.setattr(
        pdf_partitioning,
        "partition_pdf_adaptive",
        lambda *args, **kwargs: [weak],
    )
    monkeypatch.setattr(
        pdf_ensemble,
        "_partition_with_docling",
        lambda *args, **kwargs: pytest.fail(
            "Docling should not run for a healthy document-level score"
        ),
    )

    elements = partition_pdf_ensemble(str(pdf_path), ["eng"])

    assert healthy in elements
