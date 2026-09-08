import re

import pytest
from unstructured.documents.elements import (
    ElementMetadata,
    Image,
    NarrativeText,
    Table,
    Title,
)

from src.config.index import appConfig
from src.rag.ingestion.chunk_postprocessing import finalize_chunks, merge_tiny_chunks
from src.rag.ingestion.chunking import (
    _SENTENCE_BOUNDARY,
    _build_parent_chunks,
    _choose_semantic_end,
    _get_sentence_overlap,
    chunk_elements_advanced,
    count_tokens,
    split_table_by_rows,
    split_text_with_spans,
)
from src.rag.ingestion.parent_child import (
    join_with_declared_overlap,
    join_without_exact_overlap,
)
from src.rag.ingestion.utils import separate_content_types

pytestmark = pytest.mark.unit


class RegexTokenizer:
    def __call__(
        self,
        text,
        add_special_tokens=False,
        return_offsets_mapping=False,
        truncation=False,
    ):
        matches = list(re.finditer(r"\S+", text))
        result = {"input_ids": list(range(len(matches)))}
        if return_offsets_mapping:
            result["offset_mapping"] = [
                (match.start(), match.end()) for match in matches
            ]
        return result


class CharacterTokenizer:
    """Expose separator overhead that per-element token sums do not include."""

    def __call__(
        self,
        text,
        add_special_tokens=False,
        return_offsets_mapping=False,
        truncation=False,
    ):
        offsets = [(index, index + 1) for index in range(len(text))]
        result = {"input_ids": list(range(len(offsets)))}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


class SubwordTokenizer:
    """Small fast-tokenizer stand-in whose offsets can land inside words."""

    def __call__(
        self,
        text,
        add_special_tokens=False,
        return_offsets_mapping=False,
        truncation=False,
    ):
        offsets = []
        for match in re.finditer(r"\S+", text):
            for start in range(match.start(), match.end(), 3):
                offsets.append((start, min(match.end(), start + 3)))
        result = {"input_ids": list(range(len(offsets)))}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


def test_sentence_boundary_supports_persian_and_unicode_terminators():
    text = "جمله اول. جمله دوم؟ «جمله سوم!» CJK。 Full width！ بعد"

    boundaries = [match.group(0) for match in _SENTENCE_BOUNDARY.finditer(text)]

    assert boundaries == [".", "؟", "!»", "。", "！"]


def test_sentence_boundary_ignores_decimal_tokens_domains_and_semicolons():
    text = "نسخه 3.14 و example.com؛ هنوز ادامه دارد. جمله بعد"

    boundaries = list(_SENTENCE_BOUNDARY.finditer(text))

    assert len(boundaries) == 1
    assert boundaries[0].group(0) == "."


def test_sentence_boundary_handles_windows_and_unicode_paragraph_breaks():
    text = "بند اول\r\n  \r\nبند دوم\u2029بند سوم"

    boundaries = [match.group(0) for match in _SENTENCE_BOUNDARY.finditer(text)]

    assert boundaries == ["\r\n  \r\n", "\u2029"]


def test_semantic_end_does_not_treat_truncated_dotted_token_as_sentence_end():
    text = "A complete sentence. dotted.identifier continues"
    valid_end = text.index(".") + 1
    artificial_end = text.index(".", valid_end) + 1

    assert _choose_semantic_end(text, 0, artificial_end, 1) == valid_end


def test_subword_overlap_is_word_safe_budgeted_and_losslessly_reconstructable():
    tokenizer = SubwordTokenizer()
    text = " ".join(f"architecturalcomponent{index:02d}" for index in range(30))

    windows = split_text_with_spans(
        tokenizer,
        text,
        max_tokens=24,
        overlap_tokens=6,
    )

    assert len(windows) > 2
    assert all(count_tokens(tokenizer, window.text) <= 24 for window in windows)
    assert all(
        window.start_char == 0
        or not (
            text[window.start_char - 1].isalnum()
            and text[window.start_char].isalnum()
        )
        for window in windows
    )
    rebuilt = ""
    for window in windows:
        rebuilt = join_with_declared_overlap(
            rebuilt,
            window.text,
            window.overlap_prefix,
        )
    assert " ".join(rebuilt.split()) == text


def test_sentence_overlap_falls_back_to_word_safe_suffix_without_punctuation():
    tokenizer = SubwordTokenizer()
    text = "Internationalization tokenization remains deterministic and reliable"

    overlap = _get_sentence_overlap(text, 8, tokenizer)

    assert overlap
    assert text.endswith(overlap)
    assert count_tokens(tokenizer, overlap) <= 8
    start = text.index(overlap)
    assert start == 0 or not text[start - 1].isalnum()


def test_chunking_preserves_pages_tables_and_token_limit():
    elements = [
        Title(
            "عنوان گزارش",
            metadata=ElementMetadata(page_number=1),
        ),
        NarrativeText(
            " ".join(f"واژه{i}" for i in range(28)),
            metadata=ElementMetadata(page_number=1),
        ),
        Table(
            "نام | مقدار\nالف | ۱۲۳",
            metadata=ElementMetadata(
                page_number=1,
                text_as_html="<table><tr><td>الف</td><td>۱۲۳</td></tr></table>",
            ),
        ),
        NarrativeText(
            "متن صفحه دوم باید در چانک جداگانه باقی بماند",
            metadata=ElementMetadata(page_number=2),
        ),
    ]

    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=12,
        overlap_tokens=2,
    )

    assert metrics["max_tokens"] <= 12
    assert metrics["content_types"]["table"] == 1
    assert any(
        any(
            type(original).__name__ == "Table"
            for original in chunk.metadata.orig_elements
        )
        for chunk in chunks
    )
    assert all(
        len(
            {
                getattr(original.metadata, "page_number", None)
                for original in chunk.metadata.orig_elements
            }
        )
        <= 1
        for chunk in chunks
    )


def test_packed_separator_overhead_never_exceeds_hard_token_limit():
    elements = [
        NarrativeText(
            "الف ب",
            metadata=ElementMetadata(page_number=1),
        ),
        NarrativeText(
            "پ ت",
            metadata=ElementMetadata(page_number=1),
        ),
    ]

    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=CharacterTokenizer(),
        max_tokens=8,
        overlap_tokens=1,
    )

    assert metrics["max_tokens"] <= 8
    assert all(len(chunk.text) <= 8 for chunk in chunks)


def test_long_table_does_not_repeat_full_html_payload_in_every_fragment():
    full_html = "<table>" + ("<tr><td>value</td></tr>" * 40) + "</table>"
    table = Table(
        " ".join(f"cell-{index}" for index in range(50)),
        metadata=ElementMetadata(
            page_number=2,
            text_as_html=full_html,
        ),
    )

    chunks, _ = chunk_elements_advanced(
        [table],
        tokenizer=RegexTokenizer(),
        max_tokens=12,
        overlap_tokens=2,
    )
    table_payloads = [separate_content_types(chunk)["tables"][0] for chunk in chunks]

    assert len(chunks) > 1
    assert full_html not in table_payloads
    assert all(payload and len(payload) < len(full_html) for payload in table_payloads)


def test_image_payload_keeps_its_real_mime_type():
    image = Image(
        "Figure 1: retrieval flow",
        metadata=ElementMetadata(
            page_number=2,
            image_base64="YWJj",
            image_mime_type="image/png",
        ),
    )
    chunks, _ = chunk_elements_advanced(
        [image],
        tokenizer=RegexTokenizer(),
        max_tokens=12,
        overlap_tokens=2,
    )

    content = separate_content_types(chunks[0])

    assert set(content["types"]) == {"image", "text"}
    assert content["images"] == ["data:image/png;base64,YWJj"]


def test_caption_below_image_is_kept_on_image_chunk_not_next_section():
    from src.rag.ingestion.element_context import normalize_elements_context

    section_meta = ElementMetadata(page_number=10)
    section_meta.heading_level = 1
    caption_meta = ElementMetadata(page_number=10)
    caption_meta.heading_level = 2
    elements = normalize_elements_context(
        [
            Title(
                "6.1 Case Study: VR-Based Soft Skills Training",
                metadata=section_meta,
            ),
            Image(
                "Embedded chart",
                metadata=ElementMetadata(
                    page_number=10,
                    image_base64="YWJj",
                    image_mime_type="image/png",
                ),
            ),
            Title(
                "Figure 6. Time to complete training",
                metadata=caption_meta,
            ),
            NarrativeText(
                "The next section starts with independent narrative content.",
                metadata=ElementMetadata(page_number=10),
            ),
        ],
        "case-study.pdf",
    )

    chunks, _ = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=30,
        overlap_tokens=4,
    )
    image_chunks = [
        chunk for chunk in chunks if chunk.metadata.category_depth == 4
    ]

    assert len(image_chunks) == 1
    image_content = separate_content_types(image_chunks[0])
    assert image_content["captions"] == ["Figure 6. Time to complete training"]
    assert image_chunks[0].metadata.section_path == (
        "6.1 Case Study: VR-Based Soft Skills Training"
    )
    non_image_text = "\n".join(
        chunk.text for chunk in chunks if chunk.metadata.category_depth != 4
    )
    assert "Figure 6. Time to complete training" not in non_image_text


def test_long_image_ocr_text_does_not_duplicate_the_image_payload():
    image = Image(
        " ".join(f"diagram-label-{index}" for index in range(80)),
        metadata=ElementMetadata(
            page_number=10,
            image_base64="YWJj",
            image_mime_type="image/png",
        ),
    )

    chunks, metrics = chunk_elements_advanced(
        [image],
        tokenizer=RegexTokenizer(),
        max_tokens=20,
        overlap_tokens=4,
    )

    assert len(chunks) == 1
    assert metrics["max_tokens"] <= 20
    assert separate_content_types(chunks[0])["images"] == ["data:image/png;base64,YWJj"]


def test_distinct_images_with_the_same_generic_caption_are_preserved():
    images = [
        Image(
            "Document figure on page 3",
            metadata=ElementMetadata(
                page_number=3,
                image_base64=payload,
                image_mime_type="image/png",
            ),
        )
        for payload in ("aW1hZ2UtMQ==", "aW1hZ2UtMg==")
    ]

    chunks, _ = chunk_elements_advanced(
        images,
        tokenizer=RegexTokenizer(),
        max_tokens=20,
        overlap_tokens=2,
    )

    assert len(chunks) == 2
    assert {separate_content_types(chunk)["images"][0] for chunk in chunks} == {
        "data:image/png;base64,aW1hZ2UtMQ==",
        "data:image/png;base64,aW1hZ2UtMg==",
    }


def test_english_prose_with_from_and_class_is_not_misclassified_as_code():
    elements = [
        NarrativeText(
            "This class of methods learns from documents and user feedback.",
            metadata=ElementMetadata(page_number=1),
        )
    ]

    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=30,
        overlap_tokens=2,
    )

    assert len(chunks) == 1
    assert chunks[0].metadata.category_depth == 0
    assert metrics["content_types"] == {"text": 1}


def test_code_listing_title_is_attached_and_contained_fragment_is_removed():
    elements = [
        Title(
            "Listing 6.4: Smart RAG Custom Query Implementation",
            metadata=ElementMetadata(page_number=19),
        ),
        NarrativeText(
            "def custom_query(self, query_str):\n"
            "    fixed_nodes = self.reranker.postprocess_nodes("
            "fused_nodes, query_str=query_str)\n"
            "    return fixed_nodes",
            metadata=ElementMetadata(page_number=19),
        ),
        NarrativeText(
            "fixed_nodes = self.reranker.postprocess_nodes("
            "fused_nodes, query_str=query_str)",
            metadata=ElementMetadata(page_number=19),
        ),
    ]

    chunks, _ = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=80,
        overlap_tokens=4,
    )

    assert len(chunks) == 1
    assert chunks[0].text.startswith("Listing 6.4")
    assert "fixed_nodes" in chunks[0].text
    assert chunks[0].metadata.category_depth == 5


def test_code_ocr_artifacts_and_stuck_line_numbers_are_cleaned():
    elements = [
        NarrativeText(
            "``` fixed_nodes=self.reranker.postprocess_nodes("
            "fused_nodes, query_str=query_str) ```",
            metadata=ElementMetadata(page_number=19),
        ),
        NarrativeText(
            "34\n35#4.NeuralReranking\n"
            "36=self.reranker.postprocess_nodes(fused_nodes,",
            metadata=ElementMetadata(page_number=19),
        ),
        NarrativeText(
            "_�→_ query_str=query_str)",
            metadata=ElementMetadata(page_number=19),
        ),
        NarrativeText(
            "37fixed_nodes=fixed_nodes[:3]",
            metadata=ElementMetadata(page_number=19),
        ),
    ]

    chunks, _ = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=80,
        overlap_tokens=4,
    )
    joined = "\n".join(chunk.text for chunk in chunks)

    assert "�" not in joined
    assert "→" not in joined
    assert "\n36=" not in joined
    assert "37fixed_nodes" not in joined


def test_table_chunking_never_detaches_identifier_from_its_row_marker():
    tokenizer = RegexTokenizer()
    table_text = "\n".join(
        [
            "[TABLE: arbitrary]",
            *[
                f"[ROW {row}] key: ITEM-{row}; initial: {row * 10}; "
                f"final: {row * 10 + 5}; status: active"
                for row in range(2, 18)
            ],
        ]
    )

    pieces = split_table_by_rows(tokenizer, table_text, max_tokens=38)
    target = next(piece for piece in pieces if "ITEM-12" in piece)

    assert "[ROW 12]" in target
    assert "initial: 120" in target
    assert "final: 125" in target
    assert all(count_tokens(tokenizer, piece) <= 38 for piece in pieces)


def test_code_context_used_in_embedding_and_text_remains_clean():
    from src.rag.ingestion.chunking import build_embedding_text
    from src.rag.ingestion.code_chunking import chunk_python_code

    code = """
import numpy as np

@app.route("/calculate")
class PaymentCalculator:
    def calculate(self):
        return np.mean([1, 2, 3])
"""
    segments = chunk_python_code(
        code, max_tokens=100, count_tokens_fn=lambda t: len(t.split())
    )
    assert len(segments) >= 1
    seg = segments[0]

    # Verify AST features extracted
    assert "import numpy as np" in seg.imports
    assert seg.code_context is not None
    assert "[FILE CONTEXT]" in seg.code_context
    assert (
        "Symbol:\nPaymentCalculator" in seg.code_context
        or "Symbol:\nPaymentCalculator.calculate" in seg.code_context
    )

    # Fake chunk object with metadata
    class DummyMetadata:
        pass

    class DummyChunk:
        def __init__(self, text, code_context):
            self.text = text
            self.metadata = DummyMetadata()
            self.metadata.code_context = code_context

    chunk = DummyChunk(seg.code, seg.code_context)
    embedding_text = build_embedding_text(chunk)

    # Clean text for LLM generation
    assert "import numpy" not in chunk.text
    # Enriched text for vector index
    assert embedding_text.startswith(seg.code_context.strip())
    assert chunk.text in embedding_text


def test_section_metadata_integrity_and_titles():
    elements = [
        Title("Chapter 1: Intro", metadata=ElementMetadata(page_number=1)),
        NarrativeText(
            "Content for chapter one paragraph.",
            metadata=ElementMetadata(page_number=1),
        ),
        Title("Chapter 2: Conclusion", metadata=ElementMetadata(page_number=2)),
        NarrativeText(
            "Content for chapter two paragraph.",
            metadata=ElementMetadata(page_number=2),
        ),
    ]

    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=20,
        overlap_tokens=2,
    )

    ch1_chunk = next(c for c in chunks if "chapter one" in c.text)
    ch2_chunk = next(c for c in chunks if "chapter two" in c.text)

    # Verify Chapter 1 chunk gets Chapter 1 section metadata, NOT Chapter 2
    assert ch1_chunk.metadata.section_id == "sec-1"
    assert ch1_chunk.metadata.section_title == "Chapter 1: Intro"

    assert ch2_chunk.metadata.section_id == "sec-2"
    assert ch2_chunk.metadata.section_title == "Chapter 2: Conclusion"


def test_consecutive_headings_are_attached_to_following_body():
    elements = [
        Title("فصل سوم", metadata=ElementMetadata(page_number=4)),
        Title("مزایای استفاده از RAG", metadata=ElementMetadata(page_number=4)),
        NarrativeText(
            "بازیابی اطلاعات مرتبط باعث کاهش خطا و افزایش قابلیت استناد می‌شود.",
            metadata=ElementMetadata(page_number=4),
        ),
    ]

    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=50,
        overlap_tokens=4,
    )

    assert len(chunks) == 1
    assert chunks[0].text.startswith("فصل سوم\n\nمزایای استفاده از RAG")
    assert "بازیابی اطلاعات مرتبط" in chunks[0].text
    assert chunks[0].metadata.section_title == "مزایای استفاده از RAG"
    assert chunks[0].metadata.category_depth == 0
    assert metrics["tiny_chunks_merged"] == 0


def _postprocess_child(
    text,
    *,
    page=1,
    section="section-a",
    depth=0,
    path=None,
    heading=False,
):
    original_type = Title if heading else NarrativeText
    original = original_type(text, metadata=ElementMetadata(page_number=page))
    if heading:
        original.metadata.heading_level = 2
    metadata = ElementMetadata(page_number=page, category_depth=depth)
    metadata.section_id = section
    metadata.section_title = "بخش آزمایشی"
    metadata.section_path = path or section
    metadata.orig_elements = [original]
    return type("ChildChunk", (), {"text": text, "metadata": metadata})()


def test_tiny_postprocessing_merges_same_context_and_removes_exact_overlap():
    chunks = [
        _postprocess_child("مقدمه مشترک درباره سامانه بازیابی اطلاعات"),
        _postprocess_child("بازیابی اطلاعات و نتیجه نهایی"),
    ]
    chunks[1].metadata.overlap_prefix_text = "بازیابی اطلاعات"
    chunks[1].metadata.overlap_prefix_tokens = 2

    merged, merge_count = merge_tiny_chunks(
        chunks,
        tokenizer=RegexTokenizer(),
        min_tokens=8,
        max_tokens=20,
        count_tokens=count_tokens,
    )

    assert merge_count == 1
    assert len(merged) == 1
    assert merged[0].text.count("بازیابی اطلاعات") == 1
    assert len(merged[0].metadata.orig_elements) == 2
    assert merged[0].metadata.merged_from_chunk_count == 2


def test_tiny_postprocessing_does_not_guess_overlap_from_repeated_prose():
    chunks = [
        _postprocess_child("هشدار ایمنی باید دوباره تکرار شود"),
        _postprocess_child("دوباره تکرار شود تا همه آن را ببینند"),
    ]

    merged, merge_count = merge_tiny_chunks(
        chunks,
        tokenizer=RegexTokenizer(),
        min_tokens=8,
        max_tokens=24,
        count_tokens=count_tokens,
    )

    assert merge_count == 1
    assert merged[0].text.count("دوباره تکرار شود") == 2


def test_overlap_join_never_removes_a_suffix_inside_a_larger_token():
    assert join_without_exact_overlap("database", "base result") == (
        "database\n\nbase result"
    )
    assert join_without_exact_overlap("alpha beta", "beta gamma") == (
        "alpha beta\n\ngamma"
    )


def test_tiny_postprocessing_respects_page_section_and_atomic_boundaries():
    chunks = [
        _postprocess_child("عبارت کوتاه", page=1, section="section-a"),
        _postprocess_child("متن کامل صفحه بعد برای حفظ مرز منبع", page=2),
        _postprocess_child("این عبارت مستقل است.", page=2, section="section-b"),
        _postprocess_child(
            "[TABLE] مقدار مهم",
            page=2,
            section="section-b",
            depth=3,
        ),
    ]

    merged, merge_count = merge_tiny_chunks(
        chunks,
        tokenizer=RegexTokenizer(),
        min_tokens=8,
        max_tokens=30,
        count_tokens=count_tokens,
    )

    assert merge_count == 0
    assert [chunk.text for chunk in merged] == [chunk.text for chunk in chunks]


def test_heading_led_tiny_chunk_can_cross_into_following_subsection():
    chunks = [
        _postprocess_child(
            "ساختار کلی RAG",
            section="parent-section",
            path="RAG > ساختار کلی RAG",
            heading=True,
        ),
        _postprocess_child(
            "بخش بازیابی اطلاعات مرتبط را از پایگاه دانش پیدا می‌کند.",
            section="child-section",
            path="RAG > ساختار کلی RAG > بازیابی",
        ),
    ]

    merged, merge_count = merge_tiny_chunks(
        chunks,
        tokenizer=RegexTokenizer(),
        min_tokens=8,
        max_tokens=24,
        count_tokens=count_tokens,
    )

    assert merge_count == 1
    assert len(merged) == 1
    assert merged[0].text.startswith("ساختار کلی RAG")
    assert merged[0].metadata.section_id == "child-section"


def test_tiny_heading_prefix_can_attach_to_following_atomic_chunk():
    chunks = [
        _postprocess_child(
            "مؤلفه‌های سمت سرور",
            section="parent-section",
            heading=True,
        ),
        _postprocess_child(
            "Document figure with server primitives",
            section="child-section",
            depth=4,
        ),
    ]

    merged, merge_count = merge_tiny_chunks(
        chunks,
        tokenizer=RegexTokenizer(),
        min_tokens=8,
        max_tokens=20,
        count_tokens=count_tokens,
    )

    assert merge_count == 1
    assert len(merged) == 1
    assert merged[0].text.startswith("مؤلفه‌های سمت سرور")
    assert merged[0].metadata.category_depth == 4
    assert merged[0].metadata.section_id == "child-section"


def test_atomic_chunk_can_absorb_its_tiny_same_section_description():
    chunks = [
        _postprocess_child(
            "Document figure with prompt primitives",
            section="prompt-section",
            depth=4,
        ),
        _postprocess_child(
            "این تصویر اجزای اصلی prompt را توضیح می‌دهد.",
            section="prompt-section",
        ),
    ]

    merged, merge_count = merge_tiny_chunks(
        chunks,
        tokenizer=RegexTokenizer(),
        min_tokens=10,
        max_tokens=24,
        count_tokens=count_tokens,
    )

    assert merge_count == 1
    assert len(merged) == 1
    assert "اجزای اصلی prompt" in merged[0].text
    assert merged[0].metadata.category_depth == 4


def test_tiny_merge_does_not_inflate_duplicate_ratio():
    chunks = [
        _postprocess_child("عنوان کوتاه", heading=True),
        _postprocess_child("این بدنه توضیح کامل و مرتبطی برای عنوان ارائه می‌کند."),
    ]

    finalized, metrics = finalize_chunks(
        chunks,
        tokenizer=RegexTokenizer(),
        raw_pieces_created=2,
        type_counts={},
        count_tokens=count_tokens,
        build_parent_chunks=lambda *_args, **_kwargs: [],
        parent_enabled=False,
        parent_max_tokens=100,
        child_max_tokens=24,
        min_chunk_tokens=8,
    )

    assert len(finalized) == 1
    assert metrics["tiny_chunks_merged"] == 1
    assert metrics["duplicate_ratio"] == 0.0


def test_parent_chunk_section_boundaries():
    children = [
        _postprocess_child("Child A in section 1.", section="sec-1", page=1),
        _postprocess_child("Child B in section 1.", section="sec-1", page=1),
        _postprocess_child("Child C in section 2.", section="sec-2", page=2),
        _postprocess_child("Child D in section 2.", section="sec-2", page=2),
    ]

    parents = _build_parent_chunks(
        children,
        tokenizer=RegexTokenizer(),
        parent_max_tokens=30,
        parent_max_children=5,
    )

    assert len(parents) == 2
    p1, p2 = parents
    assert p1.metadata.section_id == "sec-1"
    assert p2.metadata.section_id == "sec-2"
    assert "section 1" in p1.text.lower()
    assert "section 1" not in p2.text.lower()
    assert p1.metadata.child_count == 2
    assert p2.metadata.child_count == 2
    assert {child.metadata.parent_chunk_id for child in children[:2]} == {p1.id}
    assert {child.metadata.parent_chunk_id for child in children[2:]} == {p2.id}


def test_metrics_calculation_includes_new_ratios():
    elements = [
        Title("Test Section Title", metadata=ElementMetadata(page_number=1)),
        NarrativeText("Short text sentence.", metadata=ElementMetadata(page_number=1)),
    ]

    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=50,
        overlap_tokens=2,
    )

    assert "duplicate_ratio" in metrics
    assert "tiny_chunk_ratio" in metrics
    assert "orphan_chunk_ratio" in metrics
    assert "contextless_chunk_ratio" in metrics
    assert "avg_sentence_count" in metrics
    assert "overlap_chunk_ratio" in metrics
    assert "average_overlap_tokens" in metrics
    assert "max_overlap_tokens" in metrics
    assert metrics["duplicate_ratio"] >= 0.0
    assert metrics["orphan_chunk_ratio"] >= 0.0
    assert metrics["contextless_chunk_ratio"] == 0.0


def test_capacity_flush_carries_sentence_overlap_within_page_and_section():
    elements = [
        Title("راهنمای معماری", metadata=ElementMetadata(page_number=1)),
        NarrativeText(
            "جمله اول درباره بازیابی اطلاعات توضیح کافی ارائه می‌کند.",
            metadata=ElementMetadata(page_number=1),
        ),
        NarrativeText(
            "جمله دوم مرز معنایی مهم بین دو بخش متن است.",
            metadata=ElementMetadata(page_number=1),
        ),
        NarrativeText(
            "جمله سوم باید همراه با زمینه قبلی قابل فهم باقی بماند.",
            metadata=ElementMetadata(page_number=1),
        ),
    ]

    chunks, _ = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=22,
        overlap_tokens=8,
    )

    assert len(chunks) >= 2
    assert "مرز معنایی مهم بین دو بخش متن است" in chunks[0].text
    assert "مرز معنایی مهم بین دو بخش متن است" in chunks[1].text
    assert all(count_tokens(RegexTokenizer(), chunk.text) <= 22 for chunk in chunks)


def test_capacity_flush_carries_overlap_without_sentence_punctuation(monkeypatch):
    monkeypatch.setitem(appConfig, "parent_chunk_enabled", False)
    monkeypatch.setitem(appConfig, "chunk_min_tokens", 1)
    elements = [
        NarrativeText(
            " ".join(f"part{part}_word{word}" for word in range(7)),
            metadata=ElementMetadata(page_number=1),
        )
        for part in range(3)
    ]

    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=10,
        overlap_tokens=3,
    )

    assert len(chunks) == 3
    for previous, current in zip(chunks, chunks[1:]):
        overlap = current.metadata.overlap_prefix_text
        assert overlap
        assert previous.text.endswith(overlap)
        assert current.text.startswith(overlap)
        assert current.metadata.overlap_prefix_tokens <= 3
    assert metrics["overlap_chunks"] == 2
    assert metrics["max_overlap_tokens"] <= 3
    assert metrics["overlap_chunk_ratio"] == pytest.approx(2 / 3, abs=0.0001)


def test_same_page_explicit_section_transition_flushes_without_overlap(monkeypatch):
    monkeypatch.setitem(appConfig, "parent_chunk_enabled", False)
    monkeypatch.setitem(appConfig, "chunk_min_tokens", 1)
    first_metadata = ElementMetadata(page_number=1)
    first_metadata.section_id = "section-a"
    first_metadata.section_title = "A"
    first_metadata.section_path = "A"
    second_metadata = ElementMetadata(page_number=1)
    second_metadata.section_id = "section-b"
    second_metadata.section_title = "B"
    second_metadata.section_path = "B"

    chunks, _ = chunk_elements_advanced(
        [
            NarrativeText("alpha section remains independent", metadata=first_metadata),
            NarrativeText("beta section begins independently", metadata=second_metadata),
        ],
        tokenizer=RegexTokenizer(),
        max_tokens=20,
        overlap_tokens=4,
    )

    assert len(chunks) == 2
    assert [chunk.metadata.section_id for chunk in chunks] == [
        "section-a",
        "section-b",
    ]
    assert not chunks[1].metadata.overlap_prefix_text


def test_overlap_never_crosses_page_or_section_boundary():
    elements = [
        Title("بخش اول", metadata=ElementMetadata(page_number=1)),
        NarrativeText(
            "زمینه محرمانه بخش اول نباید به بخش بعد منتقل شود.",
            metadata=ElementMetadata(page_number=1),
        ),
        Title("بخش دوم", metadata=ElementMetadata(page_number=2)),
        NarrativeText(
            "این متن مستقل متعلق به بخش دوم سند است.",
            metadata=ElementMetadata(page_number=2),
        ),
    ]

    chunks, _ = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=14,
        overlap_tokens=6,
    )

    second = next(chunk for chunk in chunks if "بخش دوم" in chunk.text)
    assert "زمینه محرمانه" not in second.text


def _semantic_page_metadata(page: int, section: str = "continuous-section"):
    metadata = ElementMetadata(page_number=page)
    metadata.section_id = section
    metadata.section_title = "بحث پیوسته"
    metadata.section_path = "بحث پیوسته"
    return metadata


def test_embedding_similarity_keeps_continuous_narrative_across_pages(monkeypatch):
    monkeypatch.setitem(appConfig, "semantic_boundary_enabled", True)
    monkeypatch.setitem(appConfig, "semantic_boundary_min_chars", 8)
    monkeypatch.setitem(appConfig, "chunk_min_tokens", 1)
    monkeypatch.setitem(appConfig, "parent_chunk_enabled", False)
    elements = [
        NarrativeText(
            "معماری بازیابی اطلاعات از چند مرحله مرتبط تشکیل شده است",
            metadata=_semantic_page_metadata(1),
        ),
        NarrativeText(
            "ادامه همین معماری نحوه رتبه بندی نتایج را توضیح می دهد",
            metadata=_semantic_page_metadata(2),
        ),
    ]

    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=40,
        overlap_tokens=6,
        embed_fn=lambda _texts: [[1.0, 0.0], [0.95, 0.05]],
    )

    assert len(chunks) == 1
    assert chunks[0].metadata.source_pages == [1, 2]
    assert chunks[0].metadata.page_number == 1
    assert chunks[0].metadata.page_end == 2
    assert metrics["semantic_page_continuations"] == 1
    assert metrics["semantic_units_embedded"] == 2


def test_embedding_topic_shift_keeps_page_boundary_hard(monkeypatch):
    monkeypatch.setitem(appConfig, "semantic_boundary_enabled", True)
    monkeypatch.setitem(appConfig, "semantic_boundary_min_chars", 8)
    monkeypatch.setitem(appConfig, "chunk_min_tokens", 1)
    monkeypatch.setitem(appConfig, "parent_chunk_enabled", False)
    elements = [
        NarrativeText(
            "معماری بازیابی اطلاعات و رتبه بندی نتایج تشریح می شود",
            metadata=_semantic_page_metadata(1),
        ),
        NarrativeText(
            "گزارش بازار سرمایه و قیمت سهام شرکت ها ارائه شده است",
            metadata=_semantic_page_metadata(2),
        ),
    ]

    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=40,
        overlap_tokens=6,
        embed_fn=lambda _texts: [[1.0, 0.0], [0.0, 1.0]],
    )

    assert len(chunks) == 2
    assert [chunk.metadata.page_number for chunk in chunks] == [1, 2]
    assert metrics["semantic_page_continuations"] == 0
    assert metrics["semantic_boundaries"] == 1
    assert chunks[0].metadata.semantic_segment_id == "semantic-0"
    assert chunks[1].metadata.semantic_segment_id == "semantic-1"
    assert chunks[1].metadata.semantic_boundary_before is True


def test_embedding_topic_shift_flushes_same_page_semantic_chunk(monkeypatch):
    monkeypatch.setitem(appConfig, "semantic_boundary_enabled", True)
    monkeypatch.setitem(appConfig, "semantic_boundary_min_chars", 8)
    monkeypatch.setitem(appConfig, "chunk_min_tokens", 48)
    monkeypatch.setitem(appConfig, "parent_chunk_enabled", False)
    metadata_a = _semantic_page_metadata(1)
    metadata_b = _semantic_page_metadata(1)

    chunks, metrics = chunk_elements_advanced(
        [
            NarrativeText(
                "سامانه بازیابی اطلاعات اسناد مرتبط را پیدا می کند",
                metadata=metadata_a,
            ),
            NarrativeText(
                "صورت های مالی درآمد و هزینه شرکت را گزارش می کنند",
                metadata=metadata_b,
            ),
        ],
        tokenizer=RegexTokenizer(),
        max_tokens=40,
        overlap_tokens=6,
        embed_fn=lambda _texts: [[1.0, 0.0], [0.0, 1.0]],
    )

    assert len(chunks) == 2
    assert metrics["semantic_boundaries"] == 1
    assert chunks[1].metadata.semantic_boundary_before is True


def test_section_path_is_added_to_every_chunk_embedding():
    from src.rag.ingestion.chunking import build_embedding_text
    from src.rag.ingestion.element_context import normalize_elements_context

    elements = normalize_elements_context(
        [
            Title("مؤلفه‌های سمت کلاینت", metadata=ElementMetadata(page_number=4)),
            NarrativeText(
                "Root Primitive دسترسی کنترل شده به منابع را فراهم می‌کند.",
                metadata=ElementMetadata(page_number=4),
            ),
            NarrativeText(
                "Sampling Primitive امکان درخواست تولید از مدل را فراهم می‌کند.",
                metadata=ElementMetadata(page_number=4),
            ),
        ],
        "architecture.pdf",
    )
    chunks, _ = chunk_elements_advanced(
        elements,
        tokenizer=RegexTokenizer(),
        max_tokens=11,
        overlap_tokens=4,
    )

    assert len(chunks) >= 2
    assert all(
        chunk.metadata.section_title == "مؤلفه‌های سمت کلاینت" for chunk in chunks
    )
    assert all(
        build_embedding_text(chunk).startswith("Section: مؤلفه‌های سمت کلاینت")
        for chunk in chunks
    )
