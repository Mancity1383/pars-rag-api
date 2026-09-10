import json
from types import SimpleNamespace

import pytest

from src.config.index import appConfig
from src.rag.ingestion.office_common import (
    MISSING_CELL_MARKER,
    rows_to_table_element,
    serialize_table_rows,
)
from src.rag.ingestion.table_structure import canonicalize_table
from src.rag.retrieval.context_builder import build_context_from_retrieved_chunks
from src.rag.retrieval.grounded_prompt import (
    GroundedAnswerIncompleteError,
    _is_severely_incomplete_procedural_answer,
    build_grounded_messages,
    parse_grounded_response,
    prepare_prompt_and_invoke_llm,
    prepare_prompt_and_invoke_llm_with_citations,
)
from src.rag.retrieval.text_to_sql import CompiledQuery, _render_result
from src.services.llm import openAI

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_table_rows_preserve_boundaries_missing_values_and_duplicate_headers():
    text = serialize_table_rows(
        [
            ["شناسه", "مقدار", "مقدار", ""],
            ["A-17", "", "42", ""],
            ["B-9", "11", "", "فعال"],
        ],
        page_name="داده آزمایشی",
        row_number_start=14,
    )

    lines = text.splitlines()
    assert lines[0] == "[TABLE: داده آزمایشی]"
    assert lines[1].startswith("[ROW 14] ")
    assert lines[2].startswith("[ROW 15] ")
    assert f"مقدار: {MISSING_CELL_MARKER}" in lines[1]
    assert "مقدار [column 3]: 42" in lines[1]
    assert f"Column 4: {MISSING_CELL_MARKER}" in lines[1]
    assert "Column 4: فعال" in lines[2]


def test_table_element_exposes_source_row_range_without_schema_assumptions():
    element = rows_to_table_element(
        [["key", "value"], ["x", ""], ["y", "5"]],
        filename="arbitrary.csv",
        page_number=3,
        page_name="Any Sheet",
        table_id="any:2",
        row_number_start=22,
    )

    assert element is not None
    assert element.metadata.table_row_start == 22
    assert element.metadata.table_row_end == 23
    assert "[ROW 22]" in element.text
    assert "value: [MISSING]" in element.text


def test_merged_headers_are_expanded_without_losing_column_meaning():
    canonical = canonicalize_table(
        """
        <table>
          <tr><th rowspan="2">Model</th><th colspan="2">Metrics</th></tr>
          <tr><th>Accuracy</th><th>Error rate</th></tr>
          <tr><td>M-7</td><td>80%</td><td>20%</td></tr>
        </table>
        """
    )

    assert canonical.headers == [
        "Model",
        "Metrics / Accuracy",
        "Metrics / Error rate",
    ]
    assert canonical.rows == [["M-7", "80%", "20%"]]
    assert "second value" not in canonical.text.casefold()
    assert "third value" not in canonical.text.casefold()


def test_missing_and_duplicate_headers_get_stable_position_aware_names():
    canonical = canonicalize_table(
        "کد | مقدار | مقدار |  |\n--- | --- | --- | --- |\n" "A-1 | 10 | 11 | 12"
    )

    assert canonical.headers == [
        "کد",
        "مقدار",
        "مقدار [column 3]",
        "Column 4",
    ]
    assert canonical.rows == [["A-1", "10", "11", "12"]]


class _FilenameQuery:
    def select(self, _columns):
        return self

    def in_(self, _column, _values):
        return self

    def execute(self):
        return SimpleNamespace(data=[{"id": "doc-generic", "filename": "generic.xlsx"}])


class _FakeDatabase:
    def table(self, name):
        assert name == "project_documents"
        return _FilenameQuery()


def test_context_deduplicates_table_payload_and_aggregates_source_location():
    chunks = [
        {
            "id": "chunk-1",
            "document_id": "doc-generic",
            "page_number": 1,
            "type": ["text", "table"],
            "content": "[ROW 2] key: x; value: 10",
            "original_content": {"tables": ["[ROW 2] key: x; value: 10"]},
        },
        {
            "id": "chunk-2",
            "document_id": "doc-generic",
            "page_number": 1,
            "type": ["text", "table"],
            "content": "[ROW 3] key: y; value: [MISSING]",
            "original_content": {"tables": ["[ROW 3] key: y; value: [MISSING]"]},
        },
    ]

    texts, images, tables, citations = build_context_from_retrieved_chunks(
        chunks,
        database=_FakeDatabase(),
    )

    assert len(texts) == 2
    assert not images
    assert not tables
    assert len(citations) == 1
    assert citations[0]["source_id"] == "S1"
    assert texts[0].startswith(
        "[SOURCE S1] filename=generic.xlsx; page=1; chunk_id=chunk-1"
    )
    assert texts[1].startswith(
        "[SOURCE S1] filename=generic.xlsx; page=1; chunk_id=chunk-2"
    )
    assert citations[0]["chunk_id"] == "chunk-1"
    assert citations[0]["chunk_ids"] == ["chunk-1", "chunk-2"]
    assert citations[0]["content"] == "[ROW 2] key: x; value: 10"
    assert [item["content"] for item in citations[0]["excerpts"]] == [
        "[ROW 2] key: x; value: 10",
        "[ROW 3] key: y; value: [MISSING]",
    ]


def test_parent_context_preserves_child_provenance_and_page_range():
    chunk = {
        "id": "parent-1",
        "document_id": "doc-generic",
        "page_number": 4,
        "type": ["text"],
        "content": "first child\n\nsecond child",
        "_is_parent_context": True,
        "_retrieved_child_id": "child-2",
        "_retrieved_child_ids": ["child-2"],
        "original_content": {
            "is_parent_chunk": True,
            "child_chunk_ids": ["child-1", "child-2"],
            "child_count": 2,
            "page_end": 5,
        },
    }

    texts, _images, _tables, citations = build_context_from_retrieved_chunks(
        [chunk],
        database=_FakeDatabase(),
    )

    assert texts[0].startswith(
        "[SOURCE S1] filename=generic.xlsx; page=4-5; chunk_id=child-2"
    )
    assert citations[0]["chunk_id"] == "child-2"
    assert citations[0]["chunk_ids"] == ["child-1", "child-2"]
    assert citations[0]["parent_chunk_id"] == "parent-1"
    assert citations[0]["page_end"] == 5
    assert citations[0]["excerpts"][0]["content_source"] == "parent_expansion"


def test_cross_page_child_citation_preserves_page_range():
    chunk = {
        "id": "child-cross-page",
        "document_id": "doc-generic",
        "page_number": 7,
        "type": ["text"],
        "content": "discussion continued on the next page",
        "original_content": {
            "page_end": 8,
            "source_pages": [7, 8],
        },
    }

    texts, _images, _tables, citations = build_context_from_retrieved_chunks(
        [chunk],
        database=_FakeDatabase(),
    )

    assert texts[0].startswith(
        "[SOURCE S1] filename=generic.xlsx; page=7-8; " "chunk_id=child-cross-page"
    )
    assert citations[0]["page"] == 7
    assert citations[0]["page_end"] == 8


def test_grounded_prompt_allows_only_deterministic_math_and_partial_answers():
    messages = build_grounded_messages(
        user_query=("برای شناسه X-1 اختلاف مقدار اولیه و مقدار نهایی چیست؟"),
        texts=["[ROW 8] شناسه: X-1; مقدار اولیه: 1420; " "مقدار نهایی: 1500"],
        images=[],
        tables=[],
    )
    rendered_messages = "\n".join(str(message.content) for message in messages)
    assert "--- Document Chunk" not in rendered_messages
    assert "do not expose internal labels" in rendered_messages

    system_prompt = str(messages[0].content).casefold()
    for required_concept in (
        "deterministic",
        "[row n]",
        "missing operand",
        "baseline",
        "source rows",
    ):
        assert required_concept in system_prompt
    assert messages[1].content.endswith("چیست؟")


def test_grounded_response_keeps_only_explicitly_used_citations():
    citations = [
        {
            "source_id": "S1",
            "filename": "first.pdf",
            "page": 2,
            "content": "pressure is 12 bar",
        },
        {
            "source_id": "S2",
            "filename": "second.pdf",
            "page": 9,
            "content": "temperature is 40 C",
        },
    ]

    answer, used = parse_grounded_response(
        "The pressure is 12 bar. <used_sources>S1</used_sources>",
        citations,
    )

    assert answer == "The pressure is 12 bar."
    assert [citation["source_id"] for citation in used] == ["S1"]


def test_relational_attribution_requires_every_provenance_source():
    shared_result = "The combined total is 30."
    citations = [
        {
            "source_id": "S1",
            "content": shared_result,
            "required_source_ids": ["S1", "S2"],
        },
        {
            "source_id": "S2",
            "content": shared_result,
            "required_source_ids": ["S1", "S2"],
        },
    ]

    answer, incomplete = parse_grounded_response(
        f"{shared_result} <used_sources>S1</used_sources>",
        citations,
    )
    _answer, complete = parse_grounded_response(
        f"{shared_result} <used_sources>S1,S2</used_sources>",
        citations,
    )

    assert answer == shared_result
    assert incomplete == []
    assert [citation["source_id"] for citation in complete] == ["S1", "S2"]


def test_grounded_response_fails_closed_when_model_omits_attribution():
    citations = [
        {
            "source_id": "S1",
            "filename": "first.pdf",
            "page": 2,
            "content": "pressure is 12 bar",
        },
        {
            "source_id": "S2",
            "filename": "second.pdf",
            "page": 9,
            "content": "temperature is 40 C",
        },
    ]

    answer, used = parse_grounded_response("The pressure is 12 bar.", citations)

    assert answer == "The pressure is 12 bar."
    assert used == []


def test_grounded_response_fails_closed_on_duplicate_source_ids():
    citations = [
        {"source_id": "S1", "content": "The pressure is 12 bar."},
        {"source_id": "s1", "content": "The pressure is 99 bar."},
    ]

    answer, used = parse_grounded_response(
        "The pressure is 12 bar. <used_sources>S1</used_sources>",
        citations,
    )

    assert answer == "The pressure is 12 bar."
    assert used == []


def test_procedural_completeness_detector_rejects_heading_only_answer():
    texts = ["۱. محاسبه همسایگی\n۲. تعیین نقاط هسته‌ای\n۳. تشکیل خوشه‌ها"]

    assert _is_severely_incomplete_procedural_answer(
        "مراحل اجرای الگوریتم چیست؟",
        "مراحل اجرای الگوریتم",
        texts,
    )
    assert not _is_severely_incomplete_procedural_answer(
        "مراحل اجرای الگوریتم چیست؟",
        "۱. محاسبه همسایگی ۲. تعیین نقاط هسته‌ای ۳. تشکیل خوشه‌ها",
        texts,
    )


def test_grounded_generation_retries_one_heading_only_procedural_answer():
    outputs = iter(
        [
            "مراحل اجرای الگوریتم DBSCAN",
            (
                "۱. محاسبه همسایگی. ۲. تعیین نقاط هسته‌ای. "
                "۳. تشکیل خوشه‌ها. <used_sources>S1</used_sources>"
            ),
        ]
    )
    calls = []

    class LLM:
        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(content=next(outputs))

    context = [
        (
            "[SOURCE S1] filename=ML_explain.pdf; page=105; chunk_id=steps\n"
            "۱. محاسبه همسایگی. ۲. تعیین نقاط هسته‌ای. ۳. تشکیل خوشه‌ها."
        )
    ]
    answer, _used = prepare_prompt_and_invoke_llm_with_citations(
        "مراحل اجرای الگوریتم DBSCAN چیست؟",
        context,
        [],
        [],
        [
            {
                "source_id": "S1",
                "filename": "ML_explain.pdf",
                "page": 105,
                "content": context[0],
            }
        ],
        llm_registry={"chat_llm": LLM()},
        config={
            "llm_multimodal_enabled": False,
            "citation_require_claim_spans": False,
            "citation_nli_enabled": False,
        },
    )

    assert len(calls) == 2
    assert "۱. محاسبه همسایگی" in answer
    assert "۳. تشکیل خوشه‌ها" in answer
    assert "incomplete_draft" in calls[1][-1].content


def test_grounded_generation_retries_missing_claim_attribution_once():
    evidence = "The system pressure is 12 bar."
    claim = "The system pressure is 12 bar."
    outputs = iter(
        [
            claim,
            json.dumps(
                {
                    "answer": claim,
                    "claim_citations": [
                        {
                            "claim": claim,
                            "evidence_spans": [{"source_id": "S1", "quote": evidence}],
                        }
                    ],
                }
            ),
        ]
    )
    calls = []

    class LLM:
        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(content=next(outputs))

    answer, used = prepare_prompt_and_invoke_llm_with_citations(
        "What is the system pressure?",
        [f"[SOURCE S1] filename=system.pdf; page=1; chunk_id=c1\n{evidence}"],
        [],
        [],
        [{"source_id": "S1", "content": evidence, "page": 1}],
        llm_registry={"chat_llm": LLM()},
        config={
            "llm_multimodal_enabled": False,
            "citation_require_claim_spans": True,
            "citation_nli_enabled": False,
        },
    )

    assert answer == claim
    assert len(used) == 1
    assert len(calls) == 2
    assert "draft_without_verified_attribution" in calls[1][-1].content


def test_grounded_generation_infers_verified_span_when_mapping_is_omitted_twice():
    evidence = "The system pressure is 12 bar."
    claim = "The system pressure is 12 bar."
    calls = []

    class LLM:
        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(content=claim)

    answer, used = prepare_prompt_and_invoke_llm_with_citations(
        "What is the system pressure?",
        [f"[SOURCE S1] filename=system.pdf; page=1; chunk_id=c1\n{evidence}"],
        [],
        [],
        [{"source_id": "S1", "content": evidence, "page": 1}],
        llm_registry={"chat_llm": LLM()},
        config={
            "llm_multimodal_enabled": False,
            "citation_require_claim_spans": True,
            "citation_nli_enabled": False,
        },
    )

    assert answer == claim
    assert len(calls) == 2
    assert len(used) == 1
    assert used[0]["claim_spans"][0]["claim"] == claim
    assert used[0]["claim_spans"][0]["quote"] == evidence


def test_grounded_generation_never_returns_an_unverified_factual_draft():
    calls = []

    class LLM:
        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(content="The system pressure is 99 bar.")

    answer, used = prepare_prompt_and_invoke_llm_with_citations(
        "What is the system pressure?",
        [
            "[SOURCE S1] filename=system.pdf; page=1; chunk_id=c1\nThe pressure is 12 bar."
        ],
        [],
        [],
        [{"source_id": "S1", "content": "The pressure is 12 bar.", "page": 1}],
        llm_registry={"chat_llm": LLM()},
        config={
            "llm_multimodal_enabled": False,
            "citation_require_claim_spans": True,
            "citation_nli_enabled": False,
        },
    )

    assert len(calls) == 2
    assert answer.startswith("The generated answer could not be verified")
    assert "99" not in answer
    assert used == []


def test_grounded_generation_fails_instead_of_completing_twice_incomplete_answer():
    class LLM:
        def invoke(self, _messages):
            return SimpleNamespace(content="مراحل اجرای الگوریتم DBSCAN")

    with pytest.raises(GroundedAnswerIncompleteError):
        prepare_prompt_and_invoke_llm_with_citations(
            "مراحل اجرای الگوریتم DBSCAN چیست؟",
            ["۱. محاسبه همسایگی. ۲. تعیین هسته. ۳. تشکیل خوشه."],
            [],
            [],
            [],
            llm_registry={"chat_llm": LLM()},
            config={"llm_multimodal_enabled": False},
        )


def test_grounded_response_rejects_explicit_citation_with_ungrounded_number():
    citations = [
        {
            "source_id": "S1",
            "filename": "first.pdf",
            "page": 2,
            "content": "pressure is 12 bar",
        }
    ]

    answer, used = parse_grounded_response(
        "The pressure is 99 bar. <used_sources>S1</used_sources>",
        citations,
    )

    assert answer == "The pressure is 99 bar."
    assert used == []


def test_grounded_response_verifies_each_claim_and_removes_unused_source():
    citations = [
        {
            "source_id": "S1",
            "content": "pressure is 12 bar",
        },
        {
            "source_id": "S2",
            "content": "temperature is 40 C",
        },
        {
            "source_id": "S3",
            "content": "unrelated maintenance schedule",
        },
    ]

    answer, used = parse_grounded_response(
        (
            "The pressure is 12 bar. The temperature is 40 C. "
            "<used_sources>S1,S2,S3</used_sources>"
        ),
        citations,
    )

    assert answer == "The pressure is 12 bar. The temperature is 40 C."
    assert [citation["source_id"] for citation in used] == ["S1", "S2"]


def test_grounded_response_rejects_all_attribution_if_one_claim_is_unsupported():
    citations = [{"source_id": "S1", "content": "pressure is 12 bar"}]

    _answer, used = parse_grounded_response(
        (
            "The pressure is 12 bar. The temperature is 40 C. "
            "<used_sources>S1</used_sources>"
        ),
        citations,
    )

    assert used == []


@pytest.mark.parametrize(
    ("provider_output", "expected_answer"),
    [
        (
            '{"answer":"The pressure is 12 bar.","used_sources":["S1"]}',
            "The pressure is 12 bar.",
        ),
        (
            "The pressure is 12 bar.\nSources: S1",
            "The pressure is 12 bar.",
        ),
        (
            "The pressure is 12 bar [S1].",
            "The pressure is 12 bar .",
        ),
    ],
)
def test_grounded_response_accepts_model_agnostic_attribution_styles(
    provider_output,
    expected_answer,
):
    citations = [
        {
            "source_id": "S1",
            "filename": "report.pdf",
            "page": 2,
            "content": "pressure is 12 bar",
        }
    ]

    answer, used = parse_grounded_response(provider_output, citations)

    assert answer == expected_answer
    assert [citation["source_id"] for citation in used] == ["S1"]


def test_text_to_sql_planner_prompt_is_schema_grounded_and_domain_agnostic():
    from src.rag.retrieval.llm_text_to_sql_planner import SYSTEM_PROMPT_CONTRACT

    prompt = SYSTEM_PROMPT_CONTRACT.casefold()
    for required_concept in (
        "schema",
        "result grain",
        "distinct",
        "not_applicable",
        "count_distinct",
        "having",
    ):
        assert required_concept in prompt
    assert "record number" not in prompt
    assert "بایگانی" not in prompt


def test_text_to_sql_result_distinguishes_unique_results_from_source_rows():
    compiled = CompiledQuery(
        sql="SELECT 1 FROM spreadsheet_rows",
        binds={},
        select_aliases=["شماره رکورد", "وضعیت"],
        output_labels={},
        requested_limit=100,
        is_aggregate=False,
    )
    content = _render_result(
        "کدام رکوردها بایگانی شده‌اند؟",
        compiled,
        [{"شماره رکورد": "REC-1001", "وضعیت": "بایگانی شده"}],
        [{"document_id": "doc", "matched_rows": 4}],
    )
    assert "تعداد کل ردیف‌های نتیجه: **1**" in content
    assert "ردیف‌های منطبق در داده منبع: **4**" in content


def test_text_to_sql_result_keeps_total_cardinality_when_display_is_truncated():
    compiled = CompiledQuery(
        sql="SELECT 1 FROM spreadsheet_rows",
        binds={},
        select_aliases=["category"],
        output_labels={},
        requested_limit=2,
        is_aggregate=False,
        result_truncated=True,
        total_result_rows=7,
    )
    content = _render_result(
        "list the distinct categories and tell me how many there are",
        compiled,
        [{"category": "A"}, {"category": "B"}],
        [],
    )
    assert "Total result rows: **7**" in content
    assert "Displayed rows: **2**" in content
    assert "The result was truncated" in content


def test_text_only_provider_never_receives_retrieved_image_payload(monkeypatch):
    calls = []

    class TextOnlyLLM:
        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(content="پاسخ مبتنی بر متن تصویر")

    monkeypatch.setitem(openAI, "chat_llm", TextOnlyLLM())
    monkeypatch.setitem(
        appConfig,
        "llm_multimodal_enabled",
        False,
    )

    response = prepare_prompt_and_invoke_llm(
        "این نمودار چه چیزی را نشان می‌دهد؟",
        texts=["[VISUAL] Query → Retriever → Answer"],
        images=["data:image/png;base64,YWJj"],
        tables=[],
        llm_registry=openAI,
        config=appConfig,
    )

    assert response == "پاسخ مبتنی بر متن تصویر"
    assert len(calls) == 1
    assert isinstance(calls[0][1].content, str)
    assert "data:image" not in calls[0][1].content


def test_dense_text_table_canonicalization():
    dense_text = """
    کد کالا    نام کالا    قیمت واحد    موجودی
    P-101      کتاب پایتون   250000       45
    P-102      دفتر یادداشت  85000        120
    P-103      خودکار آبی    15000        500
    """
    canonical = canonicalize_table(dense_text)
    assert canonical.source_format == "dense_text"
    assert canonical.headers == ["کد کالا", "نام کالا", "قیمت واحد", "موجودی"]
    assert len(canonical.rows) == 3
    assert canonical.rows[0] == ["P-101", "کتاب پایتون", "250000", "45"]
