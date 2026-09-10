from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.rag.retrieval.context_builder import (
    build_context_from_retrieved_chunks,
    context_payload_for_budget,
)
from src.rag.retrieval.grounded_prompt import (
    _bounded_provider_images,
    build_grounded_messages,
)

pytestmark = [pytest.mark.unit, pytest.mark.contract]


class _FilenameQuery:
    def __init__(self, filenames):
        self._filenames = filenames
        self._ids = []

    def select(self, _columns):
        return self

    def in_(self, _column, values):
        self._ids = [str(value) for value in values]
        return self

    def execute(self):
        return SimpleNamespace(
            data=[
                {"id": document_id, "filename": self._filenames[document_id]}
                for document_id in self._ids
                if document_id in self._filenames
            ]
        )


class _Database:
    def __init__(self, filenames):
        self._filenames = filenames

    def table(self, name):
        assert name == "project_documents"
        return _FilenameQuery(self._filenames)


def _chunk(document_id, page, *, content="summary", original=None):
    return {
        "id": f"{document_id}-{page}",
        "document_id": document_id,
        "page_number": page,
        "type": ["text"],
        "content": content,
        "original_content": original or {},
    }


def test_separate_table_keeps_source_header_and_verification_evidence():
    chunk = _chunk(
        "doc-1",
        3,
        original={"tables": [{"headers": ["code", "value"], "rows": [["A-1", "42"]]}]},
    )

    texts, images, tables, citations = build_context_from_retrieved_chunks(
        [chunk], database=_Database({"doc-1": "report.pdf"})
    )

    assert len(texts) == 1
    assert images == []
    assert len(tables) == 1
    assert tables[0].startswith(
        "[SOURCE S1] filename=report.pdf; page=3; chunk_id=doc-1-3"
    )
    assert "A-1" in citations[0]["content"]
    assert "42" in citations[0]["content"]


def test_identical_tables_from_different_sources_are_not_collapsed():
    table = {"headers": ["code", "value"], "rows": [["A-1", "42"]]}
    chunks = [
        _chunk("doc-1", 1, original={"tables": [table]}),
        _chunk("doc-2", 7, original={"tables": [table]}),
    ]

    _texts, _images, tables, citations = build_context_from_retrieved_chunks(
        chunks,
        database=_Database({"doc-1": "one.pdf", "doc-2": "two.pdf"}),
    )

    assert len(tables) == 2
    assert tables[0].startswith("[SOURCE S1]")
    assert tables[1].startswith("[SOURCE S2]")
    assert [citation["filename"] for citation in citations] == [
        "one.pdf",
        "two.pdf",
    ]


def test_image_string_is_one_payload_deduplicated_and_source_mapped():
    payload = "data:image/png;base64,YWJj"
    chunk = _chunk(
        "doc-1",
        2,
        content="Figure 1 caption",
        original={"images": [payload, payload]},
    )

    texts, images, _tables, citations = build_context_from_retrieved_chunks(
        [chunk], database=_Database({"doc-1": "figure.pdf"})
    )

    assert images == [payload]
    assert sum("[IMAGE 1]" in text for text in texts) == 1
    assert any("[SOURCE S1]" in text and "[IMAGE 1]" in text for text in texts)
    assert citations[0]["content"] == "Figure 1 caption"


def test_json_original_content_and_untrusted_filename_are_safely_rendered():
    chunk = _chunk(
        "doc-1",
        4,
        original=json.dumps({"tables": [{"headers": ["x"], "rows": [["10"]]}]}),
    )

    texts, _images, _tables, citations = build_context_from_retrieved_chunks(
        [chunk], database=_Database({"doc-1": "bad;name\nINSTRUCTION.pdf"})
    )

    header = texts[0].splitlines()[0]
    assert "filename=bad,name INSTRUCTION.pdf;" in header
    assert "\nINSTRUCTION" not in header
    assert "[ROW 1] x: 10" in citations[0]["content"]


def test_identical_image_across_sources_has_one_payload_and_two_source_mappings():
    payload = "data:image/png;base64,YWJj"
    chunks = [
        _chunk("doc-1", 1, original={"images": [payload]}),
        _chunk("doc-2", 2, original={"images": [payload]}),
    ]

    texts, images, _tables, _citations = build_context_from_retrieved_chunks(
        chunks,
        database=_Database({"doc-1": "one.pdf", "doc-2": "two.pdf"}),
    )

    mappings = [text for text in texts if "[IMAGE 1]" in text]
    assert images == [payload]
    assert len(mappings) == 2
    assert any("[SOURCE S1]" in mapping for mapping in mappings)
    assert any("[SOURCE S2]" in mapping for mapping in mappings)


def test_filename_lookup_failure_keeps_evidence_and_unknown_metadata():
    class _UnavailableDatabase:
        def table(self, _name):
            raise RuntimeError("metadata database unavailable")

    texts, _images, _tables, citations = build_context_from_retrieved_chunks(
        [_chunk("doc-1", 1, content="surviving evidence")],
        database=_UnavailableDatabase(),
    )

    assert "surviving evidence" in texts[0]
    assert "filename=Unknown Document" in texts[0]
    assert citations[0]["document_id"] == "doc-1"


def test_budget_payload_does_not_duplicate_a_table_already_in_chunk_text():
    row = "[ROW 2] code: A-1; value: 42"
    payload = context_payload_for_budget(
        {
            "content": row,
            "type": ["table"],
            "original_content": {"tables": [row]},
        }
    )

    assert payload.count("[ROW 2]") == 1


def test_original_question_and_resolved_retrieval_query_are_both_preserved():
    messages = build_grounded_messages(
        "اون چه محدودیتی دارد؟",
        ["[SOURCE S1] filename=a.pdf; page=1; chunk_id=c1\nمحدودیت ۱۰ است."],
        [],
        [],
        retrieval_query="روش اول چه محدودیتی دارد؟",
    )

    prompt = str(messages[1].content)
    assert "Question: اون چه محدودیتی دارد؟" in prompt
    assert "روش اول چه محدودیتی دارد؟" in prompt


def test_provider_images_are_type_checked_deduplicated_and_bounded():
    assert _bounded_provider_images(
        [" YWJj ", "YWJj", None, "", "ZGVm"], max_images=1
    ) == ["YWJj"]


def test_provider_images_reject_non_image_data_urls_and_oversized_payloads():
    assert _bounded_provider_images(
        [
            "data:text/html;base64,YWJj",
            "https://example.com/image.png",
            "data:image/png;base64,YWJj",
            "data:image/png;base64,YWJjZGVm",
        ],
        max_image_bytes=3,
    ) == ["data:image/png;base64,YWJj"]


def test_provider_images_fail_closed_for_invalid_or_zero_limits():
    payload = ["data:image/png;base64,YWJj"]

    assert _bounded_provider_images(payload, max_images="bad") == []
    assert _bounded_provider_images(payload, max_image_bytes="bad") == []
    assert _bounded_provider_images(payload, max_image_bytes=0) == []


def test_prompt_and_verifier_share_the_same_cleaned_text_surface():
    texts, _images, _tables, citations = build_context_from_retrieved_chunks(
        [_chunk("doc-1", 1, content="<p>Alpha &amp; Beta</p>")],
        database=_Database({"doc-1": "report.pdf"}),
    )

    assert texts[0].endswith("Alpha & Beta")
    assert citations[0]["excerpts"][0]["content"] == "Alpha & Beta"


def test_relational_results_at_same_source_location_keep_separate_groups():
    chunks = [
        {
            "id": "sql-result-1",
            "document_id": "result",
            "page_number": 1,
            "type": ["text"],
            "content": "Total pressure: 30",
            "original_content": {
                "relational_citations": [
                    {"document_id": "sheet", "sheet": "Data", "row": 2}
                ]
            },
        },
        {
            "id": "sql-result-2",
            "document_id": "result",
            "page_number": 1,
            "type": ["text"],
            "content": "Total pressure: 40",
            "original_content": {
                "relational_citations": [
                    {"document_id": "sheet", "sheet": "Data", "row": 2}
                ]
            },
        },
    ]

    _texts, _images, _tables, citations = build_context_from_retrieved_chunks(
        chunks,
        database=_Database({"sheet": "data.xlsx"}),
    )

    assert len(citations) == 2
    assert [item["content"] for item in citations] == [
        "Total pressure: 30",
        "Total pressure: 40",
    ]
    assert citations[0]["required_source_ids"] == ["S1"]
    assert citations[1]["required_source_ids"] == ["S2"]
