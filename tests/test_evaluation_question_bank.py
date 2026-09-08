from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import SystemMessage

from evaluation.evidence import evidence_fingerprint
from evaluation.scripts.generate_gold_question_bank import (
    _balanced_chunks,
    _case_signature,
    _content_types,
    _document_type,
    _extract_records,
    _generate_case_records,
    _load_checkpoint,
    _typo,
    generate_question_bank,
)

pytestmark = [pytest.mark.eval, pytest.mark.unit]


def test_question_generator_parses_fenced_provider_json():
    payload = {
        "records": [
            {
                "case_id": "case-0001",
                "question": "Which port is configured?",
                "reference_answer": "Port 8443.",
            }
        ]
    }

    records = _extract_records("```json\n" + json.dumps(payload) + "\n```")

    assert records[0]["case_id"] == "case-0001"


def test_question_generator_retries_only_omitted_cases_with_smaller_batches():
    class IncompleteThenCompleteLLM:
        def __init__(self):
            self.requested_case_ids = []

        def invoke(self, messages, **_kwargs):
            requested = json.loads(messages[1].content)
            case_ids = [item["case_id"] for item in requested]
            self.requested_case_ids.append(case_ids)
            emitted = requested[:-1] if len(self.requested_case_ids) == 1 else requested
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "records": [
                            {
                                "case_id": item["case_id"],
                                "question": "Which configured service port is documented here?",
                                "reference_answer": "The configured service port is 8443.",
                            }
                            for item in emitted
                        ]
                    }
                )
            )

    llm = IncompleteThenCompleteLLM()
    cases = [
        {
            "case_id": f"case-{index:04d}",
            "capability": "factoid",
            "language": "en",
            "evidence": [{"content": "The configured service port is 8443."}],
        }
        for index in range(3)
    ]

    generated = _generate_case_records(
        llm,
        SystemMessage(content="return JSON"),
        cases,
        batch_size=3,
        retry_rounds=2,
    )

    assert set(generated) == {"case-0000", "case-0001", "case-0002"}
    assert llm.requested_case_ids == [
        ["case-0000", "case-0001", "case-0002"],
        ["case-0002"],
    ]


def test_question_generator_checkpoints_and_resumes_partial_progress(tmp_path):
    cases = [
        {
            "case_id": f"case-{index:04d}",
            "capability": "factoid",
            "language": "en",
            "evidence": [{"content": "The configured service port is 8443."}],
        }
        for index in range(3)
    ]
    signature = _case_signature(cases)
    checkpoint = tmp_path / "questions.checkpoint.json"

    class PartialLLM:
        def invoke(self, messages, **_kwargs):
            requested = json.loads(messages[1].content)
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "records": [
                            {
                                "case_id": item["case_id"],
                                "question": "Which configured service port is documented here?",
                                "reference_answer": "The configured service port is 8443.",
                            }
                            for item in requested[:-1]
                        ]
                    }
                )
            )

    with pytest.raises(ValueError, match="partial_progress=2/3"):
        _generate_case_records(
            PartialLLM(),
            SystemMessage(content="return JSON"),
            cases,
            batch_size=3,
            retry_rounds=0,
            checkpoint_path=checkpoint,
            checkpoint_signature=signature,
        )

    resumed = _load_checkpoint(checkpoint, signature)
    assert set(resumed) == {"case-0000", "case-0001"}

    class CompleteLLM:
        def __init__(self):
            self.requested = []

        def invoke(self, messages, **_kwargs):
            requested = json.loads(messages[1].content)
            self.requested.extend(item["case_id"] for item in requested)
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "records": [
                            {
                                "case_id": item["case_id"],
                                "question": "Which configured service port is documented here?",
                                "reference_answer": "The configured service port is 8443.",
                            }
                            for item in requested
                        ]
                    }
                )
            )

    complete_llm = CompleteLLM()
    generated = _generate_case_records(
        complete_llm,
        SystemMessage(content="return JSON"),
        cases,
        batch_size=3,
        retry_rounds=0,
        initial_generated=resumed,
        checkpoint_path=checkpoint,
        checkpoint_signature=signature,
    )

    assert set(generated) == {"case-0000", "case-0001", "case-0002"}
    assert complete_llm.requested == ["case-0002"]


def test_chunk_sampler_round_robins_available_document_types():
    chunks = [
        {"document_type": "pdf", "chunk_id": f"p-{index}"} for index in range(3)
    ] + [{"document_type": "xlsx", "chunk_id": f"x-{index}"} for index in range(3)]

    selected = _balanced_chunks(chunks, 4, "stable-seed")

    assert [item["document_type"] for item in selected] == [
        "pdf",
        "xlsx",
        "pdf",
        "xlsx",
    ]


def test_document_type_and_bilingual_typo_generation_are_deterministic():
    assert _document_type("application/pdf", "NarrativeText") == "pdf"
    assert _document_type("xlsx", "Table") == "xlsx"
    assert _content_types("Table") == ["table"]
    assert _typo("What value is configured?", "en") == "Wht value is configured?"
    assert _typo("مقدار چیست؟", "fa") == "مقدار چیه؟"


def test_evidence_fingerprint_covers_content_generation_and_parent_structure():
    chunk = {
        "chunk_id": "chunk-1",
        "document_id": "document-1",
        "generation_id": "generation-2",
        "revision": 1,
        "parent_chunk_id": "parent-1",
        "section_id": "section-1",
        "page": 1,
        "chunk_type": "text",
        "content": "Evidence",
    }

    baseline = evidence_fingerprint([chunk])

    assert baseline != evidence_fingerprint([{**chunk, "content": "Edited"}])
    assert baseline != evidence_fingerprint(
        [{**chunk, "generation_id": "generation-3"}]
    )
    assert baseline != evidence_fingerprint([{**chunk, "parent_chunk_id": "parent-2"}])


def test_generated_gold_records_persist_versioned_evidence_and_review_state(
    monkeypatch,
    tmp_path,
):
    from evaluation.scripts import generate_gold_question_bank as generator
    from src.services import llm as llm_service

    chunks = [
        {
            "chunk_id": f"chunk-{index}",
            "document_id": "document-1",
            "filename": "table.xlsx",
            "file_type": "xlsx",
            "page": 1,
            "chunk_type": "table",
            "content": "The documented service port is 8443. درگاه مستند 8443 است.",
            "generation_id": "generation-2",
            "revision": 1,
            "parent_chunk_id": "parent-1",
            "section_id": "section-1",
            "document_type": "xlsx",
            "content_types": ["table"],
        }
        for index in range(8)
    ]

    class CompleteLLM:
        def invoke(self, messages, **_kwargs):
            requested = json.loads(messages[1].content)
            records = []
            for item in requested:
                case_id = item["case_id"]
                question = (
                    f"مقدار دقیق درگاه مستند شده برای {case_id} چیست؟"
                    if item["language"] == "fa"
                    else f"What exact service port is documented for {case_id}?"
                )
                records.append(
                    {
                        "case_id": case_id,
                        "question": question,
                        "reference_answer": (
                            "" if item["capability"] == "unanswerable" else "8443"
                        ),
                    }
                )
            return SimpleNamespace(content=json.dumps({"records": records}))

    monkeypatch.setattr(generator, "fetch_project_chunks", lambda *_: chunks)
    monkeypatch.setitem(llm_service.openAI, "chat_llm", CompleteLLM())

    records = generate_question_bank(
        "project-1",
        target_count=8,
        max_chunks=8,
        batch_size=8,
        generation_retries=0,
        seed="evidence-contract",
        checkpoint_path=tmp_path / "gold.checkpoint.json",
        heldout_only=True,
    )

    assert len(records) == 8
    assert all(record["metadata"]["evidence_fingerprint"] for record in records)
    assert all(record["metadata"]["human_reviewed"] is False for record in records)
    assert all(
        record["metadata"]["human_review_required"] is True for record in records
    )
