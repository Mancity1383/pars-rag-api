from __future__ import annotations

import pytest

from evaluation.evidence import (
    evidence_fingerprint,
    validate_live_evidence,
    validate_release_annotations,
)

pytestmark = [pytest.mark.eval, pytest.mark.unit, pytest.mark.contract]


def _chunk(
    chunk_id: str = "chunk-1",
    *,
    content: str = "Current evidence",
    generation_id: str = "generation-2",
    is_active: bool = True,
):
    return {
        "chunk_id": chunk_id,
        "document_id": "document-1",
        "generation_id": generation_id,
        "revision": 1,
        "parent_chunk_id": "parent-1",
        "section_id": "section-1",
        "page": 2,
        "chunk_type": "text",
        "content": content,
        "is_active": is_active,
    }


def _record(chunk, **metadata):
    return {
        "id": "gold-1",
        "question": "What does the current evidence say?",
        "answerable": True,
        "question_type": "factoid",
        "expected_chunk_ids": [chunk["chunk_id"]],
        "metadata": {
            "project_id": "project-1",
            "evidence_fingerprint": evidence_fingerprint([chunk]),
            **metadata,
        },
    }


def test_live_evidence_contract_accepts_exact_content_and_structure():
    chunk = _chunk()
    report = validate_live_evidence(
        "project-1",
        [_record(chunk)],
        fetch_chunks=lambda *_: {chunk["chunk_id"]: chunk},
    )

    assert report == {
        "record_count": 1,
        "expected_chunk_count": 1,
        "legacy_record_count": 0,
        "unreviewed_table_record_count": 0,
        "stale_record_count": 0,
    }


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        (_chunk(content="Changed evidence"), "fingerprint changed"),
        (_chunk(generation_id="generation-1", is_active=False), "inactive-generation"),
    ],
)
def test_live_evidence_contract_rejects_changed_or_inactive_chunks(changed, message):
    original = _chunk()

    with pytest.raises(ValueError, match=message):
        validate_live_evidence(
            "project-1",
            [_record(original)],
            fetch_chunks=lambda *_: {changed["chunk_id"]: changed},
        )


def test_live_evidence_contract_rejects_missing_chunks_and_wrong_project():
    chunk = _chunk()
    record = _record(chunk)
    record["metadata"]["project_id"] = "another-project"

    with pytest.raises(ValueError) as error:
        validate_live_evidence(
            "project-1",
            [record],
            fetch_chunks=lambda *_: {},
        )

    message = str(error.value)
    assert "does not match live project" in message
    assert "missing chunks" in message


def test_legacy_id_only_evidence_requires_an_explicit_unsafe_override():
    chunk = _chunk()
    record = _record(chunk)
    record["metadata"].pop("evidence_fingerprint")

    with pytest.raises(ValueError, match="legacy chunk-id-only"):
        validate_live_evidence(
            "project-1",
            [record],
            fetch_chunks=lambda *_: {chunk["chunk_id"]: chunk},
        )

    report = validate_live_evidence(
        "project-1",
        [record],
        fetch_chunks=lambda *_: {chunk["chunk_id"]: chunk},
        allow_legacy=True,
    )
    assert report["legacy_record_count"] == 1


def test_answerable_table_gold_requires_human_review():
    chunk = _chunk()
    record = _record(
        chunk,
        contains_table=True,
        content_types=["table"],
        human_reviewed=False,
    )
    record["question_type"] = "table_reasoning"

    with pytest.raises(ValueError, match="not human-reviewed"):
        validate_live_evidence(
            "project-1",
            [record],
            fetch_chunks=lambda *_: {chunk["chunk_id"]: chunk},
        )

    record["metadata"]["human_reviewed"] = True
    report = validate_live_evidence(
        "project-1",
        [record],
        fetch_chunks=lambda *_: {chunk["chunk_id"]: chunk},
    )
    assert report["unreviewed_table_record_count"] == 0


def test_fingerprint_changes_when_parent_child_structure_changes():
    first = _chunk()
    second = {**first, "parent_chunk_id": "parent-2"}

    assert evidence_fingerprint([first]) != evidence_fingerprint([second])


def test_release_annotation_gate_rejects_legacy_or_unreviewed_table_gold():
    chunk = _chunk()
    record = _record(
        chunk,
        contains_table=True,
        content_types=["table"],
        human_reviewed=False,
    )
    record["metadata"].pop("evidence_fingerprint")

    with pytest.raises(ValueError) as error:
        validate_release_annotations([record])

    assert "evidence_fingerprint" in str(error.value)
    assert "human_reviewed=true" in str(error.value)

    record["metadata"]["evidence_fingerprint"] = evidence_fingerprint([chunk])
    record["metadata"]["human_reviewed"] = True
    validate_release_annotations([record])
