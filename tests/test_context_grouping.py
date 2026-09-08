import uuid

import pytest

from src.rag.ingestion.context_grouping import _reference_keys, resolve_context_groups

pytestmark = pytest.mark.unit


def test_hierarchical_reference_numbers_do_not_collide():
    assert _reference_keys("Figure 6.1") == {("figure", "6.1")}
    assert _reference_keys("Figure 6.2") == {("figure", "6.2")}
    assert _reference_keys("شکل ۶.۱") == {("figure", "6.1")}
    assert _reference_keys("Table IV") == {("table", "iv")}


class MockMetadata:
    def __init__(
        self,
        category_depth=0,
        content_type="text",
        orig_elements=None,
        section_id=None,
        page_number=-1,
    ):
        self.category_depth = category_depth
        self.content_type = content_type
        self.orig_elements = orig_elements or []
        self.section_id = section_id
        self.page_number = page_number


class MockChunk:
    def __init__(self, text, metadata=None, chunk_id=None):
        self.text = text
        self.metadata = metadata or MockMetadata()
        self.id = chunk_id or str(uuid.uuid4())


class FakeStructuredLLM:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def with_structured_output(self, _schema, **_kwargs):
        return self

    def bind(self, **_kwargs):
        return self

    def with_config(self, _config):
        return self

    def invoke(self, _messages):
        self.calls += 1
        return self.payload


class FakeRawStructuredLLM(FakeStructuredLLM):
    def invoke(self, _messages):
        self.calls += 1
        return {
            "raw": type("RawMessage", (), {"content": self.payload})(),
            "parsed": None,
            "parsing_error": TypeError("provider returned decoded JSON"),
        }


class FakeProseWrappedJsonLLM(FakeStructuredLLM):
    def invoke(self, _messages):
        self.calls += 1
        return f"Here is the decision:\n```json\n{self.payload}\n```"


def _llm_config(**overrides):
    config = {
        "context_group_window_size": 3,
        "context_group_min_link_score": 0.8,
        "context_group_max_members": 3,
        "context_group_token_budget": 1000,
        "context_group_llm_enabled": True,
        "context_group_llm_candidate_min_score": 0.35,
        "context_group_llm_confidence_threshold": 0.72,
        "context_group_llm_bypass_score": 0.90,
        "context_group_llm_max_candidates": 6,
        "context_group_llm_max_calls_per_document": 4,
        "context_group_llm_timeout_seconds": 5,
        "context_group_llm_text_chars": 900,
    }
    config.update(overrides)
    return config


def test_resolve_context_groups_identifies_anchors(monkeypatch):
    # Mock appConfig
    mock_config = {
        "context_group_window_size": 2,
        "context_group_min_link_score": 0.1,
        "context_group_max_members": 2,
        "context_group_token_budget": 1000,
    }
    monkeypatch.setattr("src.rag.ingestion.context_grouping.appConfig", mock_config)

    # Create chunks
    section = str(uuid.uuid4())
    chunks = [
        MockChunk(
            "Narrative before table",
            metadata=MockMetadata(section_id=section, page_number=1),
        ),
        MockChunk(
            "Table data",
            metadata=MockMetadata(
                category_depth=3,
                content_type="table",
                section_id=section,
                page_number=1,
            ),
        ),
        MockChunk(
            "Narrative after table",
            metadata=MockMetadata(section_id=section, page_number=1),
        ),
    ]

    document_id = str(uuid.uuid4())
    generation_id = str(uuid.uuid4())

    groups, members = resolve_context_groups(chunks, document_id, generation_id)

    # Assert groups and members returned
    assert len(groups) == 1
    assert len(members) == 3  # anchor + 2 context chunks

    # Assert anchor role
    anchor_member = next(m for m in members if m["role"] == "anchor")
    assert anchor_member["chunk_id"] == chunks[1].id

    # Assert context members
    context_members = [m for m in members if m["role"] == "supporting_text"]
    assert len(context_members) == 2
    assert chunks[1].metadata.related_text_before == "Narrative before table"
    assert chunks[1].metadata.related_text_after == "Narrative after table"


def test_resolver_skips_noisy_and_cross_section_candidates(monkeypatch):
    monkeypatch.setattr(
        "src.rag.ingestion.context_grouping.appConfig",
        {
            "context_group_window_size": 4,
            "context_group_min_link_score": 0.65,
            "context_group_max_members": 3,
            "context_group_token_budget": 1000,
        },
    )
    section = str(uuid.uuid4())
    other_section = str(uuid.uuid4())
    chunks = [
        MockChunk(
            "### ۷۸۹ %%%", metadata=MockMetadata(section_id=section, page_number=1)
        ),
        MockChunk(
            "This paragraph describes Figure 2 in another section.",
            metadata=MockMetadata(section_id=other_section, page_number=1),
        ),
        MockChunk(
            "Figure 1 architecture",
            metadata=MockMetadata(
                category_depth=4,
                content_type="image",
                section_id=section,
                page_number=1,
            ),
        ),
        MockChunk(
            "همان طور که در شکل ۱ دیده می‌شود، مؤلفه‌ها با یکدیگر مرتبط هستند.",
            metadata=MockMetadata(section_id=section, page_number=1),
        ),
    ]

    _, members = resolve_context_groups(chunks, str(uuid.uuid4()), str(uuid.uuid4()))

    linked_ids = {
        member["chunk_id"] for member in members if member["role"] == "supporting_text"
    }
    assert chunks[3].id in linked_ids
    assert chunks[0].id not in linked_ids
    assert chunks[1].id not in linked_ids


def test_resolve_context_groups_ignores_non_anchors(monkeypatch):
    chunks = [
        MockChunk("Just some text"),
        MockChunk("More text"),
    ]

    groups, members = resolve_context_groups(
        chunks, str(uuid.uuid4()), str(uuid.uuid4())
    )

    # Should not return any groups if no anchors found
    assert len(groups) == 0
    assert len(members) == 0


def test_llm_promotes_grounded_ambiguous_context_link(monkeypatch):
    monkeypatch.setattr(
        "src.rag.ingestion.context_grouping.appConfig",
        _llm_config(),
    )
    llm = FakeStructuredLLM(
        {
            "decisions": [
                {
                    "candidate_id": "C0",
                    "related": True,
                    "confidence": 0.93,
                    "relation_type": "explains_anchor",
                    "evidence_quote": "The diagram shows the request flow",
                }
            ]
        }
    )
    chunks = [
        MockChunk(
            "The diagram shows the request flow between client and server.",
            metadata=MockMetadata(page_number=2),
        ),
        MockChunk(
            "Client-server architecture diagram",
            metadata=MockMetadata(
                category_depth=4,
                content_type="image",
                page_number=2,
            ),
        ),
    ]

    _, members = resolve_context_groups(
        chunks,
        str(uuid.uuid4()),
        str(uuid.uuid4()),
        llm=llm,
    )

    supporting = [item for item in members if item["role"] == "supporting_text"]
    assert llm.calls == 1
    assert len(supporting) == 1
    assert supporting[0]["chunk_id"] == chunks[0].id
    assert supporting[0]["relation_reason"] == "LLM_EXPLAINS_ANCHOR"


def test_llm_accepts_provider_decoded_object_in_raw_message(monkeypatch):
    monkeypatch.setattr(
        "src.rag.ingestion.context_grouping.appConfig",
        _llm_config(),
    )
    llm = FakeRawStructuredLLM(
        {
            "decisions": [
                {
                    "candidate_id": "C0",
                    "related": True,
                    "confidence": 0.94,
                    "relation_type": "explains_anchor",
                    "evidence_quote": "This figure explains the request flow",
                }
            ]
        }
    )
    chunks = [
        MockChunk(
            "This figure explains the request flow through the gateway.",
            metadata=MockMetadata(page_number=2),
        ),
        MockChunk(
            "Request flow diagram",
            metadata=MockMetadata(
                category_depth=4,
                content_type="image",
                page_number=2,
            ),
        ),
    ]

    _, members = resolve_context_groups(
        chunks,
        str(uuid.uuid4()),
        str(uuid.uuid4()),
        llm=llm,
    )

    supporting = [item for item in members if item["role"] == "supporting_text"]
    assert llm.calls == 1
    assert len(supporting) == 1
    assert supporting[0]["relation_reason"] == "LLM_EXPLAINS_ANCHOR"


def test_llm_extracts_json_object_wrapped_in_provider_prose(monkeypatch):
    monkeypatch.setattr(
        "src.rag.ingestion.context_grouping.appConfig",
        _llm_config(),
    )
    payload = (
        '{"decisions":[{"candidate_id":"C0","related":true,'
        '"confidence":0.91,"relation_type":"explains_anchor",'
        '"evidence_quote":"The diagram shows the request flow"}]}'
    )
    llm = FakeProseWrappedJsonLLM(payload)
    chunks = [
        MockChunk(
            "The diagram shows the request flow between services.",
            metadata=MockMetadata(page_number=2),
        ),
        MockChunk(
            "Service flow diagram",
            metadata=MockMetadata(
                category_depth=4,
                content_type="image",
                page_number=2,
            ),
        ),
    ]

    _, members = resolve_context_groups(
        chunks,
        str(uuid.uuid4()),
        str(uuid.uuid4()),
        llm=llm,
    )

    supporting = [item for item in members if item["role"] == "supporting_text"]
    assert llm.calls == 1
    assert len(supporting) == 1
    assert supporting[0]["relation_reason"] == "LLM_EXPLAINS_ANCHOR"


def test_llm_can_reject_ambiguous_proximity_false_positive(monkeypatch):
    monkeypatch.setattr(
        "src.rag.ingestion.context_grouping.appConfig",
        _llm_config(context_group_min_link_score=0.6),
    )
    llm = FakeStructuredLLM(
        {
            "decisions": [
                {
                    "candidate_id": "C0",
                    "related": False,
                    "confidence": 0.96,
                    "relation_type": "unrelated",
                    "evidence_quote": "",
                }
            ]
        }
    )
    chunks = [
        MockChunk(
            "This paragraph discusses a separate deployment policy.",
            metadata=MockMetadata(page_number=3),
        ),
        MockChunk(
            "Runtime architecture diagram",
            metadata=MockMetadata(
                category_depth=4,
                content_type="image",
                page_number=3,
            ),
        ),
    ]

    _, members = resolve_context_groups(
        chunks,
        str(uuid.uuid4()),
        str(uuid.uuid4()),
        llm=llm,
    )

    assert llm.calls == 1
    assert not [item for item in members if item["role"] == "supporting_text"]


def test_ungrounded_llm_decision_falls_back_to_heuristic(monkeypatch):
    monkeypatch.setattr(
        "src.rag.ingestion.context_grouping.appConfig",
        _llm_config(context_group_min_link_score=0.6),
    )
    llm = FakeStructuredLLM(
        {
            "decisions": [
                {
                    "candidate_id": "C0",
                    "related": True,
                    "confidence": 0.99,
                    "relation_type": "explains_anchor",
                    "evidence_quote": "invented evidence absent from the candidate",
                }
            ]
        }
    )
    chunks = [
        MockChunk(
            "This nearby paragraph describes the architecture components.",
            metadata=MockMetadata(page_number=4),
        ),
        MockChunk(
            "Architecture overview diagram",
            metadata=MockMetadata(
                category_depth=4,
                content_type="image",
                page_number=4,
            ),
        ),
    ]

    _, members = resolve_context_groups(
        chunks,
        str(uuid.uuid4()),
        str(uuid.uuid4()),
        llm=llm,
    )

    supporting = [item for item in members if item["role"] == "supporting_text"]
    assert llm.calls == 1
    assert len(supporting) == 1
    assert not supporting[0]["relation_reason"].startswith("LLM_")


def test_explicit_reference_bypasses_llm(monkeypatch):
    monkeypatch.setattr(
        "src.rag.ingestion.context_grouping.appConfig",
        _llm_config(context_group_min_link_score=0.6),
    )
    llm = FakeStructuredLLM({"decisions": []})
    section = str(uuid.uuid4())
    chunks = [
        MockChunk(
            "As Figure 1 shows, requests pass through the gateway.",
            metadata=MockMetadata(section_id=section, page_number=5),
        ),
        MockChunk(
            "Figure 1: Request architecture",
            metadata=MockMetadata(
                category_depth=4,
                content_type="image",
                section_id=section,
                page_number=5,
            ),
        ),
    ]

    _, members = resolve_context_groups(
        chunks,
        str(uuid.uuid4()),
        str(uuid.uuid4()),
        llm=llm,
    )

    assert llm.calls == 0
    assert len([item for item in members if item["role"] == "supporting_text"]) == 1
