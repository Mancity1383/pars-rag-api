import pytest
from pydantic import ValidationError

from src.models.index import (
    ChatCreate,
    ChunkUpdateRequest,
    DocumentRetrievalMetadataUpdate,
    MessageCreate,
    ProjectCreate,
    ProjectSettings,
    RetrievalConfigOverride,
    RetrievalPlaygroundRequest,
    UrlRequest,
)


def _settings(**overrides):
    values = {
        "embedding_model": "local-embedding",
        "rag_strategy": "hybrid",
        "chunks_per_search": 30,
        "final_context_size": 8,
        "similarity_threshold": 0.3,
        "number_of_queries": 3,
        "reranking_enabled": True,
        "reranking_model": "local-reranker",
        "vector_weight": 0.7,
        "keyword_weight": 0.3,
    }
    values.update(overrides)
    return ProjectSettings(**values)


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunks_per_search": 0},
        {"chunks_per_search": 201},
        {"final_context_size": 0},
        {"final_context_size": 41},
        {"number_of_queries": 11},
        {"similarity_threshold": 1.1},
        {"vector_weight": -0.1},
        {"keyword_weight": 1.1},
    ],
)
def test_persistent_retrieval_settings_reject_unsafe_bounds(overrides):
    with pytest.raises(ValidationError):
        _settings(**overrides)


def test_hybrid_settings_reject_two_zero_fusion_weights():
    with pytest.raises(ValidationError, match="retrieval weight"):
        _settings(vector_weight=0.0, keyword_weight=0.0)


def test_reranking_cannot_be_disabled_by_api_or_playground_settings():
    with pytest.raises(ValidationError):
        _settings(reranking_enabled=False)
    with pytest.raises(ValidationError):
        RetrievalConfigOverride(reranking_enabled=False)


def test_public_text_inputs_have_hard_size_limits():
    with pytest.raises(ValidationError):
        MessageCreate(content="x" * 20_001)
    with pytest.raises(ValidationError):
        UrlRequest(url="https://example.com/" + "x" * 2048)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ProjectCreate(name="   "),
        lambda: ChatCreate(title="\t", project_id="project-1"),
        lambda: MessageCreate(content="\n\t"),
        lambda: UrlRequest(url="   "),
        lambda: RetrievalConfigOverride(name="   "),
        lambda: RetrievalPlaygroundRequest(
            query="   ",
            configurations=[RetrievalConfigOverride()],
        ),
        lambda: ChunkUpdateRequest(content="   "),
    ],
)
def test_public_text_inputs_reject_whitespace_only_values(factory):
    with pytest.raises(ValidationError, match="non-whitespace"):
        factory()


def test_patch_models_reject_noop_payloads():
    with pytest.raises(ValidationError, match="chunk field"):
        ChunkUpdateRequest(reason="no actual change")
    with pytest.raises(ValidationError, match="metadata field"):
        DocumentRetrievalMetadataUpdate(auto_metadata={})
