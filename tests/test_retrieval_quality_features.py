import pytest

from src.rag.ingestion.enrichment import RetrievalEnrichment, _validate_and_ground
from src.rag.ingestion.retrieval_features import (
    aggregate_document_metadata,
    detect_language,
    toc_fields,
)
from src.rag.retrieval import index as retrieval
from src.rag.retrieval.metadata import (
    apply_source_priority,
    filter_chunks,
    filter_documents,
)
from src.rag.retrieval.query_expansion import generate_cross_language_queries

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_toc_and_auto_metadata_are_language_agnostic():
    assert toc_fields("Root > Child > Leaf") == {
        "toc_path": ["Root", "Child", "Leaf"],
        "toc_depth": 3,
        "toc_parent_path": "Root > Child",
    }
    assert detect_language("این یک متن فارسی برای آزمون است") == "fa"
    assert detect_language("This is a plain English test sentence") == "en"
    aggregated = aggregate_document_metadata(
        [
            {
                "auto_metadata": {"language": "fa", "content_type": "text"},
                "page_number": 1,
                "section_path": "A",
            },
            {
                "auto_metadata": {"language": "en", "content_type": "table"},
                "page_number": 2,
                "section_path": "B",
            },
        ]
    )
    assert aggregated["page_count"] == 2
    assert aggregated["section_count"] == 2


def test_document_and_chunk_metadata_filters_are_typed():
    documents = [
        {
            "id": "a",
            "file_type": "pdf",
            "source_type": "file",
            "auto_metadata": {"tags": ["policy"]},
        },
        {
            "id": "b",
            "file_type": "docx",
            "source_type": "file",
            "auto_metadata": {"tags": ["manual"]},
        },
    ]
    assert [
        row["id"]
        for row in filter_documents(
            documents, {"file_types": ["PDF"], "tags": ["policy"]}
        )
    ] == ["a"]
    chunks = [
        {
            "id": "1",
            "content": "x",
            "type": ["text"],
            "section_path": "Root > One",
            "auto_metadata": {"language": "fa"},
        },
        {
            "id": "2",
            "content": "y",
            "type": ["table"],
            "section_path": "Other",
            "auto_metadata": {"language": "en"},
        },
    ]
    assert [
        row["id"]
        for row in filter_chunks(
            chunks,
            {"languages": ["fa"], "content_types": ["text"], "section_prefix": "Root"},
        )
    ] == ["1"]


def test_source_priority_is_bounded_and_cannot_create_relevance():
    chunks = [
        {"id": "strong", "document_id": "a", "_reranker_score": 0.8},
        {"id": "weak", "document_id": "b", "_reranker_score": 0.1},
    ]
    ranked = apply_source_priority(chunks, {"a": -1, "b": 1})
    assert [row["id"] for row in ranked] == ["strong", "weak"]
    assert ranked[0]["_source_priority_multiplier"] == 0.85
    assert ranked[1]["_source_priority_multiplier"] == 1.15


def test_source_priority_never_reverses_for_negative_raw_logits():
    chunks = [
        {"id": "high", "document_id": "a", "_reranker_score": -1.0},
        {"id": "low", "document_id": "b", "_reranker_score": -1.0},
    ]
    ranked = apply_source_priority(chunks, {"a": 1, "b": -1})
    assert [row["id"] for row in ranked] == ["high", "low"]
    assert all(row["_priority_adjusted_score"] == 0 for row in ranked)


def _disable_optional_retrieval_stages(monkeypatch):
    monkeypatch.setitem(retrieval.appConfig, "reranker_enabled", False)
    monkeypatch.setitem(retrieval.appConfig, "retrieval_dedup_enabled", False)
    monkeypatch.setitem(retrieval.appConfig, "neighbor_expansion_enabled", False)
    monkeypatch.setitem(retrieval.appConfig, "context_group_expansion_enabled", False)


def test_chunk_metadata_is_filtered_before_ranking(monkeypatch):
    _disable_optional_retrieval_stages(monkeypatch)
    settings = {
        "rag_strategy": "vector",
        "chunks_per_search": 1,
        "final_context_size": 1,
        "reranking_enabled": False,
        "source_priority_enabled": False,
        "metadata_filters": {"languages": ["fa"]},
    }
    candidates = [
        {
            "id": f"english-{index}",
            "document_id": "doc-1",
            "content": "English",
            "auto_metadata": {"language": "en"},
        }
        for index in range(100)
    ] + [
        {
            "id": "rare-persian",
            "document_id": "doc-1",
            "content": "فارسی",
            "auto_metadata": {"language": "fa"},
        }
    ]
    captured = {}
    monkeypatch.setattr(
        retrieval, "get_project_settings", lambda _id, **_kwargs: settings
    )
    monkeypatch.setattr(
        retrieval,
        "get_project_documents",
        lambda _id, **_kwargs: [{"id": "doc-1", "source_priority": 0}],
    )
    monkeypatch.setattr(
        retrieval, "_load_local_search_candidates", lambda _ids: candidates
    )

    def search(_query, _ids, _settings, filtered_candidates):
        captured["ids"] = [row["id"] for row in filtered_candidates]
        return list(filtered_candidates[:1])

    monkeypatch.setattr(retrieval, "vector_search", search)
    monkeypatch.setattr(
        retrieval,
        "build_context_from_retrieved_chunks",
        lambda chunks, **_kwargs: ([chunks[0]["content"]], [], [], []),
    )
    texts, _, _, _ = retrieval.retrieve_context("project", "پرسش", skip_relational=True)
    assert captured["ids"] == ["rare-persian"]
    assert texts == ["فارسی"]


def test_source_priority_runs_before_final_context_truncation(monkeypatch):
    _disable_optional_retrieval_stages(monkeypatch)
    monkeypatch.setitem(retrieval.appConfig, "reranker_enabled", True)
    settings = {
        "rag_strategy": "vector",
        "chunks_per_search": 2,
        "final_context_size": 1,
        "reranking_enabled": True,
        "source_priority_enabled": True,
        "metadata_filters": {},
    }
    chunks = [
        {"id": "ordinary", "document_id": "a", "content": "A"},
        {"id": "preferred", "document_id": "b", "content": "B"},
    ]
    monkeypatch.setattr(
        retrieval, "get_project_settings", lambda _id, **_kwargs: settings
    )
    monkeypatch.setattr(
        retrieval,
        "get_project_documents",
        lambda _id, **_kwargs: [
            {"id": "a", "source_priority": -1},
            {"id": "b", "source_priority": 1},
        ],
    )
    monkeypatch.setattr(retrieval, "vector_search", lambda *_args: chunks)

    def rerank(_query, values, top_n):
        assert top_n > settings["final_context_size"]
        return [
            {**values[0], "_final_score": 0.90},
            {**values[1], "_final_score": 0.80},
        ]

    monkeypatch.setattr(retrieval, "rerank_chunks", rerank)
    monkeypatch.setattr(
        retrieval,
        "build_context_from_retrieved_chunks",
        lambda values, **_kwargs: ([values[0]["id"]], [], [], []),
    )
    texts, _, _, _ = retrieval.retrieve_context(
        "project", "query", skip_relational=True
    )
    assert texts == ["preferred"]


def test_dedup_backfills_from_full_reranker_candidate_pool(monkeypatch):
    """A duplicate in the top-k must not leave an unused context slot."""

    monkeypatch.setitem(retrieval.appConfig, "reranker_enabled", True)
    monkeypatch.setitem(retrieval.appConfig, "retrieval_dedup_enabled", True)
    monkeypatch.setitem(retrieval.appConfig, "neighbor_expansion_enabled", False)
    monkeypatch.setitem(retrieval.appConfig, "context_group_expansion_enabled", False)
    monkeypatch.setitem(retrieval.appConfig, "reranker_candidate_count", 4)
    settings = {
        "rag_strategy": "vector",
        "chunks_per_search": 4,
        "final_context_size": 2,
        "reranking_enabled": True,
        "source_priority_enabled": False,
        "metadata_filters": {},
    }
    candidates = [
        {
            "id": "duplicate-a",
            "document_id": "z-source",
            "content": "pressure is exactly 12 bar in the inspected system",
        },
        {
            "id": "duplicate-b",
            "document_id": "a-source",
            "content": "pressure is exactly 12 bar in the inspected system",
        },
        {
            "id": "unique-third",
            "document_id": "b-source",
            "content": "temperature is exactly 40 degrees in the inspected system",
        },
        {
            "id": "unique-fourth",
            "document_id": "c-source",
            "content": "flow rate is exactly 8 liters per minute in the system",
        },
    ]
    monkeypatch.setattr(
        retrieval, "get_project_settings", lambda _id, **_kwargs: settings
    )
    monkeypatch.setattr(
        retrieval,
        "get_project_documents",
        lambda _id, **_kwargs: [
            {"id": candidate["document_id"], "source_priority": 0}
            for candidate in candidates
        ],
    )
    monkeypatch.setattr(retrieval, "vector_search", lambda *_args: candidates)

    def rerank(_query, values, _top_n):
        scores = [0.99, 0.98, 0.80, 0.70]
        return [
            {**value, "_reranker_score": score, "_final_score": score}
            for value, score in zip(values, scores, strict=True)
        ]

    captured = {}
    monkeypatch.setattr(retrieval, "rerank_chunks", rerank)
    monkeypatch.setattr(
        retrieval,
        "build_context_from_retrieved_chunks",
        lambda values, **_kwargs: (
            captured.setdefault("ids", [value["id"] for value in values]),
            [],
            [],
            [],
        ),
    )

    retrieval.retrieve_context("project", "inspection values", skip_relational=True)

    assert captured["ids"] == ["duplicate-a", "unique-third"]


def test_final_context_preserves_relevance_instead_of_source_sort(monkeypatch):
    monkeypatch.setitem(retrieval.appConfig, "reranker_enabled", False)
    monkeypatch.setitem(retrieval.appConfig, "retrieval_dedup_enabled", True)
    monkeypatch.setitem(retrieval.appConfig, "neighbor_expansion_enabled", False)
    monkeypatch.setitem(retrieval.appConfig, "context_group_expansion_enabled", False)
    settings = {
        "rag_strategy": "vector",
        "chunks_per_search": 3,
        "final_context_size": 3,
        "reranking_enabled": False,
        "source_priority_enabled": False,
        "metadata_filters": {},
    }
    candidates = [
        {
            "id": "best",
            "document_id": "z-source",
            "content": "best evidence explains hydraulic pressure limits and inspection",
            "similarity": 0.95,
        },
        {
            "id": "second",
            "document_id": "a-source",
            "content": "second passage documents electrical temperature protection settings",
            "similarity": 0.80,
        },
        {
            "id": "third",
            "document_id": "m-source",
            "content": "third record describes scheduled maintenance personnel and dates",
            "similarity": 0.70,
        },
    ]
    monkeypatch.setattr(
        retrieval, "get_project_settings", lambda _id, **_kwargs: settings
    )
    monkeypatch.setattr(
        retrieval,
        "get_project_documents",
        lambda _id, **_kwargs: [
            {"id": candidate["document_id"], "source_priority": 0}
            for candidate in candidates
        ],
    )
    monkeypatch.setattr(retrieval, "vector_search", lambda *_args: candidates)
    monkeypatch.setattr(
        retrieval,
        "build_context_from_retrieved_chunks",
        lambda values, **_kwargs: ([value["id"] for value in values], [], [], []),
    )

    texts, *_ = retrieval.retrieve_context(
        "project", "relevant evidence", skip_relational=True
    )

    assert texts == ["best", "second", "third"]


def test_playground_debug_reports_stage_durations(monkeypatch):
    _disable_optional_retrieval_stages(monkeypatch)
    settings = {
        "rag_strategy": "vector",
        "chunks_per_search": 1,
        "final_context_size": 1,
        "reranking_enabled": False,
        "source_priority_enabled": False,
        "metadata_filters": {},
    }
    chunk = {"id": "one", "document_id": "doc-1", "content": "text"}
    monkeypatch.setattr(
        retrieval, "get_project_settings", lambda _id, **_kwargs: settings
    )
    monkeypatch.setattr(
        retrieval,
        "get_project_documents",
        lambda _id, **_kwargs: [{"id": "doc-1", "source_priority": 0}],
    )
    monkeypatch.setattr(retrieval, "vector_search", lambda *_args: [chunk])
    monkeypatch.setattr(
        retrieval,
        "build_context_from_retrieved_chunks",
        lambda _values, **_kwargs: (["text"], [], [], []),
    )
    *_, debug = retrieval.retrieve_context(
        "project", "query", include_debug=True, skip_relational=True
    )
    assert debug["stages"]
    assert all(stage["duration_ms"] is not None for stage in debug["stages"])
    assert all(stage["duration_ms"] >= 0 for stage in debug["stages"])
    assert [stage["elapsed_ms"] for stage in debug["stages"]] == sorted(
        stage["elapsed_ms"] for stage in debug["stages"]
    )


def test_question_quality_gate_removes_hallucinated_numbers_and_terms():
    enrichment = RetrievalEnrichment(
        hypothetical_questions=[
            "این سند درباره پروتکل MCP چه می گوید؟",
            "آیا مقدار اختراعی 9999 در سند وجود دارد؟",
            "موضوع کاملا نامرتبط زیست شناسی چیست؟",
        ],
        literal_search_terms=["MCP", "ناموجود"],
    )
    grounded = _validate_and_ground(
        enrichment,
        "این سند درباره پروتکل MCP و مولفه های سمت کلاینت توضیح می دهد.",
    )
    assert grounded.hypothetical_questions == ["این سند درباره پروتکل MCP چه می گوید؟"]
    assert grounded.literal_search_terms == ["MCP"]


def test_cross_language_failure_keeps_original_query():
    class BrokenLLM:
        def with_structured_output(self, _schema):
            raise RuntimeError("offline")

    query = "مولفه های MCP چیست؟"
    assert generate_cross_language_queries(
        query, ["en"], llm_registry={"chat_llm": BrokenLLM()}
    ) == [query]
