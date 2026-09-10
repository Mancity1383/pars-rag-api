from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.rag.retrieval import index as retrieval
from src.rag.retrieval.fusion import rrf_rank_and_fuse
from src.rag.retrieval.query_expansion import generate_query_variations
from src.services.llm import openAI

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def _chunk(chunk_id: str, content: str | None = None) -> dict:
    return {
        "id": chunk_id,
        "document_id": "doc-1",
        "content": content or chunk_id,
        "original_content": {},
    }


def test_rrf_deduplicates_candidates_and_rewards_cross_path_agreement():
    vector = [_chunk("vector-only"), _chunk("shared")]
    lexical = [_chunk("shared"), _chunk("lexical-only")]

    fused = rrf_rank_and_fuse(
        [vector, lexical],
        weights=[0.7, 0.3],
    )

    assert [chunk["id"] for chunk in fused] == [
        "shared",
        "vector-only",
        "lexical-only",
    ]
    assert len({chunk["id"] for chunk in fused}) == len(fused)


def test_rrf_handles_empty_paths_and_missing_chunk_ids():
    fused = rrf_rank_and_fuse(
        [[], [{"content": "missing id"}, _chunk("valid")]],
        weights=[0.5, 0.5],
    )
    assert [chunk["id"] for chunk in fused] == ["valid"]
    assert rrf_rank_and_fuse([[], []]) == []


def test_hybrid_search_uses_configured_weights_without_score_averaging(
    monkeypatch,
):
    calls = {}
    monkeypatch.setattr(
        retrieval,
        "_load_local_search_candidates",
        lambda _document_ids: None,
    )
    monkeypatch.setattr(
        retrieval,
        "vector_search",
        lambda query, document_ids, settings: [_chunk("vector")],
    )
    monkeypatch.setattr(
        retrieval,
        "keyword_search",
        lambda query, document_ids, settings: [_chunk("keyword")],
    )

    def capture(results, weights):
        calls["results"] = results
        calls["weights"] = weights
        return [_chunk("fused")]

    monkeypatch.setattr(retrieval, "rrf_rank_and_fuse", capture)
    result = retrieval.hybrid_search(
        "query",
        ["doc-1"],
        {"vector_weight": 0.65, "keyword_weight": 0.35},
    )

    assert result[0]["id"] == "fused"
    assert calls["weights"] == [0.65, 0.35]
    assert [path[0]["id"] for path in calls["results"]] == ["vector", "keyword"]


def test_multi_query_fusion_prioritizes_original_and_deduplicates(
    monkeypatch,
):
    monkeypatch.setattr(
        retrieval,
        "_load_local_search_candidates",
        lambda _document_ids: None,
    )
    monkeypatch.setattr(
        retrieval,
        "generate_query_variations",
        lambda query, count, **_kwargs: [query, "alternative", "دیگر"],
    )
    results = {
        "اصل": [_chunk("exact"), _chunk("shared")],
        "alternative": [_chunk("shared"), _chunk("other")],
        "دیگر": [_chunk("shared")],
    }
    monkeypatch.setattr(
        retrieval,
        "vector_search",
        lambda query, document_ids, settings: results[query],
    )

    fused = retrieval.multi_query_vector_search(
        "اصل",
        ["doc-1"],
        {"number_of_queries": 3},
    )

    assert [chunk["id"] for chunk in fused][:2] == ["shared", "exact"]
    assert len([chunk for chunk in fused if chunk["id"] == "shared"]) == 1


def test_query_expansion_failure_uses_only_normalized_original(monkeypatch):
    class BrokenStructuredLLM:
        def invoke(self, messages):
            raise TimeoutError("provider timeout")

    class BrokenLLM:
        def with_structured_output(self, schema):
            return BrokenStructuredLLM()

    monkeypatch.setitem(openAI, "chat_llm", BrokenLLM())

    assert generate_query_variations(
        "كدام قطعه؟",
        3,
        llm_registry=openAI,
    ) == ["کدام قطعه؟"]


def test_calculated_relational_result_bypasses_noisy_semantic_search(
    monkeypatch,
):
    settings = {
        "rag_strategy": "hybrid",
        "chunks_per_search": 4,
        "final_context_size": 3,
        "reranking_enabled": True,
    }
    relational = {
        **_chunk("sql-result", "count: 7"),
        "_relational_priority": 100,
    }
    monkeypatch.setattr(
        retrieval, "get_project_settings", lambda _id, **_kwargs: settings
    )
    monkeypatch.setattr(
        retrieval, "get_project_document_ids", lambda _id, **_kwargs: ["doc-1"]
    )
    monkeypatch.setattr(
        retrieval,
        "retrieve_text_to_sql_chunks",
        lambda project_id, query, **_kwargs: [relational],
    )
    monkeypatch.setattr(
        retrieval,
        "retrieve_spreadsheet_relational_chunks",
        lambda *args: pytest.fail("legacy relational fallback must not run"),
    )
    monkeypatch.setattr(
        retrieval,
        "hybrid_search",
        lambda *args: pytest.fail("semantic retrieval must be bypassed"),
    )
    monkeypatch.setattr(
        retrieval,
        "rerank_chunks",
        lambda query, chunks, top_n: chunks[:top_n],
    )
    monkeypatch.setattr(
        retrieval,
        "build_context_from_retrieved_chunks",
        lambda chunks, **_kwargs: (
            [chunks[0]["content"]],
            [],
            [],
            [{"chunk_id": chunks[0]["id"]}],
        ),
    )

    texts, images, tables, citations = retrieval.retrieve_context(
        "project",
        "how many rows?",
    )

    assert texts == ["count: 7"]
    assert not images and not tables
    assert citations == [{"chunk_id": "sql-result"}]


def test_empty_low_similarity_retrieval_returns_clean_empty_context(
    monkeypatch,
):
    settings = {
        "rag_strategy": "hybrid",
        "chunks_per_search": 4,
        "final_context_size": 3,
        "reranking_enabled": True,
    }
    monkeypatch.setattr(
        retrieval, "get_project_settings", lambda _id, **_kwargs: settings
    )
    monkeypatch.setattr(
        retrieval, "get_project_document_ids", lambda _id, **_kwargs: ["doc-1"]
    )
    monkeypatch.setattr(
        retrieval,
        "retrieve_text_to_sql_chunks",
        lambda *args, **_kwargs: [],
    )
    monkeypatch.setattr(
        retrieval,
        "retrieve_spreadsheet_relational_chunks",
        lambda *args: [],
    )
    monkeypatch.setattr(retrieval, "hybrid_search", lambda *args: [])
    monkeypatch.setattr(retrieval, "rerank_chunks", lambda query, chunks, top_n: [])
    monkeypatch.setattr(
        retrieval,
        "build_context_from_retrieved_chunks",
        lambda chunks, **_kwargs: ([], [], [], []),
    )

    assert retrieval.retrieve_context("project", "unmatched") == ([], [], [], [])


def test_neighbor_expansion_never_evicts_reranked_parents_or_exceeds_budget():
    parents = [_chunk(f"parent-{index}") for index in range(5)]

    expanded = retrieval._expand_with_neighbors(
        parents,
        radius=1,
        max_total_chunks=3,
    )

    assert [chunk["id"] for chunk in expanded] == [
        "parent-0",
        "parent-1",
        "parent-2",
    ]
    assert all(not chunk["_is_neighbor"] for chunk in expanded)


def test_neighbor_expansion_reserves_slots_and_uses_original_relevance_rank(
    monkeypatch,
):
    parents = []
    for rank, index in enumerate((10, 20, 30, 40)):
        parents.append(
            {
                **_chunk(f"parent-{rank}"),
                "chunk_index": index,
                "page_number": 3,
                "section_id": "client-components",
                "type": ["text"],
                "original_content": {"semantic_segment_id": "semantic-0"},
                "_retrieval_rank": rank,
            }
        )

    responses = {
        10: [
            {
                **_chunk("before", "متن توضیحی پیش از مؤلفه اصلی"),
                "chunk_index": 9,
                "page_number": 3,
                "section_id": "client-components",
                "type": ["text"],
                "original_content": {"semantic_segment_id": "semantic-0"},
            },
            {
                **_chunk("atomic-table", "جدول کامل ولی اتمیک"),
                "chunk_index": 11,
                "page_number": 3,
                "section_id": "client-components",
                "type": ["text", "table"],
            },
            {
                **_chunk("after", "متن توضیحی پس از مؤلفه اصلی"),
                "chunk_index": 12,
                "page_number": 3,
                "section_id": "client-components",
                "type": ["text"],
                "original_content": {"semantic_segment_id": "semantic-0"},
            },
            {
                **_chunk("distant", "متن دور در همان بخش و قطعه معنایی"),
                "chunk_index": 40,
                "page_number": 3,
                "section_id": "client-components",
                "type": ["text"],
                "original_content": {"semantic_segment_id": "semantic-0"},
            },
            {
                **_chunk("other-topic", "همسایه متعلق به موضوع معنایی متفاوت"),
                "chunk_index": 13,
                "page_number": 3,
                "section_id": "client-components",
                "type": ["text"],
                "original_content": {"semantic_segment_id": "semantic-1"},
            },
            {
                **_chunk("wrong-section", "متن نامرتبط بخش امنیت"),
                "chunk_index": 8,
                "page_number": 3,
                "section_id": "security",
                "type": ["text"],
            },
        ]
    }

    class Database:
        def rpc(self, _name, payload):
            data = responses.get(payload["p_chunk_index"], [])
            return SimpleNamespace(execute=lambda: SimpleNamespace(data=data))

    monkeypatch.setattr(retrieval, "oracle", Database())
    monkeypatch.setitem(retrieval.appConfig, "neighbor_expansion_max_chunks", 2)

    # Simulate source-grouping order differing from reranker order.
    expanded = retrieval._expand_with_neighbors(
        [parents[2], parents[0], parents[1], parents[3]],
        radius=2,
        max_total_chunks=4,
    )

    assert [chunk["id"] for chunk in expanded] == [
        "before",
        "parent-0",
        "after",
        "parent-1",
    ]
    assert expanded[0]["_neighbor_side"] == "before"
    assert expanded[2]["_neighbor_side"] == "after"
    assert all(chunk["id"] != "atomic-table" for chunk in expanded)
    assert all(chunk["id"] != "wrong-section" for chunk in expanded)
    assert all(chunk["id"] != "other-topic" for chunk in expanded)
    assert all(chunk["id"] != "distant" for chunk in expanded)


def test_heading_expansion_keeps_numbered_dbscan_steps_across_section_ids(
    monkeypatch,
):
    heading = {
        **_chunk("heading", "مراحل اجرای الگوریتم DBSCAN"),
        "chunk_index": 637,
        "page_number": 105,
        "section_id": "heading-section",
        "type": ["text"],
        "original_content": {"section_title": "مراحل اجرای الگوریتم DBSCAN"},
        "_retrieval_rank": 0,
    }
    parents = [
        heading,
        *[
            {
                **_chunk(f"parent-{rank}", f"نتیجه مرتبط رتبه {rank}"),
                "chunk_index": 700 + rank,
                "page_number": 110,
                "section_id": f"parent-section-{rank}",
                "type": ["text"],
                "_retrieval_rank": rank,
            }
            for rank in range(1, 4)
        ],
    ]
    steps = [
        {
            **_chunk(f"step-{offset}", content),
            "chunk_index": 637 + offset,
            "page_number": 105,
            "section_id": f"step-section-{offset}",
            "type": ["text"],
        }
        for offset, content in enumerate(
            (
                "۱. محاسبه همسایگی و شمارش نقاط نزدیک",
                "۲. تعیین نقاط هسته‌ای",
                "اگر تعداد همسایه‌ها کافی باشد نقطه هسته‌ای است.",
                "۳. تشکیل خوشه‌ها از نقاط هسته‌ای و مرزی",
            ),
            1,
        )
    ]

    class Database:
        def rpc(self, _name, payload):
            is_heading = payload["p_chunk_index"] == 637
            assert payload["p_allow_forward_section_transition"] is is_heading
            data = steps if is_heading else []
            return SimpleNamespace(execute=lambda: SimpleNamespace(data=data))

    monkeypatch.setattr(retrieval, "oracle", Database())
    monkeypatch.setitem(retrieval.appConfig, "neighbor_expansion_max_chunks", 2)
    monkeypatch.setitem(
        retrieval.appConfig,
        "neighbor_heading_expansion_max_chunks",
        4,
    )

    expanded = retrieval._expand_with_neighbors(
        parents,
        radius=1,
        max_total_chunks=8,
    )

    assert [chunk["id"] for chunk in expanded[:5]] == [
        "heading",
        "step-1",
        "step-2",
        "step-3",
        "step-4",
    ]
    assert all(chunk.get("_heading_continuation") for chunk in expanded[1:5])


def test_context_group_expansion_reserves_space_when_base_budget_is_full(
    monkeypatch,
):
    parents = [_chunk(f"parent-{index}") for index in range(4)]
    related = {
        **_chunk("related-image"),
        "chunk_index": 8,
        "_original_query_chunk_id": "parent-0",
        "_relation_role": "anchor",
        "_relation_reason": "MULTIMODAL_ANCHOR",
        "_relation_score": 1.0,
        "_context_group_id": "group-1",
    }

    class Database:
        def rpc(self, _name, _payload):
            return SimpleNamespace(execute=lambda: SimpleNamespace(data=[related]))

    monkeypatch.setattr(retrieval, "oracle", Database())
    monkeypatch.setitem(retrieval.appConfig, "context_group_expansion_enabled", True)
    monkeypatch.setitem(retrieval.appConfig, "context_group_min_link_score", 0.65)
    monkeypatch.setitem(retrieval.appConfig, "context_group_max_expansion_chunks", 2)

    expanded = retrieval._expand_with_context_groups(
        parents,
        max_total_chunks=4,
    )

    assert [chunk["id"] for chunk in expanded] == [
        "parent-0",
        "related-image",
        "parent-1",
        "parent-2",
    ]
    assert expanded[1]["_is_context_group_member"] is True


def test_parent_expansion_batches_links_and_collapses_shared_parent(monkeypatch):
    children = [
        {
            **_chunk("child-1", "first child"),
            "parent_chunk_id": "parent-1",
            "_retrieval_rank": 0,
        },
        {
            **_chunk("child-2", "second child"),
            "parent_chunk_id": "parent-1",
            "_retrieval_rank": 1,
        },
        {**_chunk("standalone"), "_retrieval_rank": 2},
    ]
    parent = {
        **_chunk("parent-1", "first child\n\nsecond child"),
        "page_number": 4,
        "original_content": {
            "is_parent_chunk": True,
            "child_chunk_ids": ["child-1", "child-2"],
            "child_count": 2,
        },
    }
    calls = []

    class Database:
        def rpc(self, name, payload):
            calls.append((name, payload))
            rows = [
                {**parent, "_retrieved_child_id": "child-1"},
                {**parent, "_retrieved_child_id": "child-2"},
            ]
            return SimpleNamespace(execute=lambda: SimpleNamespace(data=rows))

    monkeypatch.setattr(retrieval, "oracle", Database())

    expanded = retrieval._expand_with_parents(
        children,
        max_total_chunks=3,
        max_parent_expansions=2,
    )

    assert calls == [
        (
            "get_parent_chunks_for_children",
            {"p_chunk_ids": ["child-1", "child-2"]},
        )
    ]
    assert [chunk["id"] for chunk in expanded] == ["parent-1", "standalone"]
    assert expanded[0]["_is_parent_context"] is True
    assert expanded[0]["_retrieved_child_id"] == "child-1"
    assert expanded[0]["_retrieved_child_ids"] == ["child-1", "child-2"]
    assert expanded[0]["_parent_hit_count"] == 2
    assert expanded[0]["_parent_child_count"] == 2
    assert expanded[0]["_parent_match_ratio"] == 1.0


def test_parent_expansion_rejects_mismatched_or_unmarked_parent(monkeypatch):
    child = {
        **_chunk("child-1"),
        "parent_chunk_id": "expected-parent",
    }

    class Database:
        def rpc(self, _name, _payload):
            invalid = {
                **_chunk("wrong-parent", "untrusted expanded content"),
                "_retrieved_child_id": "child-1",
                "original_content": {"is_parent_chunk": True},
            }
            return SimpleNamespace(execute=lambda: SimpleNamespace(data=[invalid]))

    monkeypatch.setattr(retrieval, "oracle", Database())

    assert retrieval._expand_with_parents([child], max_total_chunks=4) == [child]


def test_parent_expansion_requires_configured_child_coverage(monkeypatch):
    children = [
        {
            **_chunk("child-1"),
            "parent_chunk_id": "parent-1",
            "_reranker_score": 0.91,
        },
        {
            **_chunk("child-2"),
            "parent_chunk_id": "parent-1",
            "_reranker_score": 0.83,
        },
    ]
    parent = {
        **_chunk("parent-1", "all three children"),
        "original_content": {
            "is_parent_chunk": True,
            "child_chunk_ids": ["child-1", "child-2", "child-3"],
            "child_count": 3,
        },
    }

    class Database:
        def __init__(self, returned_child_ids):
            self.returned_child_ids = returned_child_ids

        def rpc(self, _name, _payload):
            rows = [
                {**parent, "_retrieved_child_id": child_id}
                for child_id in self.returned_child_ids
            ]
            return SimpleNamespace(execute=lambda: SimpleNamespace(data=rows))

    monkeypatch.setattr(retrieval, "oracle", Database(["child-1"]))
    assert retrieval._expand_with_parents(
        children[:1],
        min_child_ratio=0.4,
    ) == children[:1]

    monkeypatch.setattr(retrieval, "oracle", Database(["child-1", "child-2"]))
    expanded = retrieval._expand_with_parents(
        children,
        min_child_ratio=0.4,
    )
    assert [chunk["id"] for chunk in expanded] == ["parent-1"]
    assert expanded[0]["_parent_match_ratio"] == pytest.approx(2 / 3)
    assert expanded[0]["_reranker_score"] == 0.91


def test_final_context_budget_prioritizes_anchor_and_preserves_display_order():
    chunks = [
        {
            **_chunk("before", "one two three"),
            "_is_neighbor": True,
            "_parent_rank": 0,
        },
        {
            **_chunk("parent", "one two three four five six"),
            "_is_parent_context": True,
            "_parent_rank": 0,
        },
        {
            **_chunk("lower", "one two"),
            "_retrieval_rank": 1,
        },
    ]

    selected = retrieval._apply_context_token_budget(
        chunks,
        max_total_chunks=3,
        token_budget=58,
        framing_token_reserve=24,
        safety_factor=1.0,
        token_counter=lambda text: len(text.split()),
    )

    # The parent anchor costs 30 including metadata overhead. The neighbor
    # would cost 27 and fits next; the lower-ranked anchor no longer fits.
    assert [chunk["id"] for chunk in selected] == ["before", "parent"]
    assert selected[1]["_context_token_count"] == 30
