from src.rag.retrieval.context_budget import (
    apply_context_token_budget,
    default_context_token_count,
)
from src.rag.retrieval.context_policy import fusion_weights, similarity_threshold


def test_context_budget_never_admits_an_oversized_first_chunk():
    chunks = [
        {"id": "too-large", "content": "one two three four", "original_content": {}},
        {"id": "fits", "content": "one", "original_content": {}},
    ]

    selected = apply_context_token_budget(
        chunks,
        max_total_chunks=2,
        token_budget=130,
        token_counter=lambda text: len(text.split()),
    )

    assert [chunk["id"] for chunk in selected] == ["fits"]
    assert sum(chunk["_context_token_count"] for chunk in selected) <= 130


def test_context_budget_counts_canonical_structured_table_payload():
    chunks = [
        {
            "id": "table",
            "content": "summary",
            "original_content": {
                "tables": [
                    {
                        "headers": ["نام", "مقدار"],
                        "rows": [["الف", "۱"], ["ب", "۲"]],
                    }
                ]
            },
        }
    ]

    selected = apply_context_token_budget(
        chunks,
        max_total_chunks=1,
        token_budget=132,
        token_counter=lambda text: len(text.split()),
    )

    assert selected == []


def test_default_context_token_estimate_is_script_aware():
    assert default_context_token_count("abcdefghijkl") == 3
    assert default_context_token_count("فارسی") == 3
    assert default_context_token_count("ABCD فارسی") == 4


def test_persian_context_uses_materially_more_of_the_same_budget():
    text = "این یک متن فارسی برای سنجش ظرفیت واقعی پنجره زمینه است"
    legacy_estimate = sum(ord(character) < 128 for character in text) // 4 + sum(
        ord(character) >= 128 for character in text
    )
    improved_estimate = default_context_token_count(text)

    assert improved_estimate < legacy_estimate * 0.7


def test_invalid_context_budget_fails_closed():
    assert (
        apply_context_token_budget(
            [{"id": "chunk", "content": "evidence"}],
            token_budget="invalid",
        )
        == []
    )


def test_context_budget_multiplies_headers_for_relational_sources():
    chunk = {
        "id": "aggregate",
        "content": "total 30",
        "original_content": {
            "relational_citations": [
                {"document_id": "a", "page": 1},
                {"document_id": "b", "page": 1},
                {"document_id": "c", "page": 1},
            ]
        },
    }

    assert apply_context_token_budget(
        [chunk],
        token_budget=25,
        framing_token_reserve=10,
        image_token_reserve=0,
        token_counter=lambda _text: 1,
    ) == []


def test_context_budget_reserves_visual_model_tokens():
    chunk = {
        "id": "figure",
        "content": "caption",
        "original_content": {"images": ["data:image/png;base64,YWJj"]},
    }

    assert apply_context_token_budget(
        [chunk],
        token_budget=50,
        framing_token_reserve=0,
        image_token_reserve=50,
        token_counter=lambda _text: 1,
    ) == []


def test_similarity_threshold_is_clamped_and_invalid_value_is_safe():
    assert similarity_threshold({"similarity_threshold": 0.45}) == 0.45
    assert similarity_threshold({"similarity_threshold": 2}) == 1.0
    assert similarity_threshold({"similarity_threshold": "bad"}) == 0.0


def test_fusion_weights_preserve_explicit_zero_and_normalize():
    assert fusion_weights(
        "conceptual question",
        {"vector_weight": 0, "keyword_weight": 5},
    ) == (0.0, 1.0)
    assert fusion_weights(
        "conceptual question",
        {"vector_weight": 3, "keyword_weight": 1},
    ) == (0.75, 0.25)
