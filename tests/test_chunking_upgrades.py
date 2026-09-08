from __future__ import annotations

import math

import pytest

from src.config.index import appConfig
from src.rag.ingestion.code_chunking import chunk_python_code
from src.rag.ingestion.late_chunking import NoOpLateChunker, get_late_chunker
from src.rag.ingestion.semantic_boundary import (
    SemanticUnit,
    detect_semantic_boundaries,
    plan_semantic_transitions,
)
from src.rag.retrieval.reranker import _compute_final_score, _extract_query_metadata

pytestmark = pytest.mark.unit


def test_code_chunking_python_ast():
    code = """import os

def calculate_total(a, b):
    \"\"\"Calculate total sum.\"\"\"
    return a + b

class OrderService:
    \"\"\"Service for managing orders.\"\"\"
    def process_order(self, order_id):
        return True
"""
    segments = chunk_python_code(
        code, max_tokens=500, count_tokens_fn=lambda t: len(t.split())
    )
    assert len(segments) >= 2
    symbols = {s.symbol for s in segments}
    assert "calculate_total" in symbols
    assert "OrderService" in symbols or "OrderService.process_order" in symbols


def test_code_chunking_fallback():
    non_python = "SELECT * FROM users WHERE age > 30"
    segments = chunk_python_code(
        non_python, max_tokens=500, count_tokens_fn=lambda t: len(t.split())
    )
    assert len(segments) == 1
    assert segments[0].symbol == "<unknown>"


def test_semantic_boundary_gated(monkeypatch):
    paragraphs = [
        "این یک متن نمونه درباره منابع انسانی است.",
        "سیاست‌های مرخصی و حقوق در این بخش آمده است.",
        "امروز در بازار بورس تهران شاخص کل افزایش یافت.",
    ]
    monkeypatch.setitem(appConfig, "semantic_boundary_enabled", False)
    boundaries = detect_semantic_boundaries(
        paragraphs, embed_fn=lambda texts: [[0.1] * 10] * len(texts)
    )
    assert boundaries == []


def test_semantic_transition_plan_detects_topic_shift_and_page_continuity(
    monkeypatch,
):
    monkeypatch.setitem(appConfig, "semantic_boundary_enabled", True)
    units = [
        SemanticUnit(0, "retrieval architecture paragraph", 0, 1),
        SemanticUnit(1, "continued retrieval architecture", 0, 2),
        SemanticUnit(2, "unrelated financial market report", 0, 2),
    ]

    plan = plan_semantic_transitions(
        units,
        lambda _texts: [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
        threshold=0.35,
        page_continuity_threshold=0.8,
    )

    assert plan.page_continuations == {1}
    assert plan.boundaries == {2}
    assert plan.embedded_units == 3
    assert plan.failure_reason is None


def test_semantic_transition_plan_falls_back_when_embedding_fails(monkeypatch):
    monkeypatch.setitem(appConfig, "semantic_boundary_enabled", True)

    plan = plan_semantic_transitions(
        [
            SemanticUnit(0, "first sufficiently long paragraph", 0, 1),
            SemanticUnit(1, "second sufficiently long paragraph", 0, 2),
        ],
        lambda _texts: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    assert not plan.boundaries
    assert not plan.page_continuations
    assert "offline" in plan.failure_reason


def test_semantic_transition_plan_adapts_to_high_similarity_model(monkeypatch):
    monkeypatch.setitem(appConfig, "semantic_boundary_enabled", True)
    monkeypatch.setitem(appConfig, "semantic_boundary_adaptive_enabled", True)
    monkeypatch.setitem(appConfig, "semantic_boundary_adaptive_min_transitions", 5)
    target_similarities = [0.92, 0.93, 0.50, 0.91, 0.94, 0.92]
    angles = [0.0]
    for similarity in target_similarities:
        angles.append(angles[-1] + math.acos(similarity))
    embeddings = [[math.cos(angle), math.sin(angle)] for angle in angles]
    units = [
        SemanticUnit(index, f"paragraph {index}", 0, 1)
        for index in range(len(embeddings))
    ]

    plan = plan_semantic_transitions(units, lambda _texts: embeddings)

    assert plan.calibrated_groups == 1
    assert plan.boundaries == {3}
    assert plan.thresholds_by_group[0][0] > appConfig["semantic_boundary_threshold"]


def test_late_chunking_noop():
    chunker = get_late_chunker()
    assert isinstance(chunker, NoOpLateChunker)
    assert chunker.is_available() is False
    assert chunker.embed_and_chunk("text", [(0, 4)]) == []


def test_type_aware_reranking_score():
    chunk = {
        "content": "جدول فروش محصولات",
        "type": ["table"],
        "_rrf_score": 0.8,
        "section_path": "فصل ۱ > جدول‌ها",
    }
    meta = _extract_query_metadata("جدول فروش محصولات سال ۱۴۰۲")
    assert meta["expects_table"] is True

    score = _compute_final_score(chunk, reranker_score=0.9, query_metadata=meta)
    assert score > 0.6  # Combines cross-encoder + rrf + section_bonus + type_bonus


def test_chunk_policies_in_config():
    assert "table" in appConfig["chunk_policies"]
    assert appConfig["chunk_policies"]["table"]["overlap_tokens"] == 0
    assert appConfig["chunk_policies"]["code"]["overlap_tokens"] == 0
    assert appConfig["semantic_boundary_enabled"] is True
    assert (
        appConfig["semantic_page_continuity_threshold"]
        >= appConfig["semantic_boundary_threshold"]
    )
