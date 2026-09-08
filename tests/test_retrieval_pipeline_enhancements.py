import pytest

from src.rag.retrieval.bm25 import BM25Okapi
from src.rag.retrieval.quality import (
    apply_quality_penalty,
    compute_chunk_quality,
    normalize_scores_to_unit_interval,
)
from src.rag.retrieval.reranker import (
    _extract_query_metadata,
    _first_defined,
    _truncate_table_preserving_structure,
    prepare_reranker_text,
)
from src.rag.retrieval.semantic_layer import (
    FanoutPolicy,
    MetricAggregation,
    RelationshipOrigin,
    RelationshipStatus,
    SemanticLayerRegistry,
    SemanticMetric,
    SemanticRelationship,
)
from src.rag.retrieval.text_signals import (
    tokenize_preserving_identifiers,
)

pytestmark = pytest.mark.unit


def test_identifier_tokenization_is_same_for_query_and_document():
    doc_text = "کد سفارش ORD-X9A2048 و شماره سفارش/۱۴۰۳/۲۵ ثبت شد."
    query_text = "پیگیری سفارش/۱۴۰۳/۲۵ کد ORD-X9A2048"

    doc_tokens = tokenize_preserving_identifiers(doc_text)
    query_tokens = tokenize_preserving_identifiers(query_text)

    assert "ord-x9a2048" in doc_tokens
    assert "ord-x9a2048" in query_tokens
    assert "سفارش/1403/25" in doc_tokens
    assert "سفارش/1403/25" in query_tokens


def test_bm25_query_tf_saturation():
    docs = ["ماشین یادگیری عمیق", "سیستم هوش مصنوعی"]
    bm25 = BM25Okapi(docs, k3=8.0)

    score_single = bm25.get_scores("ماشین")[0]
    score_repetitive = bm25.get_scores("ماشین ماشین ماشین ماشین ماشین")[0]

    assert score_repetitive > score_single
    assert score_repetitive < score_single * 4.0


def test_quality_multiplier_backward_compatibility():
    chunk = {
        "text": "این یک متن سالم و معتبر برای تست سیستم کیفیت است.",
        "_rrf_score": 0.0,
    }

    res = compute_chunk_quality(chunk)
    assert "quality_multiplier" in res
    assert "penalty" in res
    assert res["quality_multiplier"] == res["penalty"]

    chunks = [chunk]
    apply_quality_penalty(chunks)
    assert "_quality_multiplier" in chunks[0]
    assert "_quality_penalty" in chunks[0]
    assert chunks[0]["_quality_multiplier"] == chunks[0]["_quality_penalty"]
    assert chunks[0]["_penalized_score"] == 0.0


def test_reranker_zero_rrf_score_handling():
    assert _first_defined(0.0, 0.5) == 0.0
    assert _first_defined(None, 0.5) == 0.5
    assert _first_defined(None, None, default=1.0) == 1.0


def test_prepare_text_never_exceeds_max_chars():
    huge_text = "متن نمونه بسیار طولانی " * 500  # ~12,000 chars
    huge_table = "[TABLE: Doc]\n[SCHEMA] C1 | C2\n" + "\n".join(
        [f"[ROW {i}] V{i} | X{i}" for i in range(300)]
    )
    chunk = {
        "text": huge_text,
        "original_content": {
            "text": huge_text,
            "tables": [huge_table],
        },
        "section_path": "فصل ۱ > بخش ۲",
    }

    prepared = prepare_reranker_text(chunk, max_chars=6000)
    assert len(prepared) <= 6000
    assert "[CONTEXT: فصل ۱ > بخش ۲]" in prepared


def test_markdown_table_truncation_does_not_collapse_to_ellipsis():
    md_table = "| نام | مبلغ |\n|---|---|\n" + "\n".join(
        [f"| مشتری_{i} | {i*1000} |" for i in range(100)]
    )
    truncated = _truncate_table_preserving_structure(md_table, max_chars=500)

    assert len(truncated) <= 500
    assert "| نام | مبلغ |" in truncated
    assert "[…]" in truncated
    assert truncated != "[…]"


def test_html_table_truncation_does_not_collapse_to_ellipsis():
    html_table = (
        "<table><tr><th>شهر</th></tr>"
        + "".join([f"<tr><td>شهر_{i}</td></tr>" for i in range(100)])
        + "</table>"
    )
    truncated = _truncate_table_preserving_structure(html_table, max_chars=400)

    assert len(truncated) <= 400
    assert "<table>" in truncated
    assert "[…]" in truncated
    assert truncated != "[…]"


def test_original_content_text_has_priority():
    chunk = {
        "text": "متن پیش‌فرض خامی",
        "original_content": {
            "text": "متن اصلی و غنی‌شده کانونی",
        },
    }
    prepared = prepare_reranker_text(chunk)
    assert "متن اصلی و غنی‌شده کانونی" in prepared


def test_string_table_payload_is_supported():
    chunk = {
        "text": "عنوان اصلی",
        "original_content": {
            "text": "عنوان اصلی",
            "tables": "[TABLE: Test]\n[ROW 1] Data",  # String payload instead of list
        },
    }
    prepared = prepare_reranker_text(chunk)
    assert "[ROW 1] Data" in prepared


def test_keyword_regex_does_not_match_admin_classification_or_capital():
    m1 = _extract_query_metadata("admin user login")
    m2 = _extract_query_metadata("classification algorithms")
    m3 = _extract_query_metadata("capital city info")

    assert m1["expects_table"] is False
    assert m2["expects_code"] is False
    assert m3["expects_code"] is False  # capital does not match api!


def test_semantic_registry_json_atomic_roundtrip(tmp_path):
    registry = SemanticLayerRegistry(version="v2")
    m = SemanticMetric(
        id="sales_sum",
        label="Total Sales",
        source_id="orders",
        column_id="amount",
        aggregate=MetricAggregation.SUM,
        grain="order",
    )
    r = SemanticRelationship(
        id="orders_to_customers",
        left_source_id="orders",
        right_source_id="customers",
        left_key_ids=["customer_id"],
        right_key_ids=["id"],
        cardinality="N:1",
        status=RelationshipStatus.APPROVED,
        origin=RelationshipOrigin.ADMIN_DEFINED,
        left_grain="order",
        right_grain="customer",
        fanout_policy=FanoutPolicy.SAFE,
    )
    registry.register_metric(m)
    registry.register_relationship(r)

    filepath = str(tmp_path / "registry.json")
    registry.save_to_json(filepath)

    loaded = SemanticLayerRegistry.load_from_json(filepath)
    assert loaded.version == "v2"
    assert loaded.get_metric("sales_sum") is not None
    assert loaded.get_relationship("orders_to_customers") is not None


def test_score_normalization_by_score_type():
    chunks = [
        {"score": 10.0},
        {"score": 0.0},
        {"score": -10.0},
    ]

    norm_logit = normalize_scores_to_unit_interval(
        list(chunks), "score", score_type="cross_encoder_logit"
    )
    assert 0.99 < norm_logit[0]["_normalized_score"] <= 1.0
    assert norm_logit[1]["_normalized_score"] == 0.5
    assert 0.0 <= norm_logit[2]["_normalized_score"] < 0.01

    norm_cos = normalize_scores_to_unit_interval(
        [{"score": 1.0}, {"score": 0.0}, {"score": -1.0}], "score", score_type="cosine"
    )
    assert norm_cos[0]["_normalized_score"] == 1.0
    assert norm_cos[1]["_normalized_score"] == 0.5
    assert norm_cos[2]["_normalized_score"] == 0.0
