from __future__ import annotations

import pytest

from evaluation.metrics import (
    aggregate_metrics,
    character_error_rate,
    detection_metrics,
    evaluate_record,
    identifier_grounding,
    numeric_grounding,
    rouge_l,
    table_cell_accuracy,
    word_error_rate,
)

pytestmark = [pytest.mark.eval, pytest.mark.unit]


@pytest.mark.persian
def test_rouge_l_persian_and_english():
    assert rouge_l("فشار مخزن ۱۲ بار است", "فشار مخزن ۱۲ بار است") == pytest.approx(1.0)
    assert rouge_l("فشار مخزن ۱۲ بار است", "فشار ۱۲ بار است") > 0.7
    assert rouge_l("The pressure is 12 bar.", "The pressure is 12 bar.") == pytest.approx(1.0)
    assert rouge_l("completely unrelated text", "The pressure is 12 bar.") == pytest.approx(0.0)
    assert rouge_l("", "reference") == 0.0
    assert rouge_l("answer", "") is None


@pytest.mark.persian
def test_ocr_metrics_normalize_arabic_persian_codepoint_variants():
    reference = "کدام قطعه دارای شماره ۱۲۳ است"
    prediction = "كدام قطعه دارای شماره ۱۲۳ است"

    assert character_error_rate(reference, prediction) == pytest.approx(0.0)
    assert word_error_rate(reference, prediction) == pytest.approx(0.0)


def test_ocr_metrics_penalize_word_deletion():
    reference = "alpha beta gamma"
    prediction = "alpha gamma"

    assert word_error_rate(reference, prediction) == pytest.approx(1 / 3)
    assert character_error_rate(reference, prediction) > 0.0


def test_table_accuracy_penalizes_shifted_or_missing_cells():
    expected = [["ID", "Accuracy", "Error"], ["M-7", "80%", "20%"]]
    exact = [["ID", "Accuracy", "Error"], ["M-7", "80%", "20%"]]
    shifted = [["ID", "Accuracy", "Error"], ["M-7", "20%"]]

    assert table_cell_accuracy(expected, exact) == 1.0
    assert table_cell_accuracy(expected, shifted) < 1.0


def test_image_detection_metrics_deduplicate_repeated_crops():
    precision, recall = detection_metrics(
        ["figure-1", "figure-2"],
        ["figure-1", "figure-1", "unwanted-crop"],
    )

    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)


def test_numeric_grounding_accepts_explicit_deterministic_difference_only_when_enabled():
    contexts = [
        "initial value: 1500",
        "final value: 1420",
    ]

    assert numeric_grounding(
        "The difference is 80.",
        contexts,
        allow_derivations=True,
    ) == pytest.approx(1.0)
    assert numeric_grounding(
        "The difference is 80.",
        contexts,
        allow_derivations=False,
    ) == pytest.approx(0.0)
    assert numeric_grounding(
        "The difference is 79.",
        contexts,
        allow_derivations=True,
    ) == pytest.approx(0.0)


def test_numeric_grounding_supports_thousand_separators():
    assert numeric_grounding("Total is 1,250,000.", ["Total: 1250000."]) == pytest.approx(1.0)
    assert numeric_grounding("Total is 1250000.", ["Total: 1,250,000."]) == pytest.approx(1.0)
    assert numeric_grounding("قیمت ۱,۵۰۰,۰۰۰ ریال است.", ["قیمت 1500000 ریال"]) == pytest.approx(1.0)


def test_numeric_grounding_supports_multiplication_and_percentage_derivation():
    contexts = ["Quantity: 50", "Price: 100", "Total: 200"]
    assert numeric_grounding("Total revenue is 5000.", contexts, allow_derivations=True) == pytest.approx(1.0)
    assert numeric_grounding("Share is 25%.", contexts, allow_derivations=True) == pytest.approx(1.0)


def test_identifier_grounding_is_language_independent():
    assert identifier_grounding(
        "برای ZX-104 فولاد S355 ثبت شده است.",
        ["Part ID: ZX-104; Material: S355 steel"],
    ) == pytest.approx(1.0)
    assert identifier_grounding(
        "برای ZX-999 فولاد S355 ثبت شده است.",
        ["Part ID: ZX-104; Material: S355 steel"],
    ) == pytest.approx(0.5)


def test_record_exposes_preprocessing_and_reranker_metrics():
    result = evaluate_record(
        {
            "id": "component-signals",
            "question": "value?",
            "reference_answer": "value is 10",
            "generated_answer": "value is 10",
            "retrieved_contexts": ["value is 10"],
            "expected_sources": ["relevant"],
            "retrieved_sources": ["relevant", "noise"],
            "answerable": True,
            "signals": {
                "ocr_reference": "مقدار ۱۰",
                "ocr_prediction": "مقدار ۱۰",
                "expected_table": [["value"], ["10"]],
                "extracted_table": [["value"], ["10"]],
                "expected_images": ["figure"],
                "detected_images": ["figure"],
                "base_retrieved_sources": ["noise", "relevant"],
                "latency_ms": 120,
            },
        }
    )

    assert result["ocr_cer"] == pytest.approx(0.0)
    assert result["ocr_wer"] == pytest.approx(0.0)
    assert result["table_cell_accuracy"] == pytest.approx(1.0)
    assert result["image_precision"] == pytest.approx(1.0)
    assert result["image_recall"] == pytest.approx(1.0)
    assert result["reranker_ndcg_delta"] > 0.0
    assert result["latency_ms"] == 120


def test_latency_aggregate_reports_interpolated_p50_and_p95():
    aggregate = aggregate_metrics(
        [
            {"latency_ms": 100.0},
            {"latency_ms": 200.0},
            {"latency_ms": 300.0},
        ]
    )

    assert aggregate["latency_min_ms"] == pytest.approx(100.0)
    assert aggregate["latency_avg_ms"] == pytest.approx(200.0)
    assert aggregate["latency_p50_ms"] == pytest.approx(200.0)
    assert aggregate["latency_p90_ms"] == pytest.approx(280.0)
    assert aggregate["latency_p95_ms"] == pytest.approx(290.0)
    assert aggregate["latency_max_ms"] == pytest.approx(300.0)


def test_source_ranking_metrics_computes_map_at_k():
    from evaluation.metrics import source_ranking_metrics

    # Perfect ranking: relevant at rank 1 and 2
    metrics = source_ranking_metrics(["doc-1", "doc-2"], ["doc-1", "doc-2", "doc-3"], k=5)
    assert metrics["mrr"] == pytest.approx(1.0)
    assert metrics["map_at_k"] == pytest.approx(1.0)
    assert metrics["ndcg_at_k"] == pytest.approx(1.0)

    # Imperfect ranking: rank 1 is noise, rank 2 is relevant
    metrics = source_ranking_metrics(["doc-2"], ["doc-1", "doc-2", "doc-3"], k=5)
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["map_at_k"] == pytest.approx(0.5)
