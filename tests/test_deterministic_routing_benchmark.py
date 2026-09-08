"""Contract tests for the bilingual deterministic routing benchmark."""

from __future__ import annotations

from collections import Counter

import pytest

from evaluation.deterministic_routing_benchmark import (
    build_routing_benchmark,
    run_routing_benchmark,
)

pytestmark = pytest.mark.unit


def test_routing_benchmark_is_balanced_unique_and_private_data_free():
    records = build_routing_benchmark()

    assert len(records) == 200
    assert Counter(item["language"] for item in records) == {"en": 100, "fa": 100}
    assert Counter(item["expected_path"] for item in records) == {
        "deterministic": 140,
        "llm": 50,
        "reject": 10,
    }
    assert len({item["id"] for item in records}) == len(records)
    assert all(item["id"].startswith(("en-", "fa-")) for item in records)
    assert all("synthetic-" in item["sources"][0]["key"] for item in records)


def test_routing_benchmark_executes_all_records_and_reports_safety_metrics():
    results, aggregate = run_routing_benchmark()

    assert len(results) == aggregate["record_count"] == 200
    assert aggregate["language_counts"] == {"en": 100, "fa": 100}
    assert aggregate["expected_path_counts"] == {
        "deterministic": 140,
        "llm": 50,
        "reject": 10,
    }
    assert aggregate["unsafe_guess_rate"] is not None
    assert aggregate["deterministic_semantic_exact_accuracy"] is not None
    assert aggregate["path_accuracy"] == 1.0
    assert aggregate["deterministic_semantic_exact_accuracy"] == 1.0
    assert aggregate["llm_delegation_recall"] == 1.0
    assert aggregate["unsafe_guess_rate"] == 0.0
    assert aggregate["rejection_accuracy"] == 1.0
    assert aggregate["failure_count"] == 0
