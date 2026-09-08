from pathlib import Path

import pytest

from evaluation.text_to_sql_benchmark import (
    load_planner_benchmark,
    run_planner_benchmark,
    score_plan,
)
from src.rag.retrieval.text_to_sql import (
    AdHocMetricDef,
    SQLFilterPlan,
    SQLHavingPlan,
    SQLMetricPlan,
    TextToSQLPlan,
)

pytestmark = [pytest.mark.unit, pytest.mark.eval]

DATASET = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "datasets"
    / "text_to_sql_planner_heldout.json"
)


def test_planner_benchmark_is_multilingual_cross_domain_and_nontrivial():
    records = load_planner_benchmark(DATASET)
    assert len(records) >= 24
    assert {"fa", "en", "mixed"} <= {record["language"] for record in records}
    assert len({record["domain"] for record in records}) >= 10
    assert any("joins" in record["expected"] for record in records)
    assert any("having" in record["expected"] for record in records)


def test_capability_scorer_uses_only_explicit_expected_fields():
    plan = TextToSQLPlan(
        intent="aggregate",
        metrics=[
            SQLMetricPlan(ad_hoc=AdHocMetricDef(operation="avg", column="amount"))
        ],
        filters=[SQLFilterPlan(column="status", value="Active")],
        limit=17,
        confidence=1,
    )
    score = score_plan(
        plan,
        {
            "intent": "aggregate",
            "metrics": [["avg", "amount"]],
            "filters": [["status", "eq", "active", None]],
        },
    )
    assert score["exact"]
    assert score["score"] == 1


def test_capability_scorer_uses_current_having_metric_alias():
    plan = TextToSQLPlan(
        intent="aggregate",
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="amount"),
                alias="sum_amount",
            )
        ],
        having=[
            SQLHavingPlan(
                metric_alias="sum_amount",
                operator="gt",
                value=1000,
            )
        ],
        confidence=1,
    )

    score = score_plan(
        plan,
        {"having": [["sum_amount", "gt", 1000.0, None]]},
    )

    assert score["exact"]


def test_benchmark_records_invalid_plans_instead_of_hiding_failures():
    records = load_planner_benchmark(DATASET)[:2]

    def invalid_planner(*_args):
        return TextToSQLPlan(
            intent="aggregate",
            metrics=[
                SQLMetricPlan(
                    ad_hoc=AdHocMetricDef(operation="avg", column="missing")
                )
            ],
            confidence=1,
        )

    results, aggregate = run_planner_benchmark(
        records,
        planner=invalid_planner,
    )
    assert aggregate["valid_plan_rate"] == 0
    assert aggregate["exact_accuracy"] == 0
    assert all(result["error"] for result in results)


def test_benchmark_aborts_and_does_not_score_infrastructure_failures():
    records = load_planner_benchmark(DATASET)[:8]

    def disconnected(*_args):
        raise ConnectionError("API connection error")

    results, aggregate = run_planner_benchmark(
        records,
        planner=disconnected,
    )
    assert len(results) == 3
    assert aggregate["status"] == "incomplete"
    assert aggregate["evaluated_records"] == 0
    assert aggregate["exact_accuracy"] is None


def test_benchmark_loader_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text(
        '[{"id":"x","query":"q","schema":[{"name":"a"}],'
        '"expected":{"intent":"list"}},'
        '{"id":"x","query":"q2","schema":[{"name":"b"}],'
        '"expected":{"intent":"list"}}]',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate benchmark id"):
        load_planner_benchmark(path)


def test_text_to_sql_release_gate_has_machine_actionable_thresholds():
    from evaluation.scripts.run_text_to_sql_benchmark import (
        RELEASE_THRESHOLDS,
        _parse_thresholds,
    )

    assert RELEASE_THRESHOLDS["exact_accuracy"] == 0.80
    assert _parse_thresholds(["valid_plan_rate=0.99"]) == {
        "valid_plan_rate": 0.99
    }
