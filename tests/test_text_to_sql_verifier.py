from __future__ import annotations

import pytest

from src.rag.retrieval.text_to_sql.models import (
    AdHocMetricDef,
    CompiledQuery,
    SQLFilterPlan,
    SQLHavingPlan,
    SQLMetricPlan,
    SQLOrderPlan,
    TextToSQLPlan,
)
from src.rag.retrieval.text_to_sql.verifier import verify_execution_results

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def _compiled(*labels: str) -> CompiledQuery:
    return CompiledQuery(
        sql="SELECT 1 FROM spreadsheet_rows",
        binds={},
        select_aliases=list(labels),
        is_aggregate=True,
        requested_limit=100,
        provenance_count_sql="SELECT COUNT(*) FROM spreadsheet_rows",
    )


def test_verifier_accepts_count_matching_independent_provenance():
    plan = TextToSQLPlan(
        intent="aggregate",
        metrics=[
            SQLMetricPlan(ad_hoc=AdHocMetricDef(operation="count"), alias="Count")
        ],
    )
    compiled = _compiled("Count")
    compiled.matched_source_rows = 3
    compiled.total_result_rows = 1

    result = verify_execution_results(
        plan,
        compiled,
        [{"Count": 3}],
        [{"document_id": "doc-1", "row_start": 1, "row_end": 3}],
    )

    assert result["verified"] is True
    assert all(result["checks"].values())


def test_verifier_rejects_count_that_disagrees_with_provenance():
    plan = TextToSQLPlan(
        intent="aggregate",
        metrics=[
            SQLMetricPlan(ad_hoc=AdHocMetricDef(operation="count"), alias="Count")
        ],
    )
    compiled = _compiled("Count")
    compiled.matched_source_rows = 3
    compiled.total_result_rows = 1

    result = verify_execution_results(
        plan,
        compiled,
        [{"Count": 4}],
        [{"document_id": "doc-1"}],
    )

    assert result["verified"] is False
    assert result["checks"]["count_provenance"] is False


def test_verifier_checks_visible_filters_distinct_and_ordering():
    plan = TextToSQLPlan(
        intent="list",
        select_columns=["Category", "Amount"],
        distinct=True,
        filters=[SQLFilterPlan(column="Category", operator="eq", value="Alpha")],
        order_by=[SQLOrderPlan(column="Amount", direction="desc")],
    )
    compiled = _compiled("Category", "Amount")
    compiled.is_aggregate = False
    compiled.total_result_rows = 3

    result = verify_execution_results(
        plan,
        compiled,
        [
            {"Category": "Alpha", "Amount": 10},
            {"Category": "Beta", "Amount": 20},
            {"Category": "Beta", "Amount": 20},
        ],
    )

    assert result["verified"] is False
    assert result["checks"]["visible_filters"] is False
    assert result["checks"]["distinct"] is False
    assert result["checks"]["ordering"] is False


def test_verifier_checks_having_metric_type_and_provenance():
    plan = TextToSQLPlan(
        intent="aggregate",
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="Amount"),
                alias="Total",
            )
        ],
        group_by=["Category"],
        having=[SQLHavingPlan(metric_alias="Total", operator="gte", value=10)],
    )
    compiled = _compiled("Category", "Total")
    compiled.matched_source_rows = 2
    compiled.total_result_rows = 1

    result = verify_execution_results(
        plan,
        compiled,
        [{"Category": "Alpha", "Total": "not-a-number"}],
        [],
    )

    assert result["verified"] is False
    assert result["checks"]["metric_types"] is False
    assert result["checks"]["having"] is False
    assert result["checks"]["provenance"] is False


def test_verifier_rejects_inconsistent_truncation_metadata():
    plan = TextToSQLPlan(intent="list", select_columns=["Category"])
    compiled = _compiled("Category")
    compiled.is_aggregate = False
    compiled.result_truncated = True
    compiled.total_result_rows = 1

    result = verify_execution_results(plan, compiled, [{"Category": "Alpha"}])

    assert result["verified"] is False
    assert result["checks"]["truncation"] is False


def test_verifier_accepts_null_sum_for_an_empty_source_set():
    plan = TextToSQLPlan(
        intent="aggregate",
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="Amount"),
                alias="Total",
            )
        ],
    )
    compiled = _compiled("Total")
    compiled.matched_source_rows = 0
    compiled.total_result_rows = 1

    result = verify_execution_results(plan, compiled, [{"Total": None}], [])

    assert result["verified"] is True
    assert result["status"] == "empty_result"
    assert "Aggregate input set was empty" in result["warnings"]


def test_renderer_does_not_show_a_blank_metric_for_empty_aggregate():
    from src.rag.retrieval.text_to_sql.renderer import _render_result

    compiled = _compiled("Total")
    compiled.matched_source_rows = 0
    compiled.total_result_rows = 1

    rendered = _render_result(
        "What is the total amount?",
        compiled,
        [{"Total": None}],
        [],
    )

    assert "no matching rows were found" in rendered
    assert "| Total |" not in rendered
