"""Unit and contract tests for LLM Text-to-SQL Planner."""

import json
from types import SimpleNamespace

import pytest

from src.rag.retrieval.llm_text_to_sql_planner import (
    LLMTextToSQLPlanner,
    PlannerStatus,
    TextToSQLAttemptState,
    _parse_plan_response,
    compute_canonical_plan_hash,
)
from src.rag.retrieval.text_to_sql import (
    AdHocMetricDef,
    SQLFilterPlan,
    SQLMetricPlan,
    SQLOrderPlan,
    TextToSQLPlan,
)

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_parser_extracts_plan_from_explanatory_markdown_response():
    payload = TextToSQLPlan(intent="aggregate", confidence=0.9).model_dump()
    response = (
        "Here is the semantic query plan:\n\n```json\n"
        + json.dumps(payload)
        + "\n```\nThis plan uses only schema identifiers."
    )

    plan = _parse_plan_response(SimpleNamespace(content=response))

    assert plan.intent == "aggregate"
    assert plan.confidence == 0.9


def test_parser_handles_provider_content_blocks_with_surrounding_prose():
    payload = TextToSQLPlan(intent="list", limit=7).model_dump()
    response = [
        {"type": "text", "text": "Planner output follows:"},
        {"type": "text", "text": json.dumps(payload)},
    ]

    assert _parse_plan_response(response).limit == 7


def test_parser_rejects_nested_metric_from_truncated_outer_plan():
    truncated = (
        '{"applicability":"applicable","intent":"aggregate","metrics":['
        '{"ad_hoc":{"operation":"sum","column":"Amount"},"alias":"Total"}'
    )

    with pytest.raises(ValueError, match="outer JSON may be truncated"):
        _parse_plan_response(SimpleNamespace(content=truncated))


def test_parser_rejects_multiple_complete_plans_in_one_response():
    first = TextToSQLPlan(intent="list", limit=5).model_dump_json()
    second = TextToSQLPlan(intent="list", limit=10).model_dump_json()

    with pytest.raises(ValueError, match="multiple complete query plans"):
        _parse_plan_response(f"{first}\n{second}")


def test_canonical_hash_normalization_case_and_commutative_filters():
    plan1 = TextToSQLPlan(
        select_columns=["Category Name", "Record Number"],
        group_by=["Category Name"],
        filters=[SQLFilterPlan(column="Status", operator="eq", value="Archived")],
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="Measured Value")
            )
        ],
        order_by=[SQLOrderPlan(column="Measured Value", direction="desc")],
    )

    plan2 = TextToSQLPlan(
        select_columns=["category name", "record number"],
        group_by=["category name"],
        filters=[SQLFilterPlan(column="status", operator="eq", value="archived")],
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="measured value")
            )
        ],
        order_by=[SQLOrderPlan(column="measured value", direction="desc")],
    )

    hash1 = compute_canonical_plan_hash(plan1)
    hash2 = compute_canonical_plan_hash(plan2)
    assert (
        hash1 == hash2
    ), "Canonical plan hash must be identical regardless of case for identical plans"


def test_canonical_hash_select_columns_order_sensitive():
    plan1 = TextToSQLPlan(
        select_columns=["Category Name", "Record Number"],
    )
    plan2 = TextToSQLPlan(
        select_columns=["Record Number", "Category Name"],
    )

    hash1 = compute_canonical_plan_hash(plan1)
    hash2 = compute_canonical_plan_hash(plan2)
    assert (
        hash1 != hash2
    ), "select_columns projection order must be order-sensitive in canonical hash"


def test_semaphore_timeout_does_not_burn_attempts():
    state = TextToSQLAttemptState()
    planner = LLMTextToSQLPlanner()

    from src.rag.retrieval.llm_text_to_sql_planner import _PLANNER_SEMAPHORE

    permits = []
    while True:
        acquired = _PLANNER_SEMAPHORE.acquire(blocking=False)
        if not acquired:
            break
        permits.append(True)

    try:
        from src.config.index import appConfig

        appConfig["text_to_sql_llm_queue_timeout_seconds"] = 0.05

        result = planner.create_plan("test query", {}, state)
        assert result.status == PlannerStatus.SEMAPHORE_TIMEOUT
        assert (
            state.planner_attempts == 0
        ), "Semaphore acquire timeout must NOT burn planner attempts"
    finally:
        for _ in permits:
            _PLANNER_SEMAPHORE.release()


def test_planner_uses_one_provider_call_and_preserves_status_filter():
    payload = TextToSQLPlan(
        intent="aggregate",
        confidence=0.95,
        filters=[SQLFilterPlan(column="وضعیت", operator="eq", value="بایگانی شده")],
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="مقدار اندازه‌گیری"),
                alias="مجموع مقدار اندازه‌گیری",
            )
        ],
    ).model_dump()

    class FakeLLM:
        def __init__(self):
            self.calls = 0

        def with_config(self, _config):
            return self

        def invoke(self, _messages, **_kwargs):
            self.calls += 1
            return SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))

    planner = LLMTextToSQLPlanner()
    fake = FakeLLM()
    planner.chat_llm = fake
    result = planner.create_plan(
        "مجموع مقدار اندازه‌گیری ردیف‌های بایگانی‌شده چقدر است؟",
        {
            "columns": [
                {"name": "مقدار اندازه‌گیری", "dominant_type": "number"},
                {
                    "name": "وضعیت",
                    "dominant_type": "text",
                    "sanitized_samples": ["بایگانی شده", "فعال"],
                },
            ]
        },
        TextToSQLAttemptState(),
    )

    assert result.status == PlannerStatus.SUCCESS
    assert result.plan.filters[0].value == "بایگانی شده"
    assert fake.calls == 1
