from __future__ import annotations

import pytest

from src.rag.retrieval.text_to_sql import (
    AdHocMetricDef,
    CompiledQuery,
    SQLMetricPlan,
    TextToSQLDependencies,
    TextToSQLPlan,
    TextToSQLValidationError,
    retrieve_text_to_sql_chunks,
)

pytestmark = [pytest.mark.unit, pytest.mark.contract]


class FakeCursor:
    def close(self):
        pass


class FakeConnection:
    def cursor(self):
        return FakeCursor()

    def close(self):
        pass


def test_orchestrator_uses_injected_dependencies_without_patch_paths(
    generic_columns,
    generic_sources,
):
    plan = TextToSQLPlan(
        intent="aggregate",
        source_keys=["source_a"],
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="Amount"),
                alias="Total",
            )
        ],
        confidence=1,
    )
    compiled = CompiledQuery(
        sql="SELECT 1 FROM spreadsheet_rows",
        binds={},
        select_aliases=["Total"],
        output_labels={"METRIC_0": "Total"},
        requested_limit=100,
        is_aggregate=True,
    )
    dependencies = TextToSQLDependencies(
        ensure_schema=lambda: None,
        connection_factory=FakeConnection,
        fetch_catalogs=lambda *_: (generic_columns, generic_sources),
        route_query=lambda *_: True,
        deterministic_planner=lambda *_: plan,
        llm_planner=lambda *_args, **_kwargs: plan,
        validate_plan=lambda *_: None,
        compile_plan=lambda *_: compiled,
        execute=lambda *_: (
            [{"Total": 30}],
            [{"document_id": "document-a", "page": 1}],
        ),
        verify=lambda *_: {"verified": True, "status": "verified"},
        render=lambda *_: "rendered",
        render_clarification=lambda *_args, **_kwargs: [],
    )
    chunks = retrieve_text_to_sql_chunks(
        "project",
        "sum Amount in dataset-a.xlsx",
        dependencies=dependencies,
    )
    assert len(chunks) == 1
    assert chunks[0]["content"] == "rendered"
    assert chunks[0]["original_content"]["text_to_sql"]["planner"] == "deterministic"


def test_allowed_document_ids_scope_catalog_before_planning(
    generic_columns,
    generic_sources,
    monkeypatch,
):
    from src.config.index import appConfig

    monkeypatch.setitem(appConfig, "text_to_sql_enabled", True)
    monkeypatch.setitem(appConfig, "text_to_sql_deterministic_enabled", True)
    monkeypatch.setitem(appConfig, "text_to_sql_llm_fallback_enabled", False)
    seen = {}
    plan = TextToSQLPlan(
        intent="aggregate",
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="Amount"),
                alias="Total",
            )
        ],
        confidence=1,
    )
    compiled = CompiledQuery(
        sql="SELECT 1 FROM spreadsheet_rows",
        binds={},
        select_aliases=["Total"],
        output_labels={"METRIC_0": "Total"},
        requested_limit=100,
        is_aggregate=True,
    )

    def planner(_query, columns, sources):
        seen["columns"] = columns
        seen["sources"] = sources
        return plan

    dependencies = TextToSQLDependencies(
        ensure_schema=lambda: None,
        connection_factory=FakeConnection,
        fetch_catalogs=lambda *_: (generic_columns, generic_sources),
        resolve_query_values=lambda *_: [],
        route_query=lambda *_: True,
        deterministic_planner=planner,
        llm_planner=lambda *_args, **_kwargs: plan,
        validate_plan=lambda *_: None,
        compile_plan=lambda *_: compiled,
        execute=lambda *_: (
            [{"Total": 10}],
            [{"document_id": "document-a", "page": 1}],
        ),
        verify=lambda *_: {"verified": True, "status": "verified"},
        render=lambda *_: "scoped",
        render_clarification=lambda *_args, **_kwargs: [],
    )

    chunks = retrieve_text_to_sql_chunks(
        "project",
        "sum Amount",
        allowed_document_ids=["document-a"],
        dependencies=dependencies,
    )

    assert chunks
    assert [source.document_id for source in seen["sources"]] == ["document-a"]
    assert {column.normalized for column in seen["columns"]} <= generic_sources[
        0
    ].columns


def test_validation_failure_triggers_one_real_repair(
    generic_columns,
    generic_sources,
    monkeypatch,
):
    monkeypatch.setitem(
        __import__("src.config.index", fromlist=["appConfig"]).appConfig,
        "text_to_sql_max_attempts",
        2,
    )
    first = TextToSQLPlan(
        intent="aggregate",
        source_keys=["source_a"],
        metrics=[
            SQLMetricPlan(ad_hoc=AdHocMetricDef(operation="count"), alias="Count")
        ],
        confidence=1,
    )
    second = first.model_copy(deep=True)
    second.metrics[0].alias = "Repaired Count"
    calls = {"planner": 0, "validator": 0}

    def llm_planner(*_args, **_kwargs):
        calls["planner"] += 1
        return first if calls["planner"] == 1 else second

    def validator(*_args):
        calls["validator"] += 1
        if calls["validator"] == 1:
            raise TextToSQLValidationError(
                "repairable",
                error_code="TEST_REPAIR",
                retryable=True,
            )

    compiled = CompiledQuery(
        sql="SELECT 1 FROM spreadsheet_rows",
        binds={},
        select_aliases=["Count"],
        output_labels={"METRIC_0": "Count"},
        requested_limit=100,
        is_aggregate=True,
    )
    dependencies = TextToSQLDependencies(
        ensure_schema=lambda: None,
        connection_factory=FakeConnection,
        fetch_catalogs=lambda *_: (generic_columns, generic_sources),
        route_query=lambda *_: True,
        deterministic_planner=lambda *_: None,
        llm_planner=llm_planner,
        validate_plan=validator,
        compile_plan=lambda *_: compiled,
        execute=lambda *_: ([{"Count": 4}], []),
        verify=lambda *_: {"verified": True, "status": "verified"},
        render=lambda *_: "ok",
        render_clarification=lambda *_args, **_kwargs: [],
    )
    chunks = retrieve_text_to_sql_chunks(
        "project",
        "count rows in dataset-a.xlsx",
        dependencies=dependencies,
    )
    assert chunks
    assert calls == {"planner": 2, "validator": 2}


def test_disabled_text_to_sql_does_not_open_oracle(monkeypatch):
    from src.config.index import appConfig

    monkeypatch.setitem(appConfig, "text_to_sql_enabled", False)
    calls = {"schema": 0, "connection": 0}

    def ensure_schema():
        calls["schema"] += 1

    def connection_factory():
        calls["connection"] += 1
        return FakeConnection()

    dependencies = TextToSQLDependencies(
        ensure_schema=ensure_schema,
        connection_factory=connection_factory,
    )
    assert (
        retrieve_text_to_sql_chunks(
            "project",
            "sum Amount",
            dependencies=dependencies,
        )
        == []
    )
    assert calls == {"schema": 0, "connection": 0}


def test_schema_only_plan_renders_catalog_without_compiling_or_executing(
    generic_columns,
    generic_sources,
    monkeypatch,
):
    from src.config.index import appConfig

    monkeypatch.setitem(appConfig, "text_to_sql_enabled", True)
    monkeypatch.setitem(appConfig, "text_to_sql_deterministic_enabled", False)
    monkeypatch.setitem(appConfig, "text_to_sql_llm_fallback_enabled", True)
    plan = TextToSQLPlan(
        intent="schema_only",
        source_keys=["source_a"],
        confidence=1,
    )
    calls = {"compile": 0, "execute": 0}

    def compile_plan(*_args):
        calls["compile"] += 1
        pytest.fail("schema-only requests must not compile row-level SQL")

    def execute(*_args):
        calls["execute"] += 1
        pytest.fail("schema-only requests must not execute row-level SQL")

    dependencies = TextToSQLDependencies(
        ensure_schema=lambda: None,
        connection_factory=FakeConnection,
        fetch_catalogs=lambda *_: (generic_columns, generic_sources),
        route_query=lambda *_: True,
        deterministic_planner=lambda *_: None,
        llm_planner=lambda *_args, **_kwargs: plan,
        validate_plan=lambda *_: None,
        compile_plan=compile_plan,
        execute=execute,
    )

    chunks = retrieve_text_to_sql_chunks(
        "project",
        "What columns exist in dataset-a.xlsx?",
        dependencies=dependencies,
    )

    assert calls == {"compile": 0, "execute": 0}
    assert len(chunks) == 1
    assert chunks[0]["original_content"]["text_to_sql"]["schema_only"] is True
    assert "Amount" in chunks[0]["content"]
    assert chunks[0]["document_id"] == "document-a"


def test_llm_planner_receives_project_scope_and_shared_attempt_state(
    generic_columns,
    generic_sources,
    monkeypatch,
):
    from src.config.index import appConfig

    monkeypatch.setitem(appConfig, "text_to_sql_enabled", True)
    monkeypatch.setitem(appConfig, "text_to_sql_deterministic_enabled", False)
    monkeypatch.setitem(appConfig, "text_to_sql_llm_fallback_enabled", True)
    monkeypatch.setitem(appConfig, "text_to_sql_llm_shadow_mode", False)
    seen = {}
    plan = TextToSQLPlan(
        intent="aggregate",
        source_keys=["source_a"],
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="Amount"),
                alias="Total",
            )
        ],
        confidence=1,
    )

    def planner(*_args, **kwargs):
        seen.update(kwargs)
        return plan

    compiled = CompiledQuery(
        sql="SELECT 1 FROM spreadsheet_rows",
        binds={},
        select_aliases=["Total"],
        output_labels={"METRIC_0": "Total"},
        requested_limit=100,
        is_aggregate=True,
    )
    dependencies = TextToSQLDependencies(
        ensure_schema=lambda: None,
        connection_factory=FakeConnection,
        fetch_catalogs=lambda *_: (generic_columns, generic_sources),
        route_query=lambda *_: True,
        deterministic_planner=lambda *_: pytest.fail(
            "disabled deterministic planner must not be called"
        ),
        llm_planner=planner,
        validate_plan=lambda *_: None,
        compile_plan=lambda *_: compiled,
        execute=lambda *_: ([{"Total": 30}], []),
        verify=lambda *_: {"verified": True, "status": "verified"},
        render=lambda *_: "ok",
        render_clarification=lambda *_args, **_kwargs: [],
    )

    chunks = retrieve_text_to_sql_chunks(
        "project-scope",
        "sum Amount",
        dependencies=dependencies,
    )
    assert chunks
    assert seen["project_id"] == "project-scope"
    assert seen["attempt_state"] is not None
