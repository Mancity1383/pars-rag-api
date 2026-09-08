from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.rag.retrieval import index as retrieval_index
from src.rag.retrieval.text_to_sql.catalog import (
    _query_identifier_values,
    _query_value_matches,
    _scope_catalogs_to_query_values,
)
from src.rag.retrieval.text_to_sql.deterministic_planner import _deterministic_plan
from src.rag.retrieval.text_to_sql.models import (
    ColumnRole,
    CompiledQuery,
    SchemaColumn,
    SpreadsheetSource,
)
from src.rag.retrieval.text_to_sql.orchestrator import (
    TextToSQLDependencies,
    retrieve_text_to_sql_chunks,
)

pytestmark = [pytest.mark.unit, pytest.mark.contract]


class CapturingCursor:
    def __init__(self, rows=()):
        self.rows = list(rows)
        self.sql = ""
        self.binds = {}

    def execute(self, sql, binds):
        self.sql = sql
        self.binds = dict(binds)

    def fetchall(self):
        return list(self.rows)

    def close(self):
        pass


class FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor

    def close(self):
        pass


def _enterprise_catalog():
    contract = SchemaColumn(
        normalized="contract number",
        name="Contract Number",
        value_count=10,
        numeric_count=10,
        distinct_count=10,
        total_rows=10,
        semantic_role=ColumnRole.IDENTIFIER,
    )
    supplier = SchemaColumn(
        normalized="supplier",
        name="Supplier",
        value_count=10,
        distinct_count=4,
        total_rows=10,
        semantic_role=ColumnRole.DIMENSION,
    )
    columns = [contract, supplier]
    profiles = {column.normalized: column for column in columns}
    sources = [
        SpreadsheetSource(
            key="source-a",
            document_id="document-a",
            filename="contracts-a.xlsx",
            sheet_name="Contracts",
            table_id="Contracts:1",
            columns=set(profiles),
            profiles=profiles,
        ),
        SpreadsheetSource(
            key="source-b",
            document_id="document-b",
            filename="contracts-b.xlsx",
            sheet_name="Contracts",
            table_id="Contracts:1",
            columns=set(profiles),
            profiles=profiles,
        ),
    ]
    return columns, sources


def test_identifier_lookup_is_exact_parameterized_and_project_scoped():
    columns, sources = _enterprise_catalog()
    del columns
    cursor = CapturingCursor(
        [
            (
                "document-b",
                "Contracts",
                "Contracts:1",
                "contract number",
                "ab-14041000063",
            )
        ]
    )

    matches = _query_value_matches(
        cursor,
        "project-1",
        "What is the supplier for AB-14041000063?",
        sources,
    )

    assert matches == {"source-b": {"contract number": ["ab-14041000063"]}}
    assert "AB-14041000063" not in cursor.sql
    assert cursor.binds == {
        "project_id": "project-1",
        "query_identifier_0": "ab-14041000063",
    }
    assert "r.project_id = :project_id" in cursor.sql


def test_short_bare_numbers_are_not_misclassified_as_identifiers():
    assert _query_identifier_values("sum Amount for year 1403 and threshold 100") == []
    assert _query_identifier_values("contract 14041000063") == ["14041000063"]


def test_value_scope_is_query_local_and_keeps_every_exact_source_match():
    columns, sources = _enterprise_catalog()
    scoped_columns, scoped_sources, scoped_keys = _scope_catalogs_to_query_values(
        columns,
        sources,
        {"source-b": {"contract number": ["14041000063"]}},
    )

    assert scoped_keys == ["source-b"]
    assert [source.key for source in scoped_sources] == ["source-b"]
    scoped_contract = next(
        column for column in scoped_columns if column.normalized == "contract number"
    )
    assert scoped_contract.samples[0] == "14041000063"
    assert sources[1].profiles["contract number"].samples == []

    multi_columns, multi_sources, keys = _scope_catalogs_to_query_values(
        columns,
        sources,
        {
            "source-a": {"contract number": ["14041000063"]},
            "source-b": {"contract number": ["14041000063"]},
        },
    )
    assert keys == ["source-a", "source-b"]
    assert [source.key for source in multi_sources] == ["source-a", "source-b"]
    assert all(
        source.profiles["contract number"].samples[0] == "14041000063"
        for source in multi_sources
    )
    assert multi_columns is not columns


def test_factoid_and_aggregate_plans_use_identifier_as_filter_not_output_or_metric():
    contract = SchemaColumn(
        normalized="شماره قرارداد",
        name="شماره قرارداد",
        value_count=20,
        numeric_count=20,
        distinct_count=10,
        total_rows=20,
        samples=["14041000063"],
    )
    completion_code = SchemaColumn(
        normalized="کد تکمیلکاری",
        name="کد تکمیلکاری",
        value_count=20,
        distinct_count=10,
        total_rows=20,
    )
    amount = SchemaColumn(
        normalized="مبلغ مصرف",
        name="مبلغ مصرف",
        value_count=20,
        numeric_count=20,
        total_rows=20,
        semantic_role=ColumnRole.MEASURE,
    )

    factoid = _deterministic_plan(
        "کد تکمیلکاری برای شماره قرارداد 14041000063 چیست؟",
        [contract, completion_code, amount],
    )
    assert factoid is not None
    assert factoid.intent == "lookup"
    assert factoid.select_columns == ["کد تکمیلکاری"]
    assert factoid.filters[0].column == "شماره قرارداد"

    aggregate = _deterministic_plan(
        "مجموع مبلغ مصرف برای شماره قرارداد 14041000063 چقدر است؟",
        [contract, completion_code, amount],
    )
    assert aggregate is not None
    assert aggregate.intent == "aggregate"
    assert aggregate.metrics[0].ad_hoc.column == "مبلغ مصرف"
    assert aggregate.filters[0].column == "شماره قرارداد"


def test_factoid_cues_remain_fail_closed_without_schema_or_value_grounding():
    columns = [
        SchemaColumn(
            normalized="supplier",
            name="Supplier",
            value_count=10,
            semantic_role=ColumnRole.DIMENSION,
        )
    ]
    assert _deterministic_plan("What is this?", columns) is None
    assert _deterministic_plan("این چیست؟", columns) is None


def test_orchestrator_scopes_planning_and_execution_to_unique_exact_value(monkeypatch):
    from src.config.index import appConfig

    monkeypatch.setitem(appConfig, "text_to_sql_enabled", True)
    monkeypatch.setitem(appConfig, "text_to_sql_deterministic_enabled", True)
    monkeypatch.setitem(appConfig, "text_to_sql_llm_fallback_enabled", False)
    columns, sources = _enterprise_catalog()
    cursor = CapturingCursor()
    seen = {}

    def compile_plan(_project_id, plan, effective_columns, scoped_sources):
        seen["plan"] = plan
        seen["columns"] = effective_columns
        seen["sources"] = scoped_sources
        return CompiledQuery(
            sql="SELECT 1 FROM spreadsheet_rows",
            binds={},
            select_aliases=["Supplier"],
            output_labels={"SUPPLIER": "Supplier"},
            requested_limit=100,
            is_aggregate=False,
        )

    dependencies = TextToSQLDependencies(
        ensure_schema=lambda: None,
        connection_factory=lambda: FakeConnection(cursor),
        fetch_catalogs=lambda *_: (columns, sources),
        resolve_query_values=lambda *_: {
            "source-b": {"contract number": ["ab-14041000063"]}
        },
        route_query=lambda *_: True,
        compile_plan=compile_plan,
        execute=lambda *_: (
            [{"Supplier": "Example Supplier"}],
            [{"document_id": "document-b", "page": 1}],
        ),
        verify=lambda *_: {"verified": True, "status": "verified"},
        render=lambda *_: "Example Supplier",
    )

    chunks = retrieve_text_to_sql_chunks(
        "project-1",
        "What is Supplier for Contract Number AB-14041000063?",
        dependencies=dependencies,
    )

    assert chunks[0]["content"] == "Example Supplier"
    assert seen["plan"].source_keys == ["source-b"]
    assert seen["plan"].select_columns == ["Supplier"]
    assert seen["plan"].filters[0].column == "Contract Number"
    assert [source.key for source in seen["sources"]] == ["source-b"]


def test_orchestrator_never_lets_planner_drop_an_exact_matching_partition(monkeypatch):
    from src.config.index import appConfig

    monkeypatch.setitem(appConfig, "text_to_sql_enabled", True)
    monkeypatch.setitem(appConfig, "text_to_sql_deterministic_enabled", True)
    monkeypatch.setitem(appConfig, "text_to_sql_llm_fallback_enabled", False)
    columns, sources = _enterprise_catalog()
    cursor = CapturingCursor()
    seen = {}

    def compile_plan(_project_id, plan, _effective_columns, scoped_sources):
        seen["source_keys"] = list(plan.source_keys)
        seen["catalog_keys"] = [source.key for source in scoped_sources]
        return CompiledQuery(
            sql="SELECT 1 FROM spreadsheet_rows",
            binds={},
            select_aliases=["Supplier"],
            output_labels={"SUPPLIER": "Supplier"},
            requested_limit=100,
            is_aggregate=False,
        )

    dependencies = TextToSQLDependencies(
        ensure_schema=lambda: None,
        connection_factory=lambda: FakeConnection(cursor),
        fetch_catalogs=lambda *_: (columns, sources),
        resolve_query_values=lambda *_: {
            "source-a": {"contract number": ["ab-14041000063"]},
            "source-b": {"contract number": ["ab-14041000063"]},
        },
        route_query=lambda *_: True,
        compile_plan=compile_plan,
        execute=lambda *_: (
            [{"Supplier": "Example Supplier"}],
            [{"document_id": "document-a", "page": 1}],
        ),
        verify=lambda *_: {"verified": True, "status": "verified"},
        render=lambda *_: "Example Supplier",
    )

    chunks = retrieve_text_to_sql_chunks(
        "project-1",
        "What is Supplier for Contract Number AB-14041000063?",
        dependencies=dependencies,
    )

    assert chunks
    assert seen["source_keys"] == ["source-a", "source-b"]
    assert seen["catalog_keys"] == ["source-a", "source-b"]


def test_context_token_counter_is_provider_independent(monkeypatch):
    seen = {}

    def tokenizer(value, **kwargs):
        seen["value"] = value
        seen.update(kwargs)
        return {"input_ids": [1, 2, 3]}

    embeddings = SimpleNamespace(model=SimpleNamespace(tokenizer=tokenizer))
    monkeypatch.setitem(retrieval_index.openAI, "embeddings", embeddings)

    assert retrieval_index._default_context_token_count("متن طولانی") == 5
    assert seen == {}
