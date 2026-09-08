from __future__ import annotations

import pytest

from src.rag.retrieval.semantic_layer import (
    GLOBAL_SEMANTIC_REGISTRY,
    FanoutPolicy,
    RelationshipStatus,
    SemanticRelationship,
)
from src.rag.retrieval.text_to_sql import (
    AdHocMetricDef,
    SpreadsheetSource,
    SQLFilterPlan,
    SQLJoinPlan,
    SQLMetricPlan,
    SQLOrderPlan,
    TextToSQLClarificationError,
    TextToSQLPlan,
    compile_text_to_sql_plan,
    validate_oracle_read_only_sql,
)

pytestmark = pytest.mark.unit


def test_values_are_binds_and_limit_is_compiled(generic_columns):
    payload = "Alpha' OR 1=1 --"
    plan = TextToSQLPlan(
        intent="list",
        select_columns=["Record Key", "Category"],
        filters=[SQLFilterPlan(column="Category", value=payload)],
        order_by=[SQLOrderPlan(column="Record Key")],
        limit=5,
        confidence=1,
    )
    compiled = compile_text_to_sql_plan("project", plan, generic_columns, [])
    assert payload not in compiled.sql
    assert payload.casefold() in compiled.binds.values()
    assert compiled.binds["result_fetch_limit"] == 6
    assert "q.row_number ASC NULLS LAST" in compiled.sql
    assert "DBMS_LOB.SUBSTR(c.value_text," in compiled.sql
    assert "THEN c.value_text END" not in compiled.sql
    # Local pivot refs are unqualified (c0_raw); _prefixed_refs binds them to
    # the q alias used first by p and then reused by the enriched query block.
    assert "enriched AS (SELECT q.* FROM p q)" in compiled.sql
    assert "q.c0_raw AS field_0" in compiled.sql
    assert "q.c1_raw AS field_1" in compiled.sql
    assert " FROM enriched q" in compiled.sql
    validate_oracle_read_only_sql(compiled.sql)


def test_configured_row_ceiling_is_applied_inside_compiled_sql(
    monkeypatch,
    generic_columns,
):
    from src.config.index import appConfig

    monkeypatch.setitem(appConfig, "text_to_sql_max_rows", 3)
    monkeypatch.setitem(appConfig, "text_to_sql_provenance_rows_per_result", 7)
    plan = TextToSQLPlan(
        intent="list",
        select_columns=["Record Key"],
        limit=5000,
        confidence=1,
    )

    compiled = compile_text_to_sql_plan("project", plan, generic_columns, [])

    assert compiled.requested_limit == 3
    assert compiled.binds["result_fetch_limit"] == 4
    assert compiled.binds["provenance_limit"] == 21


def test_duplicate_output_aliases_are_rejected(generic_columns):
    plan = TextToSQLPlan(
        intent="aggregate",
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="Amount"),
                alias="Result",
            ),
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="avg", column="Amount"),
                alias="result",
            ),
        ],
        confidence=1,
    )

    with pytest.raises(Exception, match="aliases must be unique"):
        compile_text_to_sql_plan("project", plan, generic_columns, [])


def test_output_alias_cannot_shadow_physical_column(generic_columns):
    plan = TextToSQLPlan(
        intent="aggregate",
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="Amount"),
                alias="Category",
            )
        ],
        confidence=1,
    )

    with pytest.raises(Exception, match="conflict with physical columns"):
        compile_text_to_sql_plan("project", plan, generic_columns, [])


def test_source_scope_uses_document_sheet_and_table(generic_columns, generic_sources):
    plan = TextToSQLPlan(
        intent="list",
        source_keys=["source_a"],
        select_columns=["Category"],
        confidence=1,
    )
    compiled = compile_text_to_sql_plan(
        "project",
        plan,
        generic_columns,
        generic_sources,
    )
    assert compiled.binds["source_document_0"] == "document-a"
    assert compiled.binds["source_sheet_0"] == "Data"
    assert compiled.binds["source_table_0"] == "table-a"
    assert "r.sheet_name = :source_sheet_0" in compiled.sql
    assert (
        "NVL(r.table_id, '__DEFAULT_TABLE__') = NVL(:source_table_0, '__DEFAULT_TABLE__')"
        in compiled.sql
    )


def test_empty_plan_source_keys_stay_within_authorized_catalog(
    generic_columns,
    generic_sources,
):
    plan = TextToSQLPlan(
        intent="list",
        select_columns=["Category"],
        confidence=1,
    )

    compiled = compile_text_to_sql_plan(
        "project",
        plan,
        generic_columns,
        [generic_sources[0]],
    )

    assert compiled.binds["source_document_0"] == "document-a"
    assert compiled.binds["source_sheet_0"] == "Data"
    assert "r.document_id = :source_document_0" in compiled.sql


def test_group_and_metric_order_use_real_output_aliases(generic_columns):
    plan = TextToSQLPlan(
        intent="aggregate",
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="sum", column="Amount"),
                alias="Total Amount",
            )
        ],
        group_by=["Category"],
        order_by=[SQLOrderPlan(column="Total Amount", direction="desc")],
        confidence=1,
    )
    compiled = compile_text_to_sql_plan("project", plan, generic_columns, [])
    assert "AS group_0" in compiled.sql
    assert "AS metric_0" in compiled.sql
    assert "ORDER BY metric_0 DESC NULLS LAST" in compiled.sql
    assert "qualified_groups AS" in compiled.provenance_sql
    assert "IS NULL AND g.group_0 IS NULL" in compiled.provenance_sql


def test_join_uses_separate_source_ctes(generic_columns):
    left = SpreadsheetSource(
        key="left_source",
        document_id="left-doc",
        filename="left.xlsx",
        sheet_name="Left",
        table_id="left-table",
        columns={"record key", "amount"},
        profiles={
            c.normalized: c
            for c in generic_columns
            if c.normalized in {"record key", "amount"}
        },
    )
    right = SpreadsheetSource(
        key="right_source",
        document_id="right-doc",
        filename="right.xlsx",
        sheet_name="Right",
        table_id="right-table",
        columns={"record key", "category"},
        profiles={
            c.normalized: c
            for c in generic_columns
            if c.normalized in {"record key", "category"}
        },
    )
    GLOBAL_SEMANTIC_REGISTRY.relationships["rel"] = SemanticRelationship(
        id="rel",
        left_source_id="left_source",
        right_source_id="right_source",
        left_key_ids=["record key"],
        right_key_ids=["record key"],
        cardinality="1:N",
        status=RelationshipStatus.APPROVED,
        left_grain="record",
        right_grain="record",
        fanout_policy=FanoutPolicy.SAFE,
    )
    plan = TextToSQLPlan(
        intent="aggregate",
        joins=[SQLJoinPlan(relationship_id="rel")],
        metrics=[
            SQLMetricPlan(
                ad_hoc=AdHocMetricDef(operation="count"),
                alias="Row Count",
            )
        ],
        group_by=["Amount"],
        confidence=1,
    )
    compiled = compile_text_to_sql_plan(
        "project",
        plan,
        generic_columns,
        [left, right],
    )
    assert "left_p AS" in compiled.sql
    assert "right_p AS" in compiled.sql
    assert "JOIN right_p" in compiled.sql
    assert "enriched AS (SELECT q.* FROM joined q)" in compiled.sql
    assert "q.l_c" in compiled.sql
    assert " FROM enriched q" in compiled.sql
    assert compiled.join_cardinality == "one-to-many"


def test_many_to_many_is_not_guessed(generic_columns):
    left = SpreadsheetSource(
        "left",
        "d1",
        "a.xlsx",
        "A",
        "",
        {"record key"},
        {"record key": generic_columns[0]},
    )
    right = SpreadsheetSource(
        "right",
        "d2",
        "b.xlsx",
        "B",
        "",
        {"record key"},
        {"record key": generic_columns[0]},
    )
    GLOBAL_SEMANTIC_REGISTRY.relationships["m2m"] = SemanticRelationship(
        id="m2m",
        left_source_id="left",
        right_source_id="right",
        left_key_ids=["record key"],
        right_key_ids=["record key"],
        cardinality="N:N",
        status=RelationshipStatus.APPROVED,
        left_grain="row",
        right_grain="row",
        fanout_policy=FanoutPolicy.FORBIDDEN,
    )
    plan = TextToSQLPlan(
        intent="aggregate",
        joins=[SQLJoinPlan(relationship_id="m2m")],
        metrics=[
            SQLMetricPlan(ad_hoc=AdHocMetricDef(operation="count"), alias="Count")
        ],
        confidence=1,
    )
    with pytest.raises(TextToSQLClarificationError):
        compile_text_to_sql_plan("project", plan, generic_columns, [left, right])
