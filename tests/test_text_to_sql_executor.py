from __future__ import annotations

import datetime
import decimal

import pytest

from src.rag.retrieval.text_to_sql.executor import (
    _binds_for_sql,
    _collapse_citations,
    _execute_compiled,
    _rows_from_cursor,
)
from src.rag.retrieval.text_to_sql.models import CompiledQuery, TextToSQLExecutionError

pytestmark = [pytest.mark.unit, pytest.mark.contract]


class _LOB:
    def __init__(self, value):
        self.value = value

    def read(self):
        return self.value


class _Cursor:
    description = [
        ("TEXT_VALUE",),
        ("INTEGER_VALUE",),
        ("DECIMAL_VALUE",),
        ("DATE_VALUE",),
        ("BINARY_VALUE",),
    ]

    def fetchall(self):
        return [
            (
                _LOB("متن فارسی"),
                decimal.Decimal("12"),
                decimal.Decimal("12.25"),
                datetime.datetime(2026, 8, 13, 12, 30, 45),
                "سلام".encode(),
            )
        ]


def test_rows_from_cursor_are_json_and_renderer_safe():
    rows = _rows_from_cursor(_Cursor())
    assert rows == [
        {
            "TEXT_VALUE": "متن فارسی",
            "INTEGER_VALUE": 12,
            "DECIMAL_VALUE": 12.25,
            "DATE_VALUE": "2026-08-13T12:30:45",
            "BINARY_VALUE": "سلام",
        }
    ]


def test_bind_extraction_does_not_forward_unused_values():
    assert _binds_for_sql(
        "SELECT :required FROM spreadsheet_rows",
        {"required": 1, "unused": 2},
    ) == {"required": 1}


def test_bind_extraction_rejects_missing_values():
    with pytest.raises(TextToSQLExecutionError, match="missing bind values"):
        _binds_for_sql(
            "SELECT :missing FROM spreadsheet_rows",
            {},
        )


def test_join_citations_collapse_both_sources_without_duplicate_ranges():
    citations = _collapse_citations(
        [
            {
                "DOCUMENT_ID": "left-doc",
                "SHEET_NAME": "Left",
                "ROW_NUMBER": 2,
                "RIGHT_DOCUMENT_ID": "right-doc",
                "RIGHT_SHEET_NAME": "Right",
                "RIGHT_ROW_NUMBER": 8,
            },
            {
                "DOCUMENT_ID": "left-doc",
                "SHEET_NAME": "Left",
                "ROW_NUMBER": 2,
                "RIGHT_DOCUMENT_ID": "right-doc",
                "RIGHT_SHEET_NAME": "Right",
                "RIGHT_ROW_NUMBER": 9,
            },
        ]
    )
    assert citations == [
        {
            "document_id": "left-doc",
            "page": 1,
            "sheet": "Left",
            "row_start": 2,
            "row_end": 2,
            "row_ranges": [[2, 2]],
            "matched_rows": 1,
        },
        {
            "document_id": "right-doc",
            "page": 1,
            "sheet": "Right",
            "row_start": 8,
            "row_end": 9,
            "row_ranges": [[8, 9]],
            "matched_rows": 2,
        },
    ]


class _ExecutionCursor:
    def __init__(self):
        self.description = []
        self._rows = []

    def execute(self, sql, _binds):
        if "PROVENANCE_COUNT" in sql:
            self.description = [("TOTAL_COUNT",)]
            self._rows = [(140,)]
        elif "COUNT(*) AS total_count" in sql:
            self.description = [("TOTAL_COUNT",)]
            self._rows = [(250,)]
        elif "provenance" in sql.casefold():
            self.description = [("DOCUMENT_ID",), ("SHEET_NAME",), ("ROW_NUMBER",)]
            self._rows = [("doc", "Sheet", 2)]
        else:
            self.description = [("FIELD_0",)]
            self._rows = [("A",), ("B",), ("sentinel",)]

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


def test_truncated_execution_counts_all_result_rows(monkeypatch):
    from src.config.index import appConfig

    monkeypatch.setitem(appConfig, "text_to_sql_max_rows", 2)
    compiled = CompiledQuery(
        sql="SELECT :result_fetch_limit AS field_0 FROM spreadsheet_rows",
        binds={"result_fetch_limit": 3},
        select_aliases=["value"],
        output_labels={"FIELD_0": "value"},
        requested_limit=2,
        is_aggregate=False,
        count_sql="SELECT COUNT(*) AS total_count FROM spreadsheet_rows",
        provenance_sql=("SELECT :provenance_limit AS provenance FROM spreadsheet_rows"),
        provenance_count_sql=(
            "SELECT COUNT(*) AS total_count, 'PROVENANCE_COUNT' "
            "FROM spreadsheet_rows"
        ),
    )
    compiled.binds["provenance_limit"] = 10

    rows, citations = _execute_compiled(None, _ExecutionCursor(), compiled)

    assert rows == [{"value": "A"}, {"value": "B"}]
    assert compiled.result_truncated is True
    assert compiled.total_result_rows == 250
    assert compiled.matched_source_rows == 140
    assert citations[0]["matched_rows"] == 1
