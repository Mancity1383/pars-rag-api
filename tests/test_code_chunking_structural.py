from __future__ import annotations

import re

import pytest
from unstructured.documents.elements import ElementMetadata, NarrativeText

from src.config.index import appConfig
from src.rag.ingestion.chunking import chunk_elements_advanced, clean_extracted_code
from src.rag.ingestion.code_chunking import (
    chunk_code,
    chunk_python_code,
    chunk_sql_code,
    detect_code_language,
)

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def _tokens(value: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", value, flags=re.UNICODE))


class _Tokenizer:
    def encode(self, value: str, add_special_tokens: bool = False):
        del add_special_tokens
        return list(range(_tokens(value)))

    def __call__(self, value: str, **_kwargs):
        matches = list(re.finditer(r"\w+|[^\w\s]", value, flags=re.UNICODE))
        return {"offset_mapping": [(match.start(), match.end()) for match in matches]}


def test_python_cast_recursively_splits_oversized_async_method_on_statements():
    source = (
        "import asyncio\n\n"
        "class Worker(BaseWorker):\n"
        "    @trace\n"
        "    async def run(self, records):\n"
        "        total = 0\n"
        + "".join(
            f"        total += normalize(records[{index}])\n" for index in range(18)
        )
        + "        return total\n"
    )

    segments = chunk_python_code(source, max_tokens=38, count_tokens_fn=_tokens)

    assert len(segments) > 2
    assert all(_tokens(segment.code) <= 38 for segment in segments)
    assert all("Worker.run" in segment.symbol for segment in segments)
    assert all("async def run" in (segment.code_context or "") for segment in segments)
    assert all("import asyncio" in segment.imports for segment in segments)
    assert sum(segment.code.count("total +=") for segment in segments) == 18
    assert [segment.start_line for segment in segments] == sorted(
        segment.start_line for segment in segments
    )


def test_python_nested_control_fragments_keep_enclosing_condition_context():
    source = """def select_valid(records):
    if records and len(records) > 3:
        first = normalize(records[0])
        second = normalize(records[1])
        third = normalize(records[2])
        fourth = normalize(records[3])
        fifth = normalize(records[4])
        return [first, second, third, fourth, fifth]
    return []
"""

    segments = chunk_python_code(source, max_tokens=18, count_tokens_fn=_tokens)

    assert len(segments) > 2
    assert all(_tokens(segment.code) <= 18 for segment in segments)
    assert all("def select_valid" in (segment.code_context or "") for segment in segments)
    conditional = [segment for segment in segments if "normalize" in segment.code]
    assert conditional
    assert all(
        "if records and len(records) > 3:" in (segment.code_context or "")
        for segment in conditional
    )


def test_python_nested_symbols_decorators_dependencies_and_module_state_are_retained():
    source = """import decimal

DEFAULT_RATE = decimal.Decimal("0.2")

class Invoice:
    class Calculator:
        @staticmethod
        def total(amount):
            return amount * DEFAULT_RATE
"""

    segments = chunk_python_code(source, max_tokens=200, count_tokens_fn=_tokens)

    assert not any(segment.code.strip() == "import decimal" for segment in segments)
    assert any("DEFAULT_RATE" in segment.code for segment in segments)
    # cAST deliberately keeps a coherent class whole while it fits the budget;
    # nested definitions are still indexed as dependency metadata.
    nested = next(segment for segment in segments if segment.symbol == "Invoice")
    assert "decimal" in " ".join(nested.imports)
    assert "Calculator" in nested.definitions
    assert "DEFAULT_RATE" in nested.references
    assert "Invoice" in nested.structural_path[0]


def test_python_listing_prefix_is_recovered_without_losing_source_context():
    source = """Listing 4: payment validation

@audit
def validate_payment(value):
    return value > 0
"""

    segments = chunk_code(source, 100, _tokens)

    assert len(segments) == 1
    assert segments[0].language == "python"
    assert segments[0].code.startswith("Listing 4")
    assert "Listing: Listing 4" in (segments[0].code_context or "")
    assert segments[0].decorators == ["@audit"]


def test_malformed_python_fallback_is_bounded_and_explicit():
    source = "def broken(:\n" + "\n".join(
        f"    result_{index} = call({index})" for index in range(30)
    )

    segments = chunk_code(source, 24, _tokens, language_hint="python")

    assert len(segments) > 1
    assert all(_tokens(segment.code) <= 24 for segment in segments)
    assert all(segment.is_fallback for segment in segments)
    assert {segment.parse_status for segment in segments} == {"syntax_error"}


def test_code_language_detection_prefers_fence_and_filename_hints():
    assert detect_code_language("SELECT * FROM users") == "sql"
    assert detect_code_language("```python\nprint('SELECT FROM')\n```") == "python"
    assert detect_code_language("value = 1", "module.py") == "python"
    assert detect_code_language("value", "warehouse.sql") == "sql"


def test_code_cleaning_preserves_indentation_and_mixed_script_identifiers():
    source = "def محاسبهValue(مبلغAmount):\n    return مبلغAmount + 1"

    cleaned = clean_extracted_code(source)

    assert cleaned == source


def test_sql_tokenizer_splits_statements_but_not_semicolons_inside_literals():
    source = """-- first query
SELECT 'a;b' AS value FROM dual;
UPDATE users SET note = 'x;y' WHERE id = 7;
"""

    segments = chunk_sql_code(source, 100, _tokens, dialect="oracle")

    assert len(segments) == 2
    assert "-- first query" in segments[0].code
    assert "'a;b'" in segments[0].code
    assert "'x;y'" in segments[1].code
    assert [segment.node_type for segment in segments] == ["Select", "Update"]


def test_sql_ctes_have_structural_retrieval_metadata():
    source = """WITH sales AS (
  SELECT customer_id, SUM(amount) AS total
  FROM orders
  GROUP BY customer_id
), ranked AS (
  SELECT customer_id, total,
         ROW_NUMBER() OVER (ORDER BY total DESC) AS rn
  FROM sales
)
SELECT customer_id, total FROM ranked WHERE rn <= 10;
"""

    segments = chunk_sql_code(source, 30, _tokens, dialect="oracle")

    assert len(segments) >= 3
    assert all(_tokens(segment.code) <= 30 for segment in segments)
    sales = next(segment for segment in segments if segment.symbol.startswith("sales"))
    ranked = next(
        segment for segment in segments if segment.symbol.startswith("ranked")
    )
    assert sales.sql_tables == ["orders"]
    assert "sales" in ranked.sql_tables
    assert "SUM" in sales.sql_functions
    assert "customer_id" in " ".join(sales.sql_columns)
    assert "CTE:sales" in sales.structural_path
    assert "Reads tables: orders" in (sales.code_context or "")
    assert "WITH sales AS" in sales.code
    assert "SELECT * FROM sales" in sales.code
    assert "WITH ranked AS" in ranked.code
    assert "SELECT * FROM ranked" in ranked.code


def test_oversized_sql_select_splits_projection_groups_with_hard_budget():
    projections = ",\n".join(
        f"SUM(CASE WHEN status = '{index}' THEN amount ELSE 0 END) AS metric_{index}"
        for index in range(12)
    )
    source = f"SELECT\n{projections}\nFROM ledger GROUP BY account_id;"

    segments = chunk_sql_code(source, 42, _tokens, dialect="oracle")

    assert len(segments) > 2
    assert all(_tokens(segment.code) <= 42 for segment in segments)
    assert all(segment.language == "sql" for segment in segments)
    assert all("ledger" in segment.sql_tables for segment in segments)
    assert {output for segment in segments for output in segment.sql_outputs} >= {
        "metric_0",
        "metric_11",
    }
    assert all(not segment.source_exact for segment in segments)


def test_sql_create_view_exposes_target_and_source_dependencies():
    segments = chunk_sql_code(
        "CREATE VIEW active_users AS SELECT id FROM users WHERE active = 1;",
        100,
        _tokens,
        dialect="oracle",
    )

    assert segments[0].symbol == "active_users"
    assert segments[0].definitions == ["active_users"]
    assert segments[0].sql_targets == ["active_users"]
    assert segments[0].sql_tables == ["users"]
    assert segments[0].sql_columns == ["id", "active"]


def test_chunking_pipeline_persists_python_and_sql_metadata(monkeypatch):
    monkeypatch.setitem(appConfig, "ast_code_chunking_enabled", True)
    tokenizer = _Tokenizer()
    python_metadata = ElementMetadata(page_number=2, filename="service.py")
    sql_metadata = ElementMetadata(page_number=3, filename="report.sql")
    elements = [
        NarrativeText(
            "def calculate(value):\n    return normalize(value)",
            metadata=python_metadata,
        ),
        NarrativeText(
            "SELECT customer_id, SUM(amount) total FROM orders GROUP BY customer_id;",
            metadata=sql_metadata,
        ),
    ]

    chunks, metrics = chunk_elements_advanced(
        elements,
        tokenizer=tokenizer,
        max_tokens=64,
        overlap_tokens=0,
    )

    python_chunk = next(
        chunk for chunk in chunks if chunk.metadata.code_language == "python"
    )
    sql_chunk = next(chunk for chunk in chunks if chunk.metadata.code_language == "sql")
    assert python_chunk.metadata.code_symbol == "calculate"
    assert "normalize" in python_chunk.metadata.code_calls
    assert sql_chunk.metadata.sql_tables == ["orders"]
    assert "customer_id" in sql_chunk.metadata.sql_outputs
    assert metrics["content_types"] == {"code": 2}


def test_oracle_procedure_is_not_split_at_internal_semicolons():
    source = """CREATE OR REPLACE PROCEDURE refresh_orders AS
BEGIN
  UPDATE orders SET status = 'ready' WHERE status = 'new';
  INSERT INTO audit_log(event_name) VALUES ('orders;refreshed');
END;
"""

    segments = chunk_sql_code(source, 200, _tokens, dialect="oracle")

    assert len(segments) == 1
    assert segments[0].symbol == "refresh_orders"
    assert segments[0].node_type == "ProceduralBlock"
    assert segments[0].parse_status == "procedural_partial_ast"
    assert "orders" in segments[0].sql_targets
    assert "audit_log" in segments[0].sql_targets
    assert "'orders;refreshed'" in segments[0].code
