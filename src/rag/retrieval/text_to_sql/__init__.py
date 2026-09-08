"""Public facade for the modular spreadsheet Text-to-SQL package."""

# ruff: noqa: F401
from __future__ import annotations

from src.rag.retrieval.text_to_sql.catalog import (
    PROJECT_CATALOG_CACHE,
    _fetch_project_catalogs,
    _fetch_semantic_schema,
    _fetch_source_catalog,
    _schema_for_source_keys,
    _schema_prompt,
    _source_keys_from_query,
    _source_prompt,
    invalidate_text_to_sql_catalog,
)
from src.rag.retrieval.text_to_sql.compiler import compile_text_to_sql_plan
from src.rag.retrieval.text_to_sql.deterministic_planner import (
    _deterministic_plan,
    _explicit_order_direction,
    _linked_value_filters,
    _persian_semantic_status,
    _query_limit,
)
from src.rag.retrieval.text_to_sql.executor import _execute_compiled
from src.rag.retrieval.text_to_sql.farsnet_lexicon import (
    FarsNetLexicon,
    FarsNetStats,
    load_farsnet_from_env,
)
from src.rag.retrieval.text_to_sql.llm_planner import (
    _plan_query,
    _planning_messages,
)
from src.rag.retrieval.text_to_sql.models import (
    AdHocMetricDef,
    ColumnRole,
    CompiledQuery,
    SchemaColumn,
    SemanticMetricRef,
    SpreadsheetSource,
    SQLComputedFieldPlan,
    SQLFilterGroupPlan,
    SQLFilterPlan,
    SQLHavingPlan,
    SQLJoinPlan,
    SQLMetricPlan,
    SQLOrderPlan,
    TextToSQLClarificationError,
    TextToSQLCompilationError,
    TextToSQLError,
    TextToSQLExecutionError,
    TextToSQLPlan,
    TextToSQLValidationError,
)
from src.rag.retrieval.text_to_sql.orchestrator import (
    DEFAULT_DEPENDENCIES,
    TextToSQLDependencies,
    retrieve_text_to_sql_chunks,
)
from src.rag.retrieval.text_to_sql.plan_validator import validate_text_to_sql_plan
from src.rag.retrieval.text_to_sql.renderer import (
    _compress_row_numbers,
    _render_result,
    _render_table,
    _schema_result_chunk,
    _source_clarification_chunk,
)
from src.rag.retrieval.text_to_sql.response_parser import (
    parse_text_to_sql_plan as _parse_plan_response,
)
from src.rag.retrieval.text_to_sql.router import (
    RouteDecision,
    RouteDisposition,
    _aggregate_operation,
    _mentioned_columns,
    looks_like_text_to_sql_query,
    route_text_to_sql_query,
)
from src.rag.retrieval.text_to_sql.sql_policy import (
    _NUMBER_WORDS,
    _contains_term,
    _date,
    _decimal,
    _format_compiled_value,
    _literal_span,
    _normalize,
    _oracle_date_literal,
    _quote_ident,
    validate_oracle_read_only_sql,
)
from src.rag.retrieval.text_to_sql.verifier import verify_execution_results

__all__ = [name for name in globals() if not name.startswith("__")]
