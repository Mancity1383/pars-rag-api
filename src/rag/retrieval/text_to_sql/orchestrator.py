"""Main Text-to-SQL orchestration with explicit dependencies and retry routing."""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.spreadsheet_relational import ensure_spreadsheet_schema
from src.rag.retrieval.llm_text_to_sql_planner import (
    TextToSQLAttemptState,
    compute_canonical_plan_hash,
)
from src.rag.retrieval.text_to_sql.catalog import (
    _fetch_project_catalogs,
    _query_value_matches,
    _schema_for_source_keys,
    _scope_catalogs_to_query_values,
    _source_keys_from_query,
)
from src.rag.retrieval.text_to_sql.compiler import compile_text_to_sql_plan
from src.rag.retrieval.text_to_sql.deterministic.parsing import (
    explicitly_combines_all_sources,
)
from src.rag.retrieval.text_to_sql.deterministic_planner import _deterministic_plan
from src.rag.retrieval.text_to_sql.executor import _execute_compiled
from src.rag.retrieval.text_to_sql.llm_planner import _plan_query
from src.rag.retrieval.text_to_sql.models import (
    TextToSQLClarificationError,
    TextToSQLCompilationError,
    TextToSQLError,
    TextToSQLExecutionError,
    TextToSQLPlan,
    TextToSQLValidationError,
)
from src.rag.retrieval.text_to_sql.plan_validator import (
    canonicalize_plan_filter_values,
    validate_text_to_sql_plan,
)
from src.rag.retrieval.text_to_sql.renderer import (
    _render_result,
    _schema_result_chunk,
    _source_clarification_chunk,
)
from src.rag.retrieval.text_to_sql.router import looks_like_text_to_sql_query
from src.rag.retrieval.text_to_sql.verifier import verify_execution_results
from src.rag.retrieval.text_to_sql_failure_classifier import (
    classify_text_to_sql_failure,
)
from src.services.oracle_db import get_connection

logger = get_logger(__name__)


@dataclass(frozen=True)
class TextToSQLDependencies:
    ensure_schema: Callable[[], None] = ensure_spreadsheet_schema
    connection_factory: Callable[[], Any] = get_connection
    fetch_catalogs: Callable[..., Any] = _fetch_project_catalogs
    resolve_query_values: Callable[..., Any] = _query_value_matches
    route_query: Callable[..., bool] = looks_like_text_to_sql_query
    deterministic_planner: Callable[..., TextToSQLPlan | None] = _deterministic_plan
    llm_planner: Callable[..., TextToSQLPlan] = _plan_query
    validate_plan: Callable[..., None] = validate_text_to_sql_plan
    compile_plan: Callable[..., Any] = compile_text_to_sql_plan
    execute: Callable[..., Any] = _execute_compiled
    verify: Callable[..., dict[str, Any]] = verify_execution_results
    render: Callable[..., str] = _render_result
    render_schema: Callable[..., list[dict[str, Any]]] = _schema_result_chunk
    render_clarification: Callable[..., list[dict[str, Any]]] = (
        _source_clarification_chunk
    )


DEFAULT_DEPENDENCIES = TextToSQLDependencies()


def _create_plan(
    *,
    deps: TextToSQLDependencies,
    attempt: int,
    deterministic_enabled: bool,
    llm_enabled: bool,
    query: str,
    columns: list[Any],
    sources: list[Any],
    previous_plan: TextToSQLPlan | None,
    last_error: str | None,
    project_id: str,
    attempt_state: TextToSQLAttemptState,
) -> tuple[TextToSQLPlan | None, bool]:
    plan = None
    if attempt == 1 and deterministic_enabled:
        plan = deps.deterministic_planner(query, columns, sources)
    if plan is not None:
        return plan, False
    if not llm_enabled:
        return None, False
    planning_columns = _schema_for_source_keys(
        columns,
        sources,
        previous_plan.source_keys if previous_plan else [],
    )
    return (
        deps.llm_planner(
            query,
            planning_columns,
            sources=sources,
            previous_plan=previous_plan,
            error=last_error,
            project_id=project_id,
            attempt_state=attempt_state,
        ),
        True,
    )


def _plan_early_result(
    *,
    deps: TextToSQLDependencies,
    plan: TextToSQLPlan,
    planned_by_llm: bool,
    query: str,
    columns: list[Any],
    sources: list[Any],
    project_id: str,
) -> list[dict[str, Any]] | None:
    if planned_by_llm and appConfig.get("text_to_sql_llm_shadow_mode", False):
        logger.info("text_to_sql_llm_shadow_plan_created", project_id=project_id)
        return []
    if plan.applicability == "not_applicable":
        return []
    if plan.applicability == "needs_clarification" or plan.clarification_required:
        return deps.render_clarification(
            query,
            sources,
            detail=plan.clarification_question,
            reason="needs_clarification",
        )
    minimum = float(appConfig.get("text_to_sql_llm_min_confidence", 0.70))
    if planned_by_llm and plan.confidence < minimum:
        return deps.render_clarification(
            query,
            sources,
            detail=(
                plan.clarification_question
                or "برای اجرای دقیق پرس‌وجوی جدولی، لطفاً ستون‌ها یا شرط موردنظر را دقیق‌تر مشخص کنید."
            ),
            reason="low_confidence",
        )
    if plan.intent == "schema_only":
        effective_columns = _schema_for_source_keys(
            columns,
            sources,
            plan.source_keys,
        )
        return deps.render_schema(query, plan, effective_columns, sources)
    return None


def _execute_plan(
    *,
    deps: TextToSQLDependencies,
    connection: Any,
    cursor: Any,
    project_id: str,
    query: str,
    plan: TextToSQLPlan,
    columns: list[Any],
    sources: list[Any],
    previous_plan: TextToSQLPlan | None,
    planned_by_llm: bool,
    attempt: int,
    started: float,
) -> list[dict[str, Any]]:
    effective_columns = _schema_for_source_keys(
        columns,
        sources,
        plan.source_keys,
    )
    plan, value_resolutions = canonicalize_plan_filter_values(plan, effective_columns)
    if value_resolutions:
        logger.info(
            "text_to_sql_filter_values_canonicalized",
            project_id=project_id,
            resolutions=value_resolutions,
        )
    deps.validate_plan(plan, effective_columns, sources, previous_plan)
    compiled = deps.compile_plan(project_id, plan, effective_columns, sources)
    rows, citations = deps.execute(connection, cursor, compiled)
    verification = deps.verify(plan, compiled, rows, citations)
    if not verification.get("verified", False):
        raise TextToSQLExecutionError(
            "; ".join(verification.get("reasons") or ["Invalid result shape"]),
            error_code="RESULT_VERIFICATION_FAILED",
            retryable=False,
        )

    content = deps.render(query, compiled, rows, citations)
    first_citation = citations[0] if citations else {}
    logger.info(
        "text_to_sql_completed",
        project_id=project_id,
        attempt=attempt,
        result_rows=len(rows),
        verification_status=verification.get("status"),
        elapsed_ms=int((time.monotonic() - started) * 1000),
    )
    audit = {
        "planner": "llm" if planned_by_llm else "deterministic",
        "plan": plan.model_dump(),
        "join_cardinality": compiled.join_cardinality,
        "sql_fingerprint": hashlib.sha256(compiled.sql.encode("utf-8")).hexdigest()[
            :16
        ],
        "bind_names": sorted(compiled.binds),
        "result_rows": rows,
        "total_result_rows": compiled.total_result_rows,
        "result_truncated": compiled.result_truncated,
        "matched_source_rows": compiled.matched_source_rows,
        "verification": verification,
        "value_resolutions": value_resolutions,
    }
    if appConfig.get("text_to_sql_include_sql_metadata", False):
        audit["sql"] = compiled.sql
    return [
        {
            "id": f"text-to-sql-{uuid.uuid4()}",
            "document_id": first_citation.get("document_id"),
            "content": content,
            "page_number": first_citation.get("page", 1),
            "type": ["text", "table", "relational", "calculated", "text-to-sql"],
            "original_content": {
                "text": content,
                "relational_citations": citations,
                "text_to_sql": audit,
            },
            "_relational_priority": 120,
        }
    ]


def _close_quietly(resource: Any) -> None:
    if resource is None:
        return
    try:
        resource.close()
    except Exception as exc:
        logger.debug("text_to_sql_resource_close_failed", error=str(exc))


def retrieve_text_to_sql_chunks(
    project_id: str,
    query: str,
    *,
    allowed_document_ids: list[str] | None = None,
    dependencies: TextToSQLDependencies | None = None,
) -> list[dict[str, Any]]:
    """Run the Text-to-SQL pipeline or return an empty list for RAG fallback."""

    deps = dependencies or DEFAULT_DEPENDENCIES
    started = time.monotonic()
    connection = cursor = None
    try:
        if not appConfig.get("text_to_sql_enabled", True):
            return []
        deterministic_enabled = bool(
            appConfig.get("text_to_sql_deterministic_enabled", False)
        )
        llm_enabled = bool(appConfig.get("text_to_sql_llm_fallback_enabled", True))
        if not deterministic_enabled and not llm_enabled:
            logger.info("text_to_sql_no_planner_enabled", project_id=project_id)
            return []

        deps.ensure_schema()
        connection = deps.connection_factory()
        cursor = connection.cursor()
        columns, sources = deps.fetch_catalogs(cursor, project_id)
        if allowed_document_ids is not None:
            allowed = {str(document_id) for document_id in allowed_document_ids}
            if not allowed:
                return []
            sources = [
                source for source in sources if str(source.document_id) in allowed
            ]
            columns = _schema_for_source_keys(
                columns,
                sources,
                [source.key for source in sources],
            )
        if not columns or not deps.route_query(query, columns):
            reason = (
                "empty_spreadsheet_schema"
                if not columns
                else "no_schema_grounded_analytical_intent"
            )
            logger.info(
                "text_to_sql_route_rejected", project_id=project_id, reason=reason
            )
            return []

        value_scoped_source_keys: list[str] = []
        if not explicitly_combines_all_sources(query, sources):
            explicit_source_keys = _source_keys_from_query(query, sources)
            value_lookup_sources = (
                [source for source in sources if source.key in explicit_source_keys]
                if len(explicit_source_keys) == 1
                else sources
            )
            value_matches = deps.resolve_query_values(
                cursor,
                project_id,
                query,
                value_lookup_sources,
            )
            columns, sources, value_scoped_source_keys = (
                _scope_catalogs_to_query_values(
                    columns,
                    value_lookup_sources,
                    value_matches,
                )
            )
            if value_scoped_source_keys:
                logger.info(
                    "text_to_sql_exact_value_source_scoped",
                    project_id=project_id,
                    source_keys=value_scoped_source_keys,
                    source_count=len(value_scoped_source_keys),
                )

        max_attempts = max(1, int(appConfig.get("text_to_sql_max_attempts", 2)))
        previous_plan = None
        last_error = None
        attempted_hashes: set[str] = set()
        attempt_state = TextToSQLAttemptState()

        for attempt in range(1, max_attempts + 1):
            plan = None
            try:
                plan, planned_by_llm = _create_plan(
                    deps=deps,
                    attempt=attempt,
                    deterministic_enabled=deterministic_enabled,
                    llm_enabled=llm_enabled,
                    query=query,
                    columns=columns,
                    sources=sources,
                    previous_plan=previous_plan,
                    last_error=last_error,
                    project_id=project_id,
                    attempt_state=attempt_state,
                )
                if plan is None:
                    return []
                if value_scoped_source_keys and not plan.joins:
                    plan = plan.model_copy(deep=True)
                    plan.source_keys = list(value_scoped_source_keys)
                    plan.combine_sources = False
                logger.info(
                    "text_to_sql_plan_ready",
                    project_id=project_id,
                    attempt=attempt,
                    planner="llm" if planned_by_llm else "deterministic",
                    applicability=plan.applicability,
                    intent=plan.intent,
                    confidence=plan.confidence,
                )
                early = _plan_early_result(
                    deps=deps,
                    plan=plan,
                    planned_by_llm=planned_by_llm,
                    query=query,
                    columns=columns,
                    sources=sources,
                    project_id=project_id,
                )
                if early is not None:
                    return early

                plan_hash = compute_canonical_plan_hash(plan)
                if plan_hash in attempted_hashes:
                    logger.warning(
                        "text_to_sql_duplicate_plan_blocked",
                        attempt=attempt,
                        plan_hash=plan_hash[:12],
                    )
                    return []
                attempted_hashes.add(plan_hash)
                return _execute_plan(
                    deps=deps,
                    connection=connection,
                    cursor=cursor,
                    project_id=project_id,
                    query=query,
                    plan=plan,
                    columns=columns,
                    sources=sources,
                    previous_plan=previous_plan,
                    planned_by_llm=planned_by_llm,
                    attempt=attempt,
                    started=started,
                )
            except TextToSQLClarificationError as exc:
                matching = [
                    source
                    for source in sources
                    if not exc.choices
                    or source.key in exc.choices
                    or source.filename in exc.choices
                ]
                return deps.render_clarification(
                    query,
                    matching or sources,
                    detail=exc.message,
                    reason=exc.reason,
                )
            except (TextToSQLValidationError, TextToSQLCompilationError) as exc:
                disposition = classify_text_to_sql_failure(exc)
                logger.warning(
                    "text_to_sql_plan_attempt_failed",
                    project_id=project_id,
                    attempt=attempt,
                    error_code=exc.error_code,
                    error=exc.message,
                    retryable=exc.retryable,
                    repairable=disposition.repairable,
                    plan_hash=(
                        compute_canonical_plan_hash(plan)[:12]
                        if plan is not None
                        else None
                    ),
                )
                if disposition.requires_clarification:
                    return deps.render_clarification(
                        query,
                        sources,
                        detail=disposition.message,
                        reason=disposition.reason.value,
                    )
                previous_plan = plan
                last_error = f"{exc.error_code}: {exc.message}"
                if (
                    not llm_enabled
                    or not disposition.repairable
                    or not exc.retryable
                    or attempt >= max_attempts
                ):
                    logger.warning(
                        "text_to_sql_fallback_after_plan_failure",
                        project_id=project_id,
                        attempt=attempt,
                        error_code=exc.error_code,
                    )
                    return []
            except TextToSQLExecutionError as exc:
                logger.error(
                    "text_to_sql_execution_stopped",
                    attempt=attempt,
                    error_code=exc.error_code,
                    error=exc.message,
                )
                return []
            except TextToSQLError as exc:
                logger.warning(
                    "text_to_sql_structured_error",
                    attempt=attempt,
                    error_code=exc.error_code,
                    error=exc.message,
                )
                return []
            except Exception as exc:
                logger.exception(
                    "text_to_sql_unexpected_failure",
                    attempt=attempt,
                    error=str(exc)[:1000],
                )
                return []
        return []
    except Exception as exc:
        logger.warning(
            "text_to_sql_fallback_to_other_retrieval",
            project_id=project_id,
            error=str(exc)[:1000],
            exc_info=True,
        )
        return []
    finally:
        _close_quietly(cursor)
        _close_quietly(connection)
