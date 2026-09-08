"""Server-sent-event streaming endpoint for project chat responses."""

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from src.config.logging import (
    clear_context,
    get_logger,
    set_project_id,
    set_run_id,
    set_user_id,
)
from src.models.index import MessageCreate, MessageRole
from src.monitoring import metrics
from src.rag.retrieval.index import retrieve_context
from src.routes.access_control import require_project_chat_access
from src.routes.projectRoutes import (
    _invoke_grounded_generation,
    _no_context_response,
    _public_query_error_message,
    _resolve_contextual_query,
    get_project_settings,
)
from src.services.local_identity import get_current_owner_id
from src.services.oracle_db import oracle

logger = get_logger(__name__)
router = APIRouter(tags=["projectRoutes"])


@router.post("/{project_id}/chats/{chat_id}/messages/stream")
async def stream_message(
    project_id: str,
    chat_id: str,
    message: MessageCreate,
    owner_id: str = Depends(get_current_owner_id),
):
    """
    Stream a message response using Server-Sent Events.
    """

    set_project_id(project_id)
    set_user_id(owner_id)
    require_project_chat_access(
        project_id,
        chat_id,
        owner_id,
        database=oracle,
    )

    async def event_generator():
        run_id = str(uuid.uuid4())
        set_project_id(project_id)
        set_user_id(owner_id)
        set_run_id(run_id)
        run_started = time.perf_counter()
        stage_sequence = 0
        citation_count = 0
        metric_recorded = False

        def event_payload(**values):
            nonlocal stage_sequence
            stage_sequence += 1
            return {
                "run_id": run_id,
                "sequence": stage_sequence,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "elapsed_ms": round((time.perf_counter() - run_started) * 1000, 2),
                **values,
            }

        try:
            logger.info("rag_run_started", chat_id=chat_id, run_id=run_id)
            yield (
                "event: status\ndata: "
                + json.dumps(
                    event_payload(
                        status="starting",
                        label="Preparing request",
                        details={
                            "component": "Streaming request handler",
                            "code_file": "src/routes/projectRoutes.py",
                            "checks": [
                                "Validate chat and project context",
                                "Persist the user message",
                                "Initialize the monitored RAG run",
                            ],
                        },
                    )
                )
                + "\n\n"
            )

            # Step 1: Insert user message into database
            message_content = message.content
            user_message_data = oracle.create_owned_chat_message(
                project_id=project_id,
                chat_id=chat_id,
                owner_id=owner_id,
                content=message_content,
                role=MessageRole.USER.value,
            )
            if user_message_data is None:
                logger.error(
                    "message_creation_failed",
                    chat_id=chat_id,
                    reason="no_data_returned",
                )
                yield (
                    "event: error\ndata: "
                    + json.dumps(
                        event_payload(
                            status="failed",
                            label="Saving user message failed",
                            message="Failed to create message",
                        )
                    )
                    + "\n\n"
                )
                return

            current_message_id = user_message_data["id"]
            logger.info(
                "user_message_created", message_id=current_message_id, chat_id=chat_id
            )  # Added: Success log

            # Step 2: Get project retrieval settings
            try:
                project_settings_response = await get_project_settings(
                    project_id,
                    owner_id,
                )
                project_settings = project_settings_response["data"]
            except Exception as e:
                logger.warning(
                    "settings_retrieval_failed_defaulting_to_simple", error=str(e)
                )
                project_settings = {"history_query_rewrite_enabled": False}

            # Step 3: Execute a deterministic RAG flow with real-time stage event streaming
            logger.info(
                "direct_rag_invocation_started",
                chat_id=chat_id,
            )

            rewrite_enabled = bool(
                project_settings.get("history_query_rewrite_enabled", False)
            )
            yield (
                "event: stage\n"
                "data: "
                + json.dumps(
                    event_payload(
                        stage="contextual_query_rewrite",
                        label=(
                            "Resolving the follow-up question from chat history"
                            if rewrite_enabled
                            else "Conversational query rewriting is disabled"
                        ),
                        status="running" if rewrite_enabled else "completed",
                        details={
                            "component": "Conversational query rewriter",
                            "code_file": "src/rag/retrieval/contextual_query.py",
                            "checks": [
                                "Load only recent user and assistant turns",
                                "Resolve pronouns and implicit references without answering",
                                "Preserve language, numbers, identifiers and constraints",
                                "Fall back to the original question on any uncertainty",
                            ],
                            "enabled": rewrite_enabled,
                        },
                    )
                )
                + "\n\n"
            )
            rewrite_task = asyncio.create_task(
                asyncio.to_thread(
                    _resolve_contextual_query,
                    chat_id=chat_id,
                    current_message_id=current_message_id,
                    message_content=message_content,
                    project_settings=project_settings,
                )
            )
            while True:
                try:
                    rewrite_result = await asyncio.wait_for(
                        asyncio.shield(rewrite_task),
                        timeout=10.0,
                    )
                    break
                except asyncio.TimeoutError:
                    yield (
                        "event: heartbeat\n"
                        f"data: {json.dumps({'stage': 'contextual_query_rewrite'})}\n\n"
                    )
            effective_query = rewrite_result.effective_query
            yield (
                "event: stage\n"
                "data: "
                + json.dumps(
                    event_payload(
                        stage="contextual_query_rewrite_completed",
                        label=(
                            "Standalone retrieval question created"
                            if rewrite_result.applied
                            else "Using the original user question"
                        ),
                        status="completed",
                        details={
                            "component": "Conversational query rewriter",
                            "code_file": "src/rag/retrieval/contextual_query.py",
                            "checks": [
                                "Validate structured LLM output",
                                "Reject language or protected-value changes",
                                "Apply the configured confidence threshold",
                            ],
                            "enabled": rewrite_enabled,
                            "rewrite_applied": rewrite_result.applied,
                            "rewrite_reason": rewrite_result.reason,
                            "rewrite_confidence": rewrite_result.confidence,
                            "history_message_count": rewrite_result.history_message_count,
                            "original_query": rewrite_result.original_query,
                            "effective_query": rewrite_result.effective_query,
                            "rewrite_duration_ms": rewrite_result.duration_ms,
                        },
                    )
                )
                + "\n\n"
            )

            loop = asyncio.get_running_loop()
            stage_queue = asyncio.Queue()

            def on_rag_stage(stage_id: str, label: str, details: dict):
                payload = event_payload(
                    stage=stage_id,
                    label=label,
                    details=details,
                    status="running",
                )
                loop.call_soon_threadsafe(stage_queue.put_nowait, payload)

            retrieval_task = asyncio.create_task(
                asyncio.to_thread(
                    retrieve_context,
                    project_id,
                    effective_query,
                    on_rag_stage,
                )
            )

            # Drain stage_queue while retrieval_task runs
            while not retrieval_task.done() or not stage_queue.empty():
                try:
                    stage_payload = await asyncio.wait_for(
                        stage_queue.get(), timeout=0.5
                    )
                    yield ("event: stage\n" f"data: {json.dumps(stage_payload)}\n\n")
                except asyncio.TimeoutError:
                    if not retrieval_task.done():
                        yield (
                            "event: heartbeat\n"
                            f"data: {json.dumps({'stage': 'retrieval'})}\n\n"
                        )

            texts, images, tables, citations = await retrieval_task
            citation_count = len(citations)

            yield (
                "event: stage\n"
                "data: "
                + json.dumps(
                    event_payload(
                        stage="context_ready",
                        label="Grounded context and candidate sources are ready",
                        status="completed",
                        details={
                            "component": "Grounded-context result",
                            "code_file": "src/rag/retrieval/context_builder.py",
                            "checks": [
                                "Verify context payload counts",
                                "Verify citation provenance",
                                "Collect candidate source files for attribution",
                            ],
                            "text_count": len(texts),
                            "table_count": len(tables),
                            "image_count": len(images),
                            "citation_count": citation_count,
                            "source_files": sorted(
                                {
                                    citation.get("filename") or "Unknown Document"
                                    for citation in citations
                                }
                            ),
                            "source_locations": [
                                {
                                    "file": citation.get("filename")
                                    or "Unknown Document",
                                    "page": citation.get("page"),
                                    "sheet": citation.get("sheet"),
                                    "section": citation.get("section"),
                                }
                                for citation in citations[:12]
                            ],
                        },
                    )
                )
                + "\n\n"
            )

            if texts or images or tables:
                yield (
                    "event: stage\n"
                    "data: "
                    + json.dumps(
                        event_payload(
                            stage="llm_generation",
                            label="Synthesizing grounded response with LLM",
                            status="running",
                            details={
                                "component": "Grounded answer generator",
                                "code_file": "src/rag/retrieval/grounded_prompt.py",
                                "checks": [
                                    "Build prompt from retrieved evidence only",
                                    "Preserve table and image context",
                                    "Generate an answer without unsupported claims",
                                ],
                                "text_count": len(texts),
                                "table_count": len(tables),
                                "image_count": len(images),
                            },
                        )
                    )
                    + "\n\n"
                )
                llm_task = asyncio.create_task(
                    asyncio.to_thread(
                        _invoke_grounded_generation,
                        message_content,
                        texts,
                        images,
                        tables,
                        citations,
                        retrieval_query=effective_query,
                    )
                )
                while True:
                    try:
                        full_response, used_citations = await asyncio.wait_for(
                            asyncio.shield(llm_task),
                            timeout=10.0,
                        )
                        break
                    except asyncio.TimeoutError:
                        yield (
                            "event: heartbeat\n"
                            f"data: {json.dumps({'stage': 'generation'})}\n\n"
                        )
            else:
                full_response = _no_context_response(message_content)
                used_citations = []

            citations = used_citations
            citation_count = len(citations)

            yield (
                "event: stage\n"
                "data: "
                + json.dumps(
                    event_payload(
                        stage="citation_attribution",
                        label="Verified sources used by the answer",
                        status="completed",
                        details={
                            "component": "Answer citation attribution",
                            "code_file": "src/rag/retrieval/grounded_prompt.py",
                            "checks": [
                                "Parse model-selected source IDs",
                                "Remove internal attribution markers",
                                "Keep only sources supporting the final answer",
                            ],
                            "used_citation_count": citation_count,
                            "source_locations": [
                                {
                                    "file": citation.get("filename")
                                    or "Unknown Document",
                                    "page": citation.get("page"),
                                    "sheet": citation.get("sheet"),
                                    "section": citation.get("section"),
                                    "chunk_ids": citation.get("chunk_ids", []),
                                }
                                for citation in citations
                            ],
                        },
                    )
                )
                + "\n\n"
            )

            yield (
                "event: token\n" f"data: {json.dumps({'content': full_response})}\n\n"
            )
            logger.info(
                "direct_rag_invocation_completed",
                chat_id=chat_id,
                response_length=len(full_response),
                citations_count=len(citations),
            )

            # Step 6: Insert AI response into database
            ai_message_data = oracle.create_owned_chat_message(
                project_id=project_id,
                chat_id=chat_id,
                owner_id=owner_id,
                content=full_response,
                role=MessageRole.ASSISTANT.value,
                citations=citations,
            )

            if ai_message_data is None:
                logger.error(
                    "ai_response_creation_failed",
                    chat_id=chat_id,
                    reason="no_data_returned",
                )  # Added: Error log
                yield (
                    "event: error\ndata: "
                    + json.dumps(
                        event_payload(
                            status="failed",
                            label="Saving assistant response failed",
                            message="Failed to save AI response",
                        )
                    )
                    + "\n\n"
                )
                return

            logger.info(
                "message_sent_successfully",
                chat_id=chat_id,
                ai_message_id=ai_message_data["id"],
            )  # Added: Success log

            duration = time.perf_counter() - run_started
            metrics.rag_finished(True, duration, citation_count)
            metric_recorded = True
            logger.info(
                "rag_run_completed",
                chat_id=chat_id,
                run_id=run_id,
                duration_ms=round(duration * 1000, 2),
                citations_count=citation_count,
            )
            yield (
                "event: done\ndata: "
                + json.dumps(
                    event_payload(
                        status="completed",
                        label="Response completed",
                        summary={
                            "duration_ms": round(duration * 1000, 2),
                            "citation_count": citation_count,
                            "response_characters": len(full_response),
                        },
                        userMessage=user_message_data,
                        aiMessage=ai_message_data,
                    )
                )
                + "\n\n"
            )

        except Exception as e:
            duration = time.perf_counter() - run_started
            metrics.rag_finished(False, duration, citation_count)
            metric_recorded = True
            logger.error(
                "rag_run_failed",
                chat_id=chat_id,
                run_id=run_id,
                duration_ms=round(duration * 1000, 2),
                error_type=type(e).__name__,
                error=str(e),
                exc_info=True,
            )
            yield (
                "event: error\n"
                "data: "
                + json.dumps(
                    event_payload(
                        status="failed",
                        label="Pipeline failed",
                        message=_public_query_error_message(e),
                    )
                )
                + "\n\n"
            )
        finally:
            if not metric_recorded:
                metrics.rag_finished(
                    False, time.perf_counter() - run_started, citation_count
                )
            clear_context()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
