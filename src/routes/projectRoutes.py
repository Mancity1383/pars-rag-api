"""Chat generation and streaming routes for projects."""

from typing import Dict, List

from fastapi import APIRouter, Depends, HTTPException

from src.config.index import appConfig
from src.config.logging import (
    get_logger,
    set_project_id,
    set_user_id,
)
from src.models.index import (
    MessageCreate,
    MessageRole,
)
from src.monitoring import metrics
from src.rag.retrieval.contextual_query import rewrite_query_from_history
from src.rag.retrieval.grounded_prompt import (
    prepare_prompt_and_invoke_llm_with_citations,
)
from src.rag.retrieval.index import retrieve_context
from src.routes.access_control import require_project_chat_access
from src.routes.project_admin_routes import (
    create_project as create_project,
)
from src.routes.project_admin_routes import (
    delete_project as delete_project,
)
from src.routes.project_admin_routes import (
    get_project as get_project,
)
from src.routes.project_admin_routes import (
    get_project_chats as get_project_chats,
)
from src.routes.project_admin_routes import (
    get_project_settings as get_project_settings,
)
from src.routes.project_admin_routes import (
    get_projects as get_projects,
)
from src.routes.project_admin_routes import (
    router as project_admin_router,
)
from src.routes.project_admin_routes import (
    run_retrieval_playground as run_retrieval_playground,
)
from src.routes.project_admin_routes import (
    update_project_settings as update_project_settings,
)
from src.services.llm import openAI
from src.services.local_identity import get_current_owner_id
from src.services.oracle_db import oracle
from src.utils.api_serialization import public_record

logger = get_logger(__name__)

router = APIRouter(tags=["projectRoutes"])
router.include_router(project_admin_router)


def _no_context_response(user_query: str) -> str:
    if any("\u0600" <= character <= "\u06ff" for character in user_query or ""):
        return "اطلاعاتی در این زمینه در مستندات ارائه‌شده یافت نشد."
    return "No relevant information was found in the uploaded documents."


def _invoke_grounded_generation(
    user_query: str,
    texts: list[str],
    images: list[str],
    tables: list[str],
    citations: list[dict],
    *,
    retrieval_query: str | None = None,
) -> tuple[str, list[dict]]:
    """Invoke grounded generation with the process-wide runtime dependencies."""

    kwargs = {
        "user_query": user_query,
        "texts": texts,
        "images": images,
        "tables": tables,
        "citations": citations,
        "llm_registry": openAI,
        "config": appConfig,
    }
    if retrieval_query and retrieval_query != user_query:
        kwargs["retrieval_query"] = retrieval_query
    return prepare_prompt_and_invoke_llm_with_citations(**kwargs)


def _public_query_error_message(exc: Exception) -> str:
    """Return a stable user-facing message without leaking gateway HTML."""
    error = str(exc).lower()
    if (
        any(code in error for code in ("502", "503", "504"))
        or "gateway time-out" in error
        or "gateway timeout" in error
        or "timed out" in error
        or "timeout" in error
    ):
        return (
            "سرویس مدل زبانی در زمان مقرر پاسخ نداد. " "لطفاً کمی بعد دوباره تلاش کنید."
        )
    if "429" in error or "rate limit" in error:
        return (
            "ظرفیت موقت سرویس مدل زبانی تکمیل شده است. "
            "لطفاً کمی بعد دوباره تلاش کنید."
        )
    return "در پردازش پاسخ خطایی رخ داد. لطفاً دوباره تلاش کنید."


"""
`/api/projects`

  - GET `/api/projects/` ~ List all projects
  - POST `/api/projects/` ~ Create a new project
  - DELETE `/api/projects/{project_id}` ~ Delete a specific project
  
  - GET `/api/projects/{project_id}` ~ Get specific project data
  - GET `/api/projects/{project_id}/chats` ~ Get specific project chats
  - GET `/api/projects/{project_id}/settings` ~ Get specific project settings
  
  - PUT `/api/projects/{project_id}/settings` ~ Update specific project settings
  - POST `/api/projects/{project_id}/chats/{chat_id}/messages` ~ Send a message to a Specific Chat
  
"""


def get_chat_history(
    chat_id: str, exclude_message_id: str = None
) -> List[Dict[str, str]]:
    """
    Fetch and format chat history for agent context.

    Retrieves the last 10 messages (5 user + 5 assistant) from the chat,
    excluding the current message being processed.

    Args:
        chat_id: The ID of the chat
        exclude_message_id: Optional message ID to exclude from history

    Returns:
        List of message dictionaries with 'role' and 'content' keys
    """
    try:
        query = (
            oracle.table("messages")
            .select("id, role, content")
            .eq("chat_id", chat_id)
            .order("created_at", desc=True)
            .limit(10)
        )

        # Exclude current message if provided
        if exclude_message_id:
            query = query.neq("id", exclude_message_id)

        messages_result = query.execute()

        if not messages_result.data:
            return []

        # The database returns newest-first so it can stop after ten rows;
        # restore chronological order before sending history to the rewriter.
        recent_messages = list(reversed(messages_result.data))

        # Format messages for agent
        formatted_history = []
        for msg in recent_messages:
            formatted_history.append(
                {"role": msg.get("role", "user"), "content": msg.get("content", "")}
            )

        return formatted_history
    except Exception:
        # If history retrieval fails, return empty list
        return []


def _resolve_contextual_query(
    *,
    chat_id: str,
    current_message_id: str,
    message_content: str,
    project_settings: dict,
):
    """Build a standalone query from prior turns with a safe original fallback."""

    enabled = bool(project_settings.get("history_query_rewrite_enabled", False))
    history = (
        get_chat_history(chat_id, exclude_message_id=current_message_id)
        if enabled
        else []
    )
    result = rewrite_query_from_history(
        message_content,
        history,
        enabled=enabled,
        llm_registry=openAI,
        max_messages=project_settings.get(
            "history_query_rewrite_max_messages",
            6,
        ),
        min_confidence=appConfig["history_query_rewrite_min_confidence"],
    )
    outcome = (
        "disabled"
        if result.reason == "feature_disabled"
        else ("applied" if result.applied else "fallback")
    )
    metrics.query_rewrite_finished(outcome, result.duration_ms / 1000.0)
    logger.info(
        "contextual_query_rewrite_completed",
        chat_id=chat_id,
        enabled=enabled,
        applied=result.applied,
        confidence=result.confidence,
        reason=result.reason,
        history_message_count=result.history_message_count,
        duration_ms=result.duration_ms,
    )
    return result


@router.post("/{project_id}/chats/{chat_id}/messages")
async def send_message(
    project_id: str,
    chat_id: str,
    message: MessageCreate,
    current_owner_id: str = Depends(get_current_owner_id),
):
    """
    Step 1 : Insert the message into the database.
    Step 2 : Get the project's retrieval settings from the database.
    Step 3 : Get chat history for context.
    Step 4 : Invoke the simple agent with the user's message.
    Step 5 : Insert the AI Response into the database after invocation completes.

    Returns a JSON response with the user message and AI response.
    """
    set_project_id(project_id)
    set_user_id(current_owner_id)
    try:
        logger.info("sending_message", chat_id=chat_id)
        require_project_chat_access(
            project_id,
            chat_id,
            current_owner_id,
            database=oracle,
        )
        # Step 1 : Insert the message into the database.
        message_content = message.content
        user_message = oracle.create_owned_chat_message(
            project_id=project_id,
            chat_id=chat_id,
            owner_id=current_owner_id,
            content=message_content,
            role=MessageRole.USER.value,
        )
        if user_message is None:
            logger.error(
                "message_creation_failed", chat_id=chat_id, reason="no_data_returned"
            )
            raise HTTPException(status_code=404, detail="Chat not found")

        current_message_id = user_message["id"]
        logger.info(
            "user_message_created", message_id=current_message_id, chat_id=chat_id
        )

        # Step 2: Get project retrieval settings
        try:
            project_settings_response = await get_project_settings(
                project_id, current_owner_id
            )
            project_settings = project_settings_response["data"]
        except Exception as e:
            logger.warning(
                "settings_retrieval_failed_defaulting_to_simple", error=str(e)
            )
            project_settings = {"history_query_rewrite_enabled": False}

        # Project chat is a deterministic, single-pass RAG flow. The previous
        # agent wrapper spent an extra LLM call merely deciding to call the RAG
        # tool and could fail with a gateway timeout before retrieval began.
        logger.info(
            "direct_rag_invocation_started",
            chat_id=chat_id,
        )
        rewrite_result = _resolve_contextual_query(
            chat_id=chat_id,
            current_message_id=current_message_id,
            message_content=message_content,
            project_settings=project_settings,
        )
        effective_query = rewrite_result.effective_query
        texts, images, tables, citations = retrieve_context(
            project_id,
            effective_query,
        )
        if texts or images or tables:
            final_response, used_citations = _invoke_grounded_generation(
                message_content,
                texts,
                images,
                tables,
                citations,
                retrieval_query=effective_query,
            )
        else:
            final_response = _no_context_response(message_content)
            used_citations = []
        logger.info(
            "direct_rag_invocation_completed",
            chat_id=chat_id,
            response_length=len(final_response),
            citations_count=len(used_citations),
        )

        # Step 5: Insert the AI Response into the database.
        ai_message = oracle.create_owned_chat_message(
            project_id=project_id,
            chat_id=chat_id,
            owner_id=current_owner_id,
            content=final_response,
            role=MessageRole.ASSISTANT.value,
            citations=used_citations,
        )
        if ai_message is None:
            logger.error(
                "ai_response_creation_failed",
                chat_id=chat_id,
                reason="no_data_returned",
            )
            raise HTTPException(status_code=404, detail="Chat no longer exists")

        logger.info(
            "message_sent_successfully",
            chat_id=chat_id,
            ai_message_id=ai_message["id"],
        )
        return {
            "message": "Message created successfully",
            "data": {
                "userMessage": public_record(user_message),
                "aiMessage": public_record(ai_message),
            },
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error("send_message_error", chat_id=chat_id, error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while creating the message",
        )


from src.routes.project_stream_routes import (
    router as project_stream_router,
)
from src.routes.project_stream_routes import (
    stream_message as stream_message,
)

router.include_router(project_stream_router)
