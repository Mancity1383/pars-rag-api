"""Access-controlled chat routes shadowing the locked legacy module."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.config.logging import get_logger, set_project_id, set_user_id
from src.models.index import ChatCreate
from src.services.local_identity import get_current_owner_id
from src.services.oracle_db import oracle
from src.utils.api_serialization import public_record, public_records

logger = get_logger(__name__)

router = APIRouter(tags=["chatRoutes"])


def _hide_internal_detail(exc: HTTPException) -> HTTPException:
    if exc.status_code < 500:
        return exc
    return HTTPException(
        status_code=exc.status_code,
        detail="An internal server error occurred while processing the chat",
    )


@router.post("/")
async def create_chat(
    chat: ChatCreate,
    current_owner_id: str = Depends(get_current_owner_id),
):
    set_project_id(chat.project_id)
    set_user_id(current_owner_id)
    try:
        created_chat = oracle.create_owned_chat(
            project_id=chat.project_id,
            owner_id=current_owner_id,
            title=chat.title,
        )
        if created_chat is None:
            raise HTTPException(
                status_code=404,
                detail="Project not found or you don't have permission to access it",
            )
        return {
            "message": "Chat created successfully",
            "data": public_record(created_chat),
        }
    except HTTPException as exc:
        raise _hide_internal_detail(exc) from exc
    except Exception as exc:
        logger.error("chat_creation_error", error=str(exc), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while creating the chat",
        ) from exc


@router.delete("/{chat_id}")
async def delete_chat(
    chat_id: str,
    current_owner_id: str = Depends(get_current_owner_id),
):
    set_user_id(current_owner_id)
    try:
        deleted_chat = oracle.delete_owned_chat(
            chat_id=chat_id,
            owner_id=current_owner_id,
        )
        if deleted_chat is None:
            raise HTTPException(
                status_code=404,
                detail="Chat not found or you don't have permission to delete it",
            )
        set_project_id(deleted_chat.get("project_id"))
        return {
            "message": "Chat deleted successfully",
            "data": deleted_chat,
        }
    except HTTPException as exc:
        raise _hide_internal_detail(exc) from exc
    except Exception as exc:
        logger.error("chat_deletion_error", chat_id=chat_id, error=str(exc), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while deleting the chat",
        ) from exc


@router.get("/{chat_id}")
async def get_chat(
    chat_id: str,
    current_owner_id: str = Depends(get_current_owner_id),
):
    set_user_id(current_owner_id)
    try:
        chat_result = (
            oracle.table("chats")
            .select("*")
            .eq("id", chat_id)
            .eq("clerk_id", current_owner_id)
            .execute()
        )
        if not chat_result.data:
            raise HTTPException(
                status_code=404,
                detail="Chat not found or you don't have permission to access it",
            )
        chat = chat_result.data[0]
        set_project_id(chat.get("project_id"))
        messages = (
            oracle.table("messages")
            .select("*")
            .eq("chat_id", chat_id)
            .order("created_at")
            .execute()
        )
        return {
            "message": "Chat retrieved successfully",
            "data": public_record(
                {**chat, "messages": public_records(messages.data)}
            ),
        }
    except HTTPException as exc:
        raise _hide_internal_detail(exc) from exc
    except Exception as exc:
        logger.error("chat_retrieval_error", chat_id=chat_id, error=str(exc), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while retrieving the chat",
        ) from exc
