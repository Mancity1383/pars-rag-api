"""Shared ownership guards for project-scoped API routes."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from src.services.oracle_db import oracle


def require_owned_project(
    project_id: str,
    owner_id: str,
    *,
    database: Any = oracle,
) -> dict:
    result = (
        database.table("projects")
        .select("id")
        .eq("id", project_id)
        .eq("clerk_id", owner_id)
        .execute()
    )
    if not result.data:
        raise HTTPException(status_code=404, detail="Project not found")
    return result.data[0]


def require_owned_chat(
    chat_id: str,
    owner_id: str,
    *,
    project_id: str | None = None,
    database: Any = oracle,
) -> dict:
    query = (
        database.table("chats")
        .select("id, project_id")
        .eq("id", chat_id)
        .eq("clerk_id", owner_id)
    )
    if project_id is not None:
        query = query.eq("project_id", project_id)
    result = query.execute()
    if not result.data:
        raise HTTPException(status_code=404, detail="Project or chat not found")
    return result.data[0]


def require_project_chat_access(
    project_id: str,
    chat_id: str,
    owner_id: str,
    *,
    database: Any = oracle,
) -> dict:
    """Require both the project and its selected chat to belong to one owner."""
    require_owned_project(project_id, owner_id, database=database)
    return require_owned_chat(
        chat_id,
        owner_id,
        project_id=project_id,
        database=database,
    )
