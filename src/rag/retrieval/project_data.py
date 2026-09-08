"""Project metadata access used by the retrieval pipeline."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException


def get_project_settings(project_id: str, *, database: Any) -> dict:
    """Load one project's retrieval settings from the configured database."""
    try:
        result = (
            database.table("project_settings")
            .select("*")
            .eq("project_id", project_id)
            .execute()
        )
        if not result.data:
            raise HTTPException(
                status_code=404,
                detail="Project settings not found",
            )
        return result.data[0]
    except HTTPException:
        raise
    except Exception as exc:
        raise RuntimeError(f"Failed to get project settings: {exc}") from exc


def get_project_document_ids(project_id: str, *, database: Any) -> list[str]:
    """Load the document identifiers belonging to a project."""
    try:
        result = (
            database.table("project_documents")
            .select("id")
            .eq("project_id", project_id)
            .eq("processing_status", "completed")
            .execute()
        )
        return [document["id"] for document in (result.data or [])]
    except HTTPException:
        raise
    except Exception as exc:
        raise RuntimeError(f"Failed to get document IDs: {exc}") from exc


def get_project_documents(project_id: str, *, database: Any) -> list[dict]:
    """Load document retrieval metadata before loading chunk vectors."""
    try:
        result = (
            database.table("project_documents")
            .select(
                "id,file_type,source_type,auto_metadata,source_priority,"
                "processing_status,processing_details,active_generation_id,created_at"
            )
            .eq("project_id", project_id)
            .eq("processing_status", "completed")
            .execute()
        )
        return list(result.data or [])
    except Exception as exc:
        raise RuntimeError(f"Failed to get project documents: {exc}") from exc
