"""Project CRUD, settings, chat-list, and retrieval-playground routes."""

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from src.config.index import appConfig
from src.config.logging import (
    get_logger,
    set_project_id,
    set_user_id,
)
from src.models.index import (
    ProjectCreate,
    ProjectSettings,
    RetrievalPlaygroundRequest,
)
from src.rag.ingestion.spreadsheet_relational import (
    invalidate_spreadsheet_query_cache,
)
from src.rag.retrieval.bm25s_backend import invalidate_bm25s_indexes
from src.rag.retrieval.index import retrieve_context
from src.routes.access_control import require_owned_project
from src.services.local_identity import get_current_owner_id
from src.services.oracle_db import oracle
from src.utils.api_serialization import public_record, public_records
from src.utils.local_storage import resolve_storage_path

logger = get_logger(__name__)

router = APIRouter(tags=["projectRoutes"])


@router.get("/")
async def get_projects(current_owner_id: str = Depends(get_current_owner_id)):
    """
    ! Logic Flow
    * 1. Get configured local owner ID
    * 2. Query projects table for projects related to the current user
    * 3. Return projects data
    """
    set_user_id(current_owner_id)
    try:
        logger.info("fetching_projects")
        projects_query_result = (
            oracle.table("projects")
            .select("*")
            .eq("clerk_id", current_owner_id)
            .execute()
        )

        logger.info(
            "projects_retrieved", project_count=len(projects_query_result.data or [])
        )
        return {
            "message": "Projects retrieved successfully",
            "data": public_records(projects_query_result.data),
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error("projects_fetch_failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while fetching projects",
        )


@router.post("/")
async def create_project(
    project_data: ProjectCreate,
    current_owner_id: str = Depends(get_current_owner_id),
):
    """
    ! Logic Flow
    * 1. Get configured local owner ID
    * 2. Insert new project into database
    * 3. Check if project creation failed, then return error
    * 4. Create default project settings for the new project
    * 5. Check if project settings creation failed, then rollback the project creation
    * 6. Return newly created project data
    """
    set_user_id(current_owner_id)
    try:
        logger.info("creating_project", name=project_data.name)
        project_settings_data = {
            "embedding_model": appConfig["embedding_model_name"],
            "rag_strategy": "hybrid",
            "chunks_per_search": 30,
            "final_context_size": 8,
            "similarity_threshold": 0.3,
            "number_of_queries": 5,
            "reranking_enabled": True,
            "reranking_model": appConfig["reranker_model"],
            "vector_weight": 0.7,
            "keyword_weight": 0.3,
            "metadata_filters": {},
            "cross_language_enabled": False,
            "cross_language_targets": [],
            "source_priority_enabled": True,
            "auto_enrichment_enabled": False,
            "auto_question_count": 3,
            "auto_keyword_count": 12,
            "toc_hierarchy_enabled": True,
            "history_query_rewrite_enabled": False,
            "history_query_rewrite_max_messages": 6,
            "image_ocr_mode": "auto",
        }
        newly_created_project = oracle.create_project_with_settings(
            owner_id=current_owner_id,
            name=project_data.name,
            description=project_data.description,
            settings=project_settings_data,
        )
        set_project_id(newly_created_project["id"])

        logger.info("project_created_successfully", name=project_data.name)
        return {
            "message": "Project created successfully",
            "data": public_record(newly_created_project),
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error(
            "project_creation_error",
            name=project_data.name,
            error=str(e),
            exc_info=True,
        )
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while creating the project",
        )


@router.delete("/{project_id}")
async def delete_project(
    project_id: str, current_owner_id: str = Depends(get_current_owner_id)
):
    """
    ! Logic Flow
    * 1. Get configured local owner ID
    * 2. Verify if the project exists and belongs to the current user
    * 3. Delete project - CASCADE will automatically delete all related data:
    * 4. Check if project deletion failed, then return error
    * 5. Return successfully deleted project data
    """
    set_project_id(project_id)
    set_user_id(current_owner_id)
    try:
        logger.info("deleting_project")
        deleted_project, deleted_documents = oracle.delete_owned_project(
            project_id=project_id,
            owner_id=current_owner_id,
        )
        if deleted_project is None:
            logger.warning("project_not_found_or_unauthorized")
            raise HTTPException(
                status_code=404,  # Not Found - project doesn't exist or doesn't belong to user
                detail="Project not found or you don't have permission to delete it",
            )
        invalidate_spreadsheet_query_cache(project_id)
        doc_ids = [
            str(document["id"])
            for document in deleted_documents
            if document.get("id")
        ]

        storage_dir = str(appConfig.get("local_storage_dir", "uploads"))
        for document in deleted_documents:
            storage_key = str(document.get("s3_key") or "").strip()
            if not storage_key:
                continue
            try:
                local_path = resolve_storage_path(storage_dir, storage_key)
                await asyncio.to_thread(local_path.unlink, missing_ok=True)
            except (OSError, ValueError) as exc:
                logger.warning(
                    "project_local_file_cleanup_failed",
                    document_id=document.get("id"),
                    error=str(exc),
                )

        if doc_ids:
            invalidate_bm25s_indexes(doc_ids)
        logger.info("project_deleted_successfully")
        return {
            "message": "Project deleted successfully",
            "data": public_record(deleted_project),
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error("project_deletion_error", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while deleting the project",
        )


@router.get("/{project_id}")
async def get_project(
    project_id: str, current_owner_id: str = Depends(get_current_owner_id)
):
    """
    ! Logic Flow
    * 1. Get configured local owner ID
    * 2. Verify if the project exists and belongs to the current user
    * 3. Return project data
    """
    set_project_id(project_id)
    set_user_id(current_owner_id)
    try:
        logger.info("fetching_project")
        project_result = (
            oracle.table("projects")
            .select("*")
            .eq("id", project_id)
            .eq("clerk_id", current_owner_id)
            .execute()
        )

        if not project_result.data:
            logger.warning("project_not_found")
            raise HTTPException(
                status_code=404,
                detail="Project not found or you don't have permission to access it",
            )

        logger.info("project_retrieved")
        return {
            "message": "Project retrieved successfully",
            "data": public_record(project_result.data[0]),
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error("project_retrieval_error", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while retrieving the project",
        )


@router.get("/{project_id}/chats")
async def get_project_chats(
    project_id: str, current_owner_id: str = Depends(get_current_owner_id)
):
    """
    ! Logic Flow
    * 1. Get configured local owner ID
    * 2. Verify if the project exists and belongs to the current user
    * 3. Return project chats data
    """
    set_project_id(project_id)
    set_user_id(current_owner_id)
    try:
        logger.info("fetching_project_chats")
        require_owned_project(project_id, current_owner_id, database=oracle)
        project_chats_result = (
            oracle.table("chats")
            .select("*")
            .eq("project_id", project_id)
            .eq("clerk_id", current_owner_id)
            .order("created_at", desc=True)
            .execute()
        )

        # * If there are no chats for the project, return an empty list
        # * A User may or may not have any chats for a project

        logger.info(
            "project_chats_retrieved", chat_count=len(project_chats_result.data or [])
        )
        return {
            "message": "Project chats retrieved successfully",
            "data": public_records(project_chats_result.data),
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error("project_chats_retrieval_error", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while retrieving project chats",
        )


@router.get("/{project_id}/settings")
async def get_project_settings(
    project_id: str, current_owner_id: str = Depends(get_current_owner_id)
):
    """
    ! Logic Flow
    * 1. Get configured local owner ID
    * 2. Verify if the project exists and belongs to the current user
    * 3. Check if the project settings exists for the project
    * 4. Return project settings data
    """
    set_project_id(project_id)
    set_user_id(current_owner_id)
    try:
        logger.info("fetching_project_settings")
        require_owned_project(project_id, current_owner_id, database=oracle)
        project_settings_result = (
            oracle.table("project_settings")
            .select("*")
            .eq("project_id", project_id)
            .execute()
        )

        if not project_settings_result.data:
            logger.warning("project_settings_not_found")
            raise HTTPException(
                status_code=404,
                detail="Project settings not found or you don't have permission to access it",
            )

        settings_data = project_settings_result.data[0]
        # Normalize legacy rows created when reranking was optional.  The API
        # contract now guarantees that every retrieval request is reranked.
        settings_data["reranking_enabled"] = True
        settings_data["reranking_model"] = appConfig["reranker_model"]
        logger.info(
            "project_settings_retrieved",
            rag_strategy=settings_data.get("rag_strategy"),
            embedding_model=settings_data.get("embedding_model"),
            final_context_size=settings_data.get("final_context_size"),
            reranking_enabled=settings_data.get("reranking_enabled"),
        )
        return {
            "message": "Project settings retrieved successfully",
            "data": public_record(settings_data),
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error("project_settings_retrieval_error", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while retrieving project settings",
        )


@router.put("/{project_id}/settings")
async def update_project_settings(
    project_id: str,
    settings: ProjectSettings,
    current_owner_id: str = Depends(get_current_owner_id),
):
    """
    ! Logic Flow
    * 1. Get configured local owner ID
    * 2. Verify if the project exists and belongs to the current user
    * 3. Verify if the project settings exist for the project
    * 4. Update project settings
    * 5. Check if project settings update failed, then return error
    * 6. Return successfully updated project settings data
    """
    set_project_id(project_id)
    set_user_id(current_owner_id)
    try:
        logger.info(
            "updating_project_settings",
            rag_strategy=settings.rag_strategy,
            embedding_model=settings.embedding_model,
            final_context_size=settings.final_context_size,
            reranking_enabled=settings.reranking_enabled,
        )
        project_ownership_verification_result = (
            oracle.table("projects")
            .select("id")
            .eq("id", project_id)
            .eq("clerk_id", current_owner_id)
            .execute()
        )

        if not project_ownership_verification_result.data:
            logger.warning("project_not_found_for_settings_update")
            raise HTTPException(
                status_code=404,
                detail="Project not found or you don't have permission to update its settings",
            )

        project_settings_ownership_verification_result = (
            oracle.table("project_settings")
            .select("id")
            .eq("project_id", project_id)
            .execute()
        )

        if not project_settings_ownership_verification_result.data:
            logger.warning("project_settings_not_found_for_update")
            raise HTTPException(
                status_code=404,
                detail="Project settings not found for this project",
            )

        project_settings_update_data = (
            settings.model_dump()  # Pydantic modal to dictionary conversion
        )
        project_settings_update_data["reranking_enabled"] = True
        project_settings_update_data["reranking_model"] = appConfig["reranker_model"]
        project_settings_update_result = (
            oracle.table("project_settings")
            .update(project_settings_update_data)
            .eq("project_id", project_id)
            .execute()
        )

        if not project_settings_update_result.data:
            logger.error("project_settings_update_failed", reason="no_data_returned")
            raise HTTPException(
                status_code=422, detail="Failed to update project settings"
            )

        logger.info(
            "project_settings_updated_successfully",
            rag_strategy=settings.rag_strategy,
            embedding_model=settings.embedding_model,
            final_context_size=settings.final_context_size,
            reranking_enabled=settings.reranking_enabled,
        )
        return {
            "message": "Project settings updated successfully",
            "data": public_record(project_settings_update_result.data[0]),
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error("project_settings_update_error", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while updating project settings",
        )


@router.post("/{project_id}/retrieval-playground")
async def run_retrieval_playground(
    project_id: str,
    request: RetrievalPlaygroundRequest,
    current_owner_id: str = Depends(get_current_owner_id),
):
    """Compare up to three retrieval configurations without generating an answer."""
    ownership = (
        oracle.table("projects")
        .select("id")
        .eq("id", project_id)
        .eq("clerk_id", current_owner_id)
        .execute()
    )
    if not ownership.data:
        raise HTTPException(status_code=404, detail="Project not found")

    comparisons = []
    for configuration in request.configurations:
        config = configuration.model_dump()
        texts, images, tables, citations, debug = retrieve_context(
            project_id,
            request.query,
            settings_override=config,
            include_debug=True,
            skip_relational=True,
        )
        comparisons.append(
            {
                "name": configuration.name,
                "configuration": config,
                "texts": texts,
                "images": images,
                "tables": tables,
                "citations": citations,
                "debug": debug,
            }
        )
    return {"message": "Retrieval configurations compared", "data": comparisons}
