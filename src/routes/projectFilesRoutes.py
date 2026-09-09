import asyncio
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile

from src.config.index import appConfig
from src.config.logging import get_logger, set_project_id, set_user_id
from src.models.index import (
    ChunkUpdateRequest,
    DocumentRetrievalMetadataUpdate,
    ProcessingStatus,
    UrlRequest,
)
from src.rag.ingestion.image_partitioning import (
    SUPPORTED_IMAGE_EXTENSIONS,
    validate_image_upload,
)
from src.rag.ingestion.parent_child import is_parent_chunk_record
from src.rag.ingestion.retrieval_features import build_chunk_metadata
from src.rag.ingestion.spreadsheet_relational import (
    invalidate_spreadsheet_query_cache,
)
from src.rag.retrieval.bm25s_backend import invalidate_bm25s_indexes
from src.rag.retrieval.local_search import materialized_lexical_search_text
from src.services.celery import perform_rag_ingestion_task
from src.services.llm import openAI
from src.services.local_identity import get_current_owner_id
from src.services.oracle_db import ConcurrentChunkUpdateError, oracle
from src.utils.api_serialization import public_record, public_records
from src.utils.index import validate_url
from src.utils.local_storage import resolve_storage_path

logger = get_logger(__name__)

router = APIRouter(tags=["projectFilesRoutes"])

_UPLOAD_COPY_CHUNK_BYTES = 1024 * 1024
_UPLOAD_EXTENSION_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,15}$")

"""
`/api/projects`

  - DELETE `/{project_id}/files/{file_id}` ~ Delete document from local storage and database
  - GET `/{project_id}/files/{file_id}/chunks` ~ Get project document chunks
"""


def dispatch_ingestion_task(background_tasks: BackgroundTasks, document_id: str) -> str:
    """Dispatch ingestion through the explicitly configured execution mode.

    ``inline`` never contacts Redis and is the supported single-machine mode.
    ``celery`` and ``auto`` try the broker first and retain the legacy safe
    fallback when dispatch is unavailable.
    """
    execution_mode = appConfig.get("ingestion_execution_mode", "inline")
    if execution_mode == "inline":
        logger.info("using_inline_ingestion_background_task", document_id=document_id)
        background_tasks.add_task(perform_rag_ingestion_task, document_id)
        return f"task_inline_{document_id[:8]}"

    try:
        task_result = perform_rag_ingestion_task.delay(document_id)
        return task_result.id
    except Exception as exc:
        logger.warning(
            "redis_celery_unavailable_using_background_task",
            document_id=document_id,
            error=str(exc),
        )
        background_tasks.add_task(perform_rag_ingestion_task, document_id)
        return f"task_inline_{document_id[:8]}"


def _safe_upload_path(storage_dir: str, storage_key: str) -> Path:
    """Resolve an upload target while preventing path traversal."""
    try:
        return resolve_storage_path(storage_dir, storage_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid upload path") from exc


def _validated_upload_filename(filename: str | None) -> tuple[str, str]:
    safe_filename = filename or "upload"
    bidi_controls = {"\u202a", "\u202b", "\u202c", "\u202d", "\u202e", "\u2066", "\u2067", "\u2068", "\u2069"}
    if (
        len(safe_filename) > 255
        or any(ord(character) < 32 or ord(character) == 127 for character in safe_filename)
        or any(character in safe_filename for character in ("/", "\\"))
        or any(character in bidi_controls for character in safe_filename)
    ):
        raise HTTPException(status_code=400, detail="Invalid upload filename")
    extension = (
        safe_filename.rsplit(".", 1)[-1].casefold()
        if "." in safe_filename
        else ""
    )
    if extension and not _UPLOAD_EXTENSION_PATTERN.fullmatch(extension):
        raise HTTPException(status_code=400, detail="Invalid upload file extension")
    return safe_filename, extension


def _copy_upload_stream(
    source: BinaryIO,
    target: Path,
    *,
    max_bytes: int,
    collect_content: bool,
) -> tuple[int, bytes | None]:
    """Copy one spooled upload with a hard byte ceiling.

    This synchronous helper is executed in a worker thread so disk I/O does not
    block FastAPI's event loop. The partial file is always removed on failure.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    collected = bytearray() if collect_content else None
    try:
        source.seek(0)
        with target.open("wb") as destination:
            while chunk := source.read(_UPLOAD_COPY_CHUNK_BYTES):
                total += len(chunk)
                if total > max_bytes:
                    raise OverflowError(
                        f"Uploaded file exceeds the {max_bytes}-byte limit"
                    )
                destination.write(chunk)
                if collected is not None:
                    collected.extend(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return total, bytes(collected) if collected is not None else None


async def _persist_upload(
    upload: UploadFile,
    target: Path,
    *,
    max_bytes: int,
    collect_content: bool = False,
) -> tuple[int, bytes | None]:
    return await asyncio.to_thread(
        _copy_upload_stream,
        upload.file,
        target,
        max_bytes=max_bytes,
        collect_content=collect_content,
    )


@router.get("/{project_id}/files")
async def get_project_files(
    project_id: str, current_owner_id: str = Depends(get_current_owner_id)
):
    """
    ! Logic Flow
    * 1. Get configured local owner ID
    * 2. Select all project documents from the project documents table for given project_id
    * 3. Return project documents data
    """
    set_project_id(project_id)
    set_user_id(current_owner_id)
    try:
        logger.info("fetching_project_files")
        project_files_result = (
            oracle.table("project_documents")
            .select("*")
            .eq("project_id", project_id)
            .eq("clerk_id", current_owner_id)
            .order("created_at", desc=True)
            .execute()
        )

        # * If there are no project documents for the project, return an empty list
        # * A User may or may not have any project files.

        logger.info(
            "project_files_retrieved", file_count=len(project_files_result.data or [])
        )
        return {
            "message": "Project files retrieved successfully",
            "data": public_records(project_files_result.data),
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error("project_files_retrieval_error", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while retrieving project files",
        )


@router.post("/{project_id}/files/upload")
async def upload_project_file(
    project_id: str,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_owner_id: str = Depends(get_current_owner_id),
):
    """
    ! Logic Flow:
    * 1. Verify project exists and belongs to current user
    * 2. Generate local file path
    * 3. Save uploaded file to disk
    * 4. Create document record in database
    * 5. Start background RAG ingestion task
    """
    set_project_id(project_id)
    set_user_id(current_owner_id)
    file_path: Path | None = None
    document_created = False
    try:
        logger.info("uploading_file_locally", filename=file.filename)
        safe_filename, file_extension = _validated_upload_filename(file.filename)
        unique_file_id = uuid.uuid4()
        storage_key = (
            f"projects/{project_id}/documents/{unique_file_id}.{file_extension}"
            if file_extension
            else f"projects/{project_id}/documents/{unique_file_id}"
        )

        storage_dir = str(appConfig.get("local_storage_dir", "uploads"))
        file_path = _safe_upload_path(storage_dir, storage_key)
        declared_mime = str(file.content_type or "").casefold()
        is_supported_image = file_extension in SUPPORTED_IMAGE_EXTENSIONS
        if not is_supported_image and declared_mime.startswith("image/"):
            raise HTTPException(
                status_code=415,
                detail=(
                    "Unsupported image type. Use PNG, JPEG, WEBP, GIF, BMP, or TIFF."
                ),
            )

        image_limit = int(
            appConfig.get("image_ingestion_max_file_bytes", 25_000_000)
        )
        document_limit = int(
            appConfig.get("document_upload_max_file_bytes", 100_000_000)
        )
        upload_limit = image_limit if is_supported_image else document_limit
        try:
            file_size, image_content = await _persist_upload(
                file,
                file_path,
                max_bytes=upload_limit,
                collect_content=is_supported_image,
            )
        except OverflowError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc

        if is_supported_image:
            try:
                validate_image_upload(image_content or b"", safe_filename)
            except OverflowError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=415, detail=str(exc)) from exc

        created_document = oracle.create_owned_project_document(
            project_id=project_id,
            owner_id=current_owner_id,
            values={
                "filename": safe_filename,
                "s3_key": storage_key,
                "file_size": file_size,
                "file_type": file.content_type or "application/octet-stream",
                "processing_status": ProcessingStatus.QUEUED,
            },
        )

        if created_document is None:
            logger.warning("project_not_found_for_upload")
            raise HTTPException(
                status_code=404,
                detail="Project not found or you don't have permission to upload files to this project",
            )

        document_id = created_document["id"]
        document_created = True
        task_id = dispatch_ingestion_task(background_tasks, document_id)
        logger.info(
            "rag_ingestion_task_queued", document_id=document_id, task_id=task_id
        )

        document_update_result = (
            oracle.table("project_documents")
            .update({"task_id": task_id})
            .eq("id", document_id)
            .execute()
        )

        logger.info(
            "local_file_uploaded_successfully", document_id=document_id, storage_key=storage_key
        )
        updated_document = (
            document_update_result.data[0]
            if document_update_result.data
            else {**created_document, "task_id": task_id}
        )
        return {
            "message": "File uploaded successfully and started background pre-processing",
            "data": public_record(updated_document),
        }

    except HTTPException as e:
        if file_path is not None and not document_created:
            await asyncio.to_thread(file_path.unlink, missing_ok=True)
        raise e
    except Exception as e:
        if file_path is not None and not document_created:
            await asyncio.to_thread(file_path.unlink, missing_ok=True)
        logger.error(
            "local_file_upload_error",
            filename=file.filename,
            error=str(e),
            exc_info=True,
        )
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while uploading the file",
        )


@router.post("/{project_id}/urls")
async def process_url(
    project_id: str,
    url: UrlRequest,
    background_tasks: BackgroundTasks,
    current_owner_id: str = Depends(get_current_owner_id),
):
    """
    ! Logic Flow:
    * 1. Validate URL
    * 2. Add website URL to database
    * 3. Start background pre-processing of this URL
    * 4. Return successfully processed URL data
    """
    set_project_id(project_id)
    set_user_id(current_owner_id)
    try:
        # Validate URL
        url = url.url
        if not (url.startswith("http://") or url.startswith("https://")):
            url = f"https://{url}"

        logger.info("processing_url", url=url)
        if not validate_url(url):
            logger.warning("invalid_url", url=url)
            raise HTTPException(
                status_code=400,
                detail="Invalid URL",
            )

        # Add website Url to database
        created_document = oracle.create_owned_project_document(
            project_id=project_id,
            owner_id=current_owner_id,
            values={
                "filename": url,
                "s3_key": "",
                "file_size": 0,
                "file_type": "text/html",
                "processing_status": ProcessingStatus.QUEUED,
                "source_type": "url",
                "source_url": url,
            },
        )

        if created_document is None:
            raise HTTPException(
                status_code=404,
                detail="Project not found or you don't have permission to add URLs",
            )

        # Starts Background Processing - RAG Ingestion Task
        document_id = created_document["id"]
        task_id = dispatch_ingestion_task(background_tasks, document_id)
        logger.info(
            "url_ingestion_task_queued",
            document_id=document_id,
            task_id=task_id,
            url=url,
        )

        document_update_result = (
            oracle.table("project_documents")
            .update(
                {
                    "task_id": task_id,
                }
            )
            .eq("id", document_id)
            .execute()
        )

        if not document_update_result.data:
            logger.warning(
                "url_task_id_update_failed",
                document_id=document_id,
                task_id=task_id,
                reason="no_data_returned",
            )
        updated_document = (
            document_update_result.data[0]
            if document_update_result.data
            else {**created_document, "task_id": task_id}
        )

        logger.info(
            "url_processed_successfully",
            document_id=document_id,
            url=url,
            task_id=task_id,
        )
        return {
            "message": "Website URL added to database successfully And Started Background Pre-Processing of this URL",
            "data": public_record(updated_document),
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error("url_processing_error", url=url, error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while processing the URL",
        )


@router.delete("/{project_id}/files/{file_id}")
async def delete_project_document(
    project_id: str,
    file_id: str,
    current_owner_id: str = Depends(get_current_owner_id),
):
    """
    ! Logic Flow:
    * 1. Verify document exists and belongs to the current user and take complete project document record
    * 2. Delete the local file (only for uploaded files, not URLs)
    * 3. Delete document from database
    * 4. Return successfully deleted document data
    """
    set_project_id(project_id)
    set_user_id(current_owner_id)
    try:
        logger.info("deleting_document", file_id=file_id)
        deleted_document = oracle.delete_owned_document(
            document_id=file_id,
            project_id=project_id,
            owner_id=current_owner_id,
        )
        if deleted_document is None:
            logger.warning("document_not_found_for_deletion", file_id=file_id)
            raise HTTPException(
                status_code=404,
                detail="Document not found or you don't have permission to delete this document",
            )

        storage_key = deleted_document.get("s3_key")
        local_file_path: Path | None = None
        if storage_key:
            try:
                local_file_path = _safe_upload_path(
                    str(appConfig.get("local_storage_dir", "uploads")),
                    str(storage_key),
                )
            except HTTPException as exc:
                logger.warning(
                    "unsafe_local_file_path_skipped",
                    storage_key=storage_key,
                    error=str(exc.detail),
                )
        invalidate_spreadsheet_query_cache(project_id)

        if local_file_path is not None:
            try:
                await asyncio.to_thread(local_file_path.unlink, missing_ok=True)
                logger.info("deleted_local_file", file_path=str(local_file_path))
            except OSError as exc:
                logger.warning(
                    "failed_to_delete_local_file",
                    file_path=str(local_file_path),
                    error=str(exc),
                )

        invalidate_bm25s_indexes([file_id])
        logger.info("document_deleted_successfully", file_id=file_id)
        return {
            "message": "Document deleted successfully",
            "data": public_record(deleted_document),
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error(
            "document_deletion_error", file_id=file_id, error=str(e), exc_info=True
        )
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while deleting the document",
        )


@router.get("/{project_id}/files/{file_id}/chunks")
async def get_project_document_chunks(
    project_id: str,
    file_id: str,
    current_owner_id: str = Depends(get_current_owner_id),
):
    """
    ! Logic Flow:
    * 1. Verify document exists and belongs to the current user and Take complete project document record
    * 2. Get project document chunks
    * 3. Return project document chunks data
    """
    set_project_id(project_id)
    set_user_id(current_owner_id)
    try:
        logger.info("fetching_document_chunks", file_id=file_id)
        # Verify document exists and belongs to the current user and Take complete project document record
        document_ownership_verification_result = (
            oracle.table("project_documents")
            .select("*")
            .eq("id", file_id)
            .eq("project_id", project_id)
            .eq("clerk_id", current_owner_id)
            .execute()
        )

        if not document_ownership_verification_result.data:
            logger.warning("document_not_found_for_chunks", file_id=file_id)
            raise HTTPException(
                status_code=404,
                detail="Document not found or you don't have permission to delete this document",
            )

        chunks_query = (
            oracle.table("document_chunks").select("*").eq("document_id", file_id)
        )
        active_generation_id = document_ownership_verification_result.data[0].get(
            "active_generation_id"
        )
        chunks_query = (
            chunks_query.eq("generation_id", active_generation_id)
            if active_generation_id
            else chunks_query.is_("generation_id", "null")
        )
        document_chunks_result = chunks_query.order("chunk_index").execute()
        visible_chunks = [
            row
            for row in (document_chunks_result.data or [])
            if not is_parent_chunk_record(row)
        ]

        logger.info(
            "document_chunks_retrieved",
            file_id=file_id,
            chunk_count=len(visible_chunks),
        )
        return {
            "message": "Project document chunks retrieved successfully",
            "data": public_records(visible_chunks),
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error(
            "document_chunks_retrieval_error",
            file_id=file_id,
            error=str(e),
            exc_info=True,
        )
        raise HTTPException(
            status_code=500,
            detail="An internal server error occurred while retrieving document chunks",
        )


def _mapping(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except (TypeError, ValueError):
            return {}
    return {}


def _list_value(value):
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except (TypeError, ValueError):
            return []
    return []


@router.patch("/{project_id}/files/{file_id}/chunks/{chunk_id}")
async def update_project_document_chunk(
    project_id: str,
    file_id: str,
    chunk_id: str,
    update: ChunkUpdateRequest,
    current_owner_id: str = Depends(get_current_owner_id),
):
    """Edit/disable one active chunk and re-embed only that chunk."""
    document_result = (
        oracle.table("project_documents")
        .select("*")
        .eq("id", file_id)
        .eq("project_id", project_id)
        .eq("clerk_id", current_owner_id)
        .execute()
    )
    if not document_result.data:
        raise HTTPException(status_code=404, detail="Document not found")
    document = document_result.data[0]
    chunk_query = (
        oracle.table("document_chunks")
        .select("*")
        .eq("id", chunk_id)
        .eq("document_id", file_id)
    )
    active_generation_id = document.get("active_generation_id")
    chunk_query = (
        chunk_query.eq("generation_id", active_generation_id)
        if active_generation_id
        else chunk_query.is_("generation_id", "null")
    )
    chunk_result = chunk_query.execute()
    if not chunk_result.data:
        raise HTTPException(status_code=404, detail="Active chunk not found")
    chunk = chunk_result.data[0]
    if is_parent_chunk_record(chunk):
        raise HTTPException(status_code=404, detail="Editable child chunk not found")
    revision = int(chunk.get("revision") or 1)

    values = update.model_dump(exclude_none=True, exclude={"reason"})
    metadata = {
        **_mapping(chunk.get("auto_metadata")),
        **(values.pop("auto_metadata", {}) or {}),
    }
    if update.content is not None:
        content = update.content.strip()
        type_values = _list_value(chunk.get("type"))
        content_type = str(type_values[0]) if type_values else "text"
        metadata = {
            **build_chunk_metadata(
                text=content,
                content_type=content_type,
                page_number=chunk.get("page_number"),
                section_path=chunk.get("section_path"),
            ),
            **metadata,
        }
        original_content = _mapping(chunk.get("original_content"))
        if original_content.get("retrieval_enrichment"):
            original_content["superseded_retrieval_enrichment"] = original_content.pop(
                "retrieval_enrichment"
            )
        if original_content.get("summary"):
            original_content["superseded_summary"] = original_content.pop("summary")
        original_content["summary_status"] = "manual_edit"
        original_content["manual_edit"] = {
            "revision": revision + 1,
            "edited_by": current_owner_id,
            "edited_at": datetime.now(timezone.utc).isoformat(),
        }
        embedding_text = "\n".join(
            part
            for part in (
                str(chunk.get("section_path") or ""),
                content,
            )
            if part
        )
        values.update(
            {
                "content": content,
                "char_count": len(content),
                "embedding": openAI["embeddings"].embed_query(embedding_text),
                "original_content": original_content,
                "generated_questions": [],
                "generated_keywords": [],
            }
        )
    values.update(
        {
            "auto_metadata": metadata,
            "revision": revision + 1,
            "edited_at": datetime.now(timezone.utc).isoformat(),
            "edited_by": current_owner_id,
        }
    )
    values["lexical_content"] = materialized_lexical_search_text(
        {**chunk, **values}
    )
    try:
        updated_row = oracle.update_chunk_with_revision(
            chunk_id=chunk_id,
            document_id=file_id,
            expected_revision=revision,
            update_values=values,
            edited_by=current_owner_id,
            reason=update.reason,
        )
    except ConcurrentChunkUpdateError as exc:
        raise HTTPException(
            status_code=409,
            detail="Chunk changed concurrently; reload it before editing again",
        ) from exc
    if not updated_row:
        raise HTTPException(
            status_code=409,
            detail="Chunk changed concurrently; reload it before editing again",
        )
    invalidate_bm25s_indexes([file_id])
    return {"message": "Chunk updated and partially re-indexed", "data": public_record(updated_row)}


@router.patch("/{project_id}/files/{file_id}/retrieval-metadata")
async def update_document_retrieval_metadata(
    project_id: str,
    file_id: str,
    update: DocumentRetrievalMetadataUpdate,
    current_owner_id: str = Depends(get_current_owner_id),
):
    current = (
        oracle.table("project_documents")
        .select("auto_metadata")
        .eq("id", file_id)
        .eq("project_id", project_id)
        .eq("clerk_id", current_owner_id)
        .execute()
    )
    if not current.data:
        raise HTTPException(status_code=404, detail="Document not found")
    values = update.model_dump(exclude_none=True)
    if update.auto_metadata is not None:
        values["auto_metadata"] = {
            **_mapping(current.data[0].get("auto_metadata")),
            **update.auto_metadata,
        }
    result = (
        oracle.table("project_documents").update(values).eq("id", file_id).execute()
    )
    if not result.data:
        raise HTTPException(status_code=422, detail="Metadata update failed")
    return {"message": "Document retrieval metadata updated", "data": public_record(result.data[0])}
