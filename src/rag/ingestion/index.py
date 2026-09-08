"""Public document-ingestion facade and top-level orchestration."""

import uuid
from datetime import datetime, timezone

from src.config.index import appConfig
from src.config.logging import get_logger, set_project_id
from src.models.index import ProcessingStatus
from src.rag.ingestion.context_grouping import resolve_context_groups
from src.rag.ingestion.retrieval_features import (
    aggregate_document_metadata,
)
from src.rag.ingestion.spreadsheet_relational import (
    delete_spreadsheet_relational_data,
    extract_relational_rows,
    is_spreadsheet_document,
    replace_spreadsheet_relational_data,
)
from src.services.llm import openAI as openAI
from src.services.oracle_db import oracle

logger = get_logger(__name__)


from src.rag.ingestion.ingestion_pipeline_support import (
    _process_single_chunk as _process_single_chunk,
)
from src.rag.ingestion.ingestion_pipeline_support import (
    chunk_elements_by_title as chunk_elements_by_title,
)
from src.rag.ingestion.ingestion_pipeline_support import (
    download_content_and_partition as download_content_and_partition,
)
from src.rag.ingestion.ingestion_pipeline_support import (
    summarise_chunks as summarise_chunks,
)
from src.rag.ingestion.ingestion_pipeline_support import (
    update_status_in_database as update_status_in_database,
)
from src.rag.ingestion.ingestion_pipeline_support import (
    vectorize_chunks_summary_and_store_in_database as vectorize_chunks_summary_and_store_in_database,
)


def _require_status_update(
    document_id: str,
    status: ProcessingStatus,
    details: dict | None = None,
    *,
    ingestion_run_id: str | None = None,
) -> None:
    """Abort when a correctness-critical ingestion status is not persisted."""

    if not update_status_in_database(
        document_id,
        status,
        details,
        ingestion_run_id=ingestion_run_id,
    ):
        raise RuntimeError(
            f"Could not persist required ingestion status: {status.value}"
        )


def process_document(document_id: str):
    """
    * Step 1 : Read a local upload or fetch a public URL, then extract text, tables, and images.
    * Step 2 : Split the extracted content into chunks.
    * Step 3 : Generate AI summaries for each chunk.
    * Step 4 : Create vector embeddings and store them in Oracle Database.
    * Update the project document record with the processing_status and processing_details as needed.
    *   - `processing_details` : What type of elements or metadata did we retrieve from the document to show in the UI.
    """
    logger.info("document_processing_started", document_id=document_id)
    current_stage = ProcessingStatus.PROCESSING
    document = None
    ingestion_run_id = str(uuid.uuid4())
    run_claimed = False

    try:
        # Resolve the record before starting work. A queued task can outlive a
        # document that the user deleted; in that case there is nothing to
        # process or mark as failed.
        document_result = (
            oracle.table("project_documents")
            .select("*")
            .eq("id", document_id)
            .execute()
        )
        if not document_result.data:
            logger.info(
                "document_processing_cancelled_missing_record",
                document_id=document_id,
            )
            return {
                "success": False,
                "cancelled": True,
                "document_id": document_id,
            }
        document = document_result.data[0]
        set_project_id(document["project_id"])
        settings_result = (
            oracle.table("project_settings")
            .select("*")
            .eq("project_id", document["project_id"])
            .execute()
        )
        feature_settings = (settings_result.data or [{}])[0]

        claim_result = oracle.rpc(
            "claim_document_ingestion",
            {
                "p_document_id": document_id,
                "p_ingestion_run_id": ingestion_run_id,
            },
        ).execute()
        claim = (claim_result.data or [{}])[0]
        if not claim.get("claimed"):
            logger.info(
                "document_processing_cancelled_already_claimed",
                document_id=document_id,
                current_status=claim.get("current_status"),
            )
            return {
                "success": False,
                "cancelled": True,
                "reason": "already_processing",
                "document_id": document_id,
            }
        run_claimed = True
        previous_generation_id = claim.get("current_active_generation_id")

        # Hide the previous generation before mutating any retrieval-visible
        # projection. This keeps the completed-document readiness gate honest.
        _require_status_update(
            document_id,
            ProcessingStatus.PROCESSING,
            {"error": None},
            ingestion_run_id=ingestion_run_id,
        )

        if is_spreadsheet_document(document):
            # Re-ingestion is fail-closed for analytical RAG: old relational
            # rows must not answer queries while a replacement is incomplete.
            delete_spreadsheet_relational_data(
                document_id=document_id,
                project_id=document["project_id"],
                ingestion_run_id=ingestion_run_id,
            )

        logger.info(
            "document_retrieved",
            document_id=document_id,
            source_type=document.get("source_type"),
        )

        # Step 1 : Read the local file or fetch the public URL and extract content.
        current_stage = ProcessingStatus.PARTITIONING
        _require_status_update(
            document_id,
            ProcessingStatus.PARTITIONING,
            ingestion_run_id=ingestion_run_id,
        )
        elements_summary, elements = download_content_and_partition(
            document_id,
            document,
            feature_settings=feature_settings,
        )
        if not elements:
            raise ValueError("Partitioning returned no usable document elements")

        logger.info(
            "partitioning_completed",
            document_id=document_id,
            elements_summary=elements_summary,
        )
        current_stage = ProcessingStatus.CHUNKING
        _require_status_update(
            document_id,
            ProcessingStatus.CHUNKING,
            {ProcessingStatus.PARTITIONING.value: {"elements_found": elements_summary}},
            ingestion_run_id=ingestion_run_id,
        )

        # Generate a unified generation ID for this ingestion run
        generation_id = str(uuid.uuid4())

        # Step 2 : Split the extracted content into chunks.
        chunks, chunking_metrics = chunk_elements_by_title(elements)
        if not chunks:
            raise ValueError("Chunking returned no searchable chunks")
        parent_chunks = list(chunking_metrics.get("parent_chunks_data") or [])

        # Assign stable child IDs before resolving context groups. Parent IDs
        # were created during grouping and are already referenced by children.
        for idx, chunk in enumerate(chunks):
            chunk.chunk_index = idx
            new_chunk_id = str(uuid.uuid4())
            if isinstance(chunk, dict):
                chunk["id"] = new_chunk_id
            elif hasattr(chunk, "_element_id"):
                chunk._element_id = new_chunk_id
            else:
                try:
                    chunk.id = new_chunk_id
                except AttributeError:
                    object.__setattr__(chunk, "_element_id", new_chunk_id)

        children_by_parent: dict[str, list[str]] = {}
        for chunk in chunks:
            parent_id = getattr(chunk.metadata, "parent_chunk_id", None)
            chunk_id = getattr(chunk, "id", None)
            if parent_id and chunk_id:
                children_by_parent.setdefault(str(parent_id), []).append(str(chunk_id))
        for parent_offset, parent in enumerate(parent_chunks):
            parent.chunk_index = len(chunks) + parent_offset
            parent_id = str(getattr(parent, "id", None) or uuid.uuid4())
            parent._element_id = parent_id
            parent.metadata.child_chunk_ids = children_by_parent.get(parent_id, [])

        all_chunks = [*chunks, *parent_chunks]

        context_groups, context_group_members = resolve_context_groups(
            chunks,
            document_id,
            generation_id,
            llm=openAI.get("mini_llm") or openAI.get("chat_llm"),
        )

        logger.info(
            "chunking_completed",
            document_id=document_id,
            total_chunks=chunking_metrics["total_chunks"],
        )
        chunking_status_metrics = {
            key: value
            for key, value in chunking_metrics.items()
            if key != "parent_chunks_data"
        }
        chunking_status_metrics.update(
            {
                "context_groups": len(context_groups),
                "context_group_members": len(context_group_members),
                "context_group_llm_links": sum(
                    str(member.get("relation_reason", "")).startswith("LLM_")
                    for member in context_group_members
                ),
            }
        )
        current_stage = ProcessingStatus.SUMMARISING
        _require_status_update(
            document_id,
            ProcessingStatus.SUMMARISING,
            {ProcessingStatus.CHUNKING.value: chunking_status_metrics},
            ingestion_run_id=ingestion_run_id,
        )

        # Step 3 : Generate AI summaries for chunks.
        processed_chunks = summarise_chunks(
            all_chunks,
            document_id,
            source_type=document.get("source_type", "file"),
            document_title=document.get("filename") or document.get("source_url") or "",
            feature_settings=feature_settings,
            ingestion_run_id=ingestion_run_id,
        )
        logger.info(
            "summarization_completed",
            document_id=document_id,
            chunks_count=len(processed_chunks),
        )
        current_stage = ProcessingStatus.VECTORIZATION
        _require_status_update(
            document_id,
            ProcessingStatus.VECTORIZATION,
            ingestion_run_id=ingestion_run_id,
        )

        # Step 4: Create embeddings with the configured local model/dimension.
        chunk_ids = vectorize_chunks_summary_and_store_in_database(
            processed_chunks,
            document_id,
            generation_id,
            previous_generation_id,
            context_groups,
            context_group_members,
            ingestion_run_id=ingestion_run_id,
        )
        processed_children = processed_chunks[: len(chunks)]
        metadata_update = oracle.table("project_documents").update(
            {"auto_metadata": aggregate_document_metadata(processed_children)}
        ).eq("id", document_id).eq(
            "ingestion_run_id", ingestion_run_id
        ).execute()
        if not metadata_update.data:
            raise RuntimeError("Ingestion ownership changed before metadata update")
        logger.info(
            "vectorization_completed",
            document_id=document_id,
            stored_chunks=len(chunk_ids),
        )

        relational_metrics = None
        if is_spreadsheet_document(document):
            relational_metrics = replace_spreadsheet_relational_data(
                document,
                extract_relational_rows(elements),
                require_document_exists=True,
                ingestion_run_id=ingestion_run_id,
            )
            logger.info(
                "spreadsheet_relational_index_completed",
                document_id=document_id,
                **relational_metrics,
            )

        _require_status_update(
            document_id,
            ProcessingStatus.COMPLETED,
            {
                "embedding_index": {
                    "signature": appConfig["embedding_index_signature"],
                    "model": appConfig["embedding_model_name"],
                    "profile": appConfig["embedding_profile"],
                    "dimension": appConfig["embedding_dimension"],
                    "max_sequence_tokens": appConfig[
                        "embedding_max_sequence_tokens"
                    ],
                },
                **(
                    {"relational_index": relational_metrics}
                    if relational_metrics is not None
                    else {}
                ),
            },
            ingestion_run_id=ingestion_run_id,
        )
        logger.info(
            "document_processing_completed",
            document_id=document_id,
            chunks_created=len(processed_chunks),
        )

        return {
            "success": True,
            "document_id": document_id,
            "chunks_created": len(processed_chunks),
        }
    except Exception as e:
        logger.error(
            "document_processing_failed",
            document_id=document_id,
            error=str(e),
            exc_info=True,
        )
        if run_claimed and document and is_spreadsheet_document(document):
            try:
                delete_spreadsheet_relational_data(
                    document_id=document_id,
                    project_id=document["project_id"],
                    ingestion_run_id=ingestion_run_id,
                )
            except Exception as cleanup_exc:
                logger.error(
                    "failed_spreadsheet_relational_cleanup_failed",
                    document_id=document_id,
                    error=str(cleanup_exc),
                    exc_info=True,
                )
        try:
            if not run_claimed:
                raise RuntimeError("Ingestion run was not claimed")
            update_status_in_database(
                document_id,
                ProcessingStatus.FAILED,
                {
                    "error": {
                        "stage": current_stage.value,
                        "message": str(e)[:4000],
                        "failed_at": datetime.now(timezone.utc).isoformat(),
                    }
                },
                ingestion_run_id=ingestion_run_id,
            )
        except Exception as status_exc:
            logger.error(
                "failed_document_status_update_failed",
                document_id=document_id,
                error=str(status_exc),
                exc_info=True,
            )
        raise Exception(f"Failed to process document {document_id}: {str(e)}") from e
