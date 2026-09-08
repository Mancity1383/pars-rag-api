"""Partition, enrichment, status, and persistence stages for ingestion."""

import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger
from src.models.index import ProcessingStatus
from src.rag.ingestion.chunking import (
    build_embedding_text,
    chunk_elements_advanced,
    compose_embedding_content,
)
from src.rag.ingestion.ocr_quality import is_usable_visual_ocr_text
from src.rag.ingestion.retrieval_features import (
    build_chunk_metadata,
    toc_fields,
)
from src.rag.ingestion.utils import (
    analyze_elements,
    get_page_number,
    partition_document,
    separate_content_types,
)
from src.services.llm import openAI
from src.services.oracle_db import oracle
from src.services.web_fetcher import fetch_web_content
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)


def update_status_in_database(
    document_id: str,
    status: ProcessingStatus,
    details: dict = None,
    *,
    ingestion_run_id: str | None = None,
):
    """
    Update the project document record with the new status and details.
    """
    logger.info(
        "updating_document_status",
        document_id=document_id,
        status=status.value,
        has_details=details is not None,
    )

    try:
        # Get the project document record
        document_query = (
            oracle.table("project_documents")
            .select("processing_details")
            .eq("id", document_id)
        )
        if ingestion_run_id:
            document_query = document_query.eq(
                "ingestion_run_id", ingestion_run_id
            )
        document_result = document_query.execute()
        if not document_result.data:
            logger.info(
                "document_status_update_skipped_missing_record",
                document_id=document_id,
                status=status.value,
            )
            return False

        # Add processing details to the project document record if there are any
        current_details = {}
        if document_result.data[0]["processing_details"]:
            current_details = document_result.data[0]["processing_details"]

        # Add new details if provided
        if details:
            current_details.update(
                details
            )  # Note : update() - built-in dict method that merges another dictionary into the current one.
            logger.debug(
                "merged_processing_details",
                document_id=document_id,
                details_keys=list(details.keys()),
            )

        # Update the project document record with the new details
        update_query = (
            oracle.table("project_documents")
            .update(
                {
                    "processing_status": status.value,
                    "processing_details": current_details,
                }
            )
            .eq("id", document_id)
        )
        if ingestion_run_id:
            update_query = update_query.eq("ingestion_run_id", ingestion_run_id)
        document_update_result = update_query.execute()

        if not document_update_result.data:
            logger.error(
                "status_update_failed", document_id=document_id, status=status.value
            )
            raise Exception(
                f"Failed to update project document record with id: {document_id}"
            )

        logger.info(
            "document_status_updated_successfully",
            document_id=document_id,
            status=status.value,
            details_count=len(current_details),
        )
        return True

    except Exception as e:
        err_msg = str(e).encode("ascii", "ignore").decode("ascii")
        try:
            logger.warning(
                "update_status_error",
                document_id=document_id,
                status=status.value,
                error=err_msg,
            )
        except Exception:
            pass
        return False


def download_content_and_partition(
    document_id: str,
    document: dict,
    feature_settings: dict | None = None,
):
    """
    Content either a file or a url.
    if: read the uploaded document from local storage
    else : URL - Crawl the URL
    Partition into elements like text, tables, images, etc. and analyze the elements summary and upload to db.
    """
    temp_file_path = None
    try:
        document_source_type = document["source_type"]
        elements = None

        if document_source_type == "file":
            storage_key = document.get("s3_key") or ""
            filename = document.get("filename") or "file.pdf"
            file_type = filename.split(".")[-1].lower()
            storage_dir = appConfig.get("local_storage_dir", "uploads")
            possible_paths = [
                os.path.join(storage_dir, storage_key) if storage_key else "",
                os.path.join("six-figure-rag-api", storage_dir, storage_key)
                if storage_key
                else "",
                os.path.abspath(
                    os.path.join(
                        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        storage_dir,
                        storage_key,
                    )
                )
                if storage_key
                else "",
            ]
            local_path = next(
                (p for p in possible_paths if p and os.path.exists(p)), ""
            )

            if not local_path:
                raise FileNotFoundError(
                    f"Uploaded file is missing from local storage: {storage_key}"
                )
            logger.info(
                "using_local_file",
                document_id=document_id,
                local_path=local_path,
                file_type=file_type,
            )
            elements = partition_document(
                local_path,
                file_type,
                image_ocr_mode=(feature_settings or {}).get("image_ocr_mode"),
            )
        if document_source_type == "url":
            url = document["source_url"]
            logger.info("crawling_url", document_id=document_id, url=url)
            page_content = fetch_web_content(url)
            temp_file = tempfile.NamedTemporaryFile(
                prefix=f"{document_id}-",
                suffix=".html",
                delete=False,
            )
            temp_file_path = temp_file.name
            temp_file.close()
            with open(temp_file_path, "wb") as f:
                f.write(page_content)
            logger.info("url_crawl_completed", document_id=document_id)
            elements = partition_document(temp_file_path, "html", source_type="url")

        elements_summary = analyze_elements(elements)
        logger.info(
            "elements_analyzed", document_id=document_id, elements_count=len(elements)
        )
        return elements_summary, elements

    except Exception as e:
        logger.error(
            "download_and_partition_failed",
            document_id=document_id,
            error=str(e),
            exc_info=True,
        )
        raise Exception(
            f"Failed in Step 1 to download content and partition elements: {str(e)}"
        ) from e
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except OSError as cleanup_error:
                logger.warning(
                    "temporary_partition_file_cleanup_failed",
                    path=temp_file_path,
                    error=str(cleanup_error),
                )


def chunk_elements_by_title(elements):
    try:
        tokenizer = openAI["embeddings"].model.tokenizer
        return chunk_elements_advanced(
            elements,
            tokenizer=tokenizer,
            max_tokens=appConfig["chunk_max_tokens"],
            overlap_tokens=appConfig["chunk_overlap_tokens"],
            embed_fn=openAI["embeddings"].embed_documents,
        )
    except Exception as e:
        raise Exception(f"Failed to chunk elements by title: {str(e)}") from e


def _process_single_chunk(args):
    i, chunk, document_id, source_type, total_chunks, document_title, *optional = args
    feature_settings = optional[0] if len(optional) > 0 else {}
    precomputed_enrichment = optional[1] if len(optional) > 1 else None
    current_chunk = i + 1
    content_data = separate_content_types(chunk, source_type)
    original_text = content_data["text"] or ""
    text = normalize_persian_text(original_text)
    chunk_metadata = getattr(chunk, "metadata", None)
    is_parent_chunk = bool(getattr(chunk_metadata, "is_parent_chunk", False))
    parent_chunk_id = getattr(chunk_metadata, "parent_chunk_id", None)
    page_number = get_page_number(chunk, i)
    section_id = getattr(chunk_metadata, "section_id", None)
    section_path_meta = getattr(chunk_metadata, "section_path", None)
    section_title_meta = getattr(chunk_metadata, "section_title", None)
    tokenizer = openAI["embeddings"].model.tokenizer
    token_count = len(
        tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
        ).get("input_ids", [])
    )
    category_depth = getattr(getattr(chunk, "metadata", None), "category_depth", 0)
    content_type_by_depth = {
        2: "structured",
        3: "table",
        4: "image",
        5: "code",
    }
    content_type = content_type_by_depth.get(category_depth, "text")
    if content_type not in content_data["types"]:
        content_data["types"].append(content_type)
    is_visual_chunk = content_type == "image" or bool(content_data["images"])
    visible_image_text = "\n".join(content_data["image_texts"]).strip()
    if visible_image_text and not is_usable_visual_ocr_text(visible_image_text):
        visible_image_text = ""
    if is_visual_chunk and not visible_image_text:
        caption = next(
            (value for value in content_data["captions"] if value.strip()),
            "",
        )
        section_label = section_path_meta or section_title_meta or ""
        safe_visual_label = caption or (
            f"Figure in section {section_label} on page {page_number}"
            if section_label
            else f"Document figure on page {page_number}"
        )
        text = normalize_persian_text(safe_visual_label)
    auto_enrichment_enabled = bool(
        feature_settings.get("auto_enrichment_enabled", False)
    )
    should_enrich = (
        not is_parent_chunk
        and (appConfig["summary_enabled"] or auto_enrichment_enabled)
        and bool(text)
        and content_type != "code"
        and (
            bool(content_data["tables"])
            or bool(content_data["images"])
            or token_count
            >= (48 if auto_enrichment_enabled else appConfig["summary_min_tokens"])
        )
    )
    section_path = section_path_meta or " > ".join(content_data["section_titles"][-3:])
    enrichment = {}

    from src.rag.ingestion.enrichment import (
        create_grounded_enrichment,
        create_visual_surrogate,
        render_enrichment_for_index,
    )

    if not is_parent_chunk and (content_type == "image" or (
        content_data["images"] and not content_data["tables"]
    )):
        enrichment = create_visual_surrogate(
            visible_text=visible_image_text,
            captions=content_data["captions"],
            section_path=section_path,
            document_title=document_title,
            page_number=page_number,
            image_count=len(content_data["images"]),
        )
        logger.info(
            "visual_surrogate_created",
            current_chunk=current_chunk,
            total_chunks=total_chunks,
            visual_type=enrichment.get("visual_type"),
            indexed=enrichment.get("should_index"),
        )
    elif precomputed_enrichment is not None:
        enrichment = precomputed_enrichment
        summary = enrichment.get("summary", "")
        if summary and summary != text:
            logger.info(
                "chunk_enrichment_completed_precomputed",
                current_chunk=current_chunk,
                total_chunks=total_chunks,
                summary_chars=len(summary),
            )
        else:
            enrichment = {}
    elif not should_enrich:
        logger.info(
            "chunk_enrichment_skipped",
            current_chunk=current_chunk,
            total_chunks=total_chunks,
            content_type=content_type,
            token_count=token_count,
        )
    else:
        logger.info(
            "chunk_enrichment_started",
            current_chunk=current_chunk,
            total_chunks=total_chunks,
        )
        try:
            enrichment = create_grounded_enrichment(
                text,
                content_type=content_type,
                tables=content_data["tables"],
                document_title=document_title,
                section_path=section_path,
                max_questions=feature_settings.get("auto_question_count", 3),
                max_keywords=feature_settings.get("auto_keyword_count", 12),
                enabled=should_enrich,
            )
            summary = enrichment.get("summary", "")
            if summary and summary != text:
                logger.info(
                    "chunk_enrichment_completed",
                    current_chunk=current_chunk,
                    total_chunks=total_chunks,
                    summary_chars=len(summary),
                )
            else:
                enrichment = {}
        except Exception as e:
            logger.warning("ai_summary_fallback", chunk=i, error=str(e))

    retrieval_text = render_enrichment_for_index(enrichment)
    summary = enrichment.get("summary", "") if enrichment else ""
    original_content = {
        "text": text,
        "summary_status": (
            "generated"
            if retrieval_text
            else ("skipped" if not should_enrich else "failed")
        ),
    }
    if text != normalize_persian_text(original_text):
        original_content["raw_extracted_text"] = original_text
    if section_path_meta:
        original_content["section_path"] = section_path_meta
    if section_title_meta:
        original_content["section_title"] = section_title_meta
    overlap_prefix_tokens = int(
        getattr(chunk_metadata, "overlap_prefix_tokens", 0) or 0
    )
    if overlap_prefix_tokens:
        original_content["overlap_prefix_tokens"] = overlap_prefix_tokens
    source_pages = list(getattr(chunk_metadata, "source_pages", None) or [])
    page_end = getattr(chunk_metadata, "page_end", None)
    if source_pages:
        original_content["source_pages"] = source_pages
    if page_end is not None and page_end != page_number:
        original_content["page_end"] = page_end
    semantic_segment_id = getattr(chunk_metadata, "semantic_segment_id", None)
    if semantic_segment_id:
        original_content["semantic_segment_id"] = semantic_segment_id
    if getattr(chunk_metadata, "semantic_boundary_before", False):
        original_content["semantic_boundary_before"] = True
    parser_provenance = getattr(chunk_metadata, "parser_provenance", None)
    if isinstance(parser_provenance, dict):
        # Persist the route, predicted gain, consumed budget and verifier
        # result next to the source text so parser experiments remain auditable
        # after the transient Unstructured elements have been discarded.
        original_content["parser_provenance"] = parser_provenance
    image_ocr_mode = getattr(chunk_metadata, "image_ocr_mode", None)
    if image_ocr_mode:
        original_content["image_ocr"] = {
            "mode": str(image_ocr_mode),
            "engine": str(
                getattr(chunk_metadata, "image_ocr_engine", "none") or "none"
            ),
            "confidence": float(
                getattr(chunk_metadata, "image_ocr_confidence", 0.0) or 0.0
            ),
            "text_available": bool(
                getattr(chunk_metadata, "ocr_text_available", False)
            ),
        }
    if summary:
        original_content["summary"] = summary
    if content_data["tables"]:
        original_content["tables"] = content_data["tables"]
    if content_data["images"]:
        original_content["images"] = content_data["images"]
    if enrichment:
        original_content["retrieval_enrichment"] = enrichment

    toc = toc_fields(
        section_path if feature_settings.get("toc_hierarchy_enabled", True) else ""
    )
    auto_metadata = build_chunk_metadata(
        text=text,
        content_type=content_type,
        page_number=page_number,
        section_path=section_path,
        enrichment=enrichment,
    )

    # ── Section metadata for parent-child retrieval ──
    if is_parent_chunk:
        original_content["is_parent_chunk"] = True
        original_content["child_chunk_ids"] = list(
            getattr(chunk_metadata, "child_chunk_ids", None) or []
        )
        original_content["child_count"] = int(
            getattr(chunk_metadata, "child_count", 0) or 0
        )
        child_pages = list(getattr(chunk_metadata, "child_pages", None) or [])
        if child_pages:
            original_content["child_pages"] = child_pages
        parent_page_end = getattr(chunk_metadata, "page_end", None)
        if parent_page_end is not None:
            original_content["page_end"] = parent_page_end

    base_embedding_text = build_embedding_text(
        chunk, tokenizer=tokenizer, text_override=text
    )
    embedding_content = compose_embedding_content(
        base_text=base_embedding_text,
        enrichment_text=retrieval_text,
        tokenizer=tokenizer,
        max_sequence_tokens=appConfig["embedding_max_sequence_tokens"],
    )

    res = {
        "content": text,
        "_embedding_content": embedding_content,
        "original_content": original_content,
        "type": content_data["types"],
        "page_number": page_number,
        "char_count": len(text),
        "section_id": section_id,
        "section_path": section_path or None,
        "section_title": section_title_meta,
        "auto_metadata": auto_metadata,
        "generated_questions": list(enrichment.get("hypothetical_questions") or []),
        "generated_keywords": list(enrichment.get("literal_search_terms") or []),
        "is_enabled": True,
        **toc,
    }
    if parent_chunk_id:
        res["parent_chunk_id"] = str(parent_chunk_id)
    chunk_id = chunk.get("id") if isinstance(chunk, dict) else getattr(chunk, "id", None)
    if chunk_id:
        res["id"] = str(chunk_id)

    return (i, res)


def summarise_chunks(
    chunks,
    document_id,
    source_type="file",
    document_title="",
    feature_settings=None,
    ingestion_run_id: str | None = None,
):
    """
    Create user-friendly, searchable chunks concurrently using parallel worker threads.
    """
    try:
        total_chunks = len(chunks)
        max_workers = min(
            appConfig["llm_max_concurrency"],
            max(1, total_chunks),
        )
        logger.info(
            "summarisation_started",
            document_id=document_id,
            total_chunks=total_chunks,
            parallel_workers=max_workers,
        )
        step_interval = max(1, total_chunks // 10)
        update_status_in_database(
            document_id,
            ProcessingStatus.SUMMARISING,
            {
                ProcessingStatus.SUMMARISING.value: {
                    "current_chunk": 1,
                    "total_chunks": total_chunks,
                },
            },
            ingestion_run_id=ingestion_run_id,
        )

        feature_settings = feature_settings or {}
        auto_enrichment_enabled = bool(
            feature_settings.get("auto_enrichment_enabled", False)
        )
        should_enrich_any = (
            appConfig["summary_enabled"] or auto_enrichment_enabled
        ) and appConfig.get("enrichment_batch_enabled", True)

        precomputed_enrichments: dict[str, Any] = {}
        if should_enrich_any:
            from src.rag.ingestion.enrichment import create_batch_grounded_enrichment

            enrichment_items = []
            for i, chunk in enumerate(chunks):
                content_data = separate_content_types(chunk, source_type)
                original_text = content_data["text"] or ""
                text = normalize_persian_text(original_text)
                chunk_metadata = getattr(chunk, "metadata", None)
                category_depth = getattr(chunk_metadata, "category_depth", 0)
                if getattr(chunk_metadata, "is_parent_chunk", False):
                    continue
                content_type = {
                    2: "structured",
                    3: "table",
                    4: "image",
                    5: "code",
                }.get(category_depth, "text")
                is_visual = content_type == "image" or (
                    bool(content_data["images"]) and not bool(content_data["tables"])
                )
                if is_visual or content_type == "code" or not text:
                    continue

                section_path_meta = getattr(chunk_metadata, "section_path", None)
                section_path = (
                    section_path_meta
                    or " > ".join(content_data["section_titles"][-3:])
                )
                tokenizer = openAI["embeddings"].model.tokenizer
                token_count = len(
                    tokenizer(
                        text,
                        add_special_tokens=False,
                        truncation=False,
                    ).get("input_ids", [])
                )
                if (
                    bool(content_data["tables"])
                    or bool(content_data["images"])
                    or token_count
                    >= (48 if auto_enrichment_enabled else appConfig["summary_min_tokens"])
                ):
                    enrichment_items.append(
                        {
                            "item_id": str(i),
                            "text": text,
                            "content_type": content_type,
                            "tables": content_data["tables"],
                            "document_title": document_title,
                            "section_path": section_path,
                        }
                    )

            if enrichment_items:
                batch_size = appConfig.get("enrichment_batch_size", 5)
                max_batch_chars = appConfig.get(
                    "enrichment_batch_max_chars", 24000
                )
                batches: list[list[dict[str, Any]]] = []
                current_batch: list[dict[str, Any]] = []
                current_chars = 0
                for item in enrichment_items:
                    item_chars = len(str(item.get("text", ""))) + sum(
                        len(str(table)) for table in item.get("tables", [])
                    )
                    if current_batch and (
                        len(current_batch) >= batch_size
                        or current_chars + item_chars > max_batch_chars
                    ):
                        batches.append(current_batch)
                        current_batch = []
                        current_chars = 0
                    current_batch.append(item)
                    current_chars += item_chars
                if current_batch:
                    batches.append(current_batch)
                logger.info(
                    "batch_enrichment_started",
                    total_chunks_to_enrich=len(enrichment_items),
                    batch_count=len(batches),
                    batch_size=batch_size,
                    max_batch_chars=max_batch_chars,
                )
                with ThreadPoolExecutor(max_workers=max_workers) as batch_executor:
                    batch_futures = [
                        batch_executor.submit(
                            create_batch_grounded_enrichment,
                            batch,
                            max_questions=feature_settings.get("auto_question_count", 3),
                            max_keywords=feature_settings.get("auto_keyword_count", 12),
                        )
                        for batch in batches
                    ]
                    for future in as_completed(batch_futures):
                        try:
                            batch_res = future.result()
                            if batch_res:
                                precomputed_enrichments.update(batch_res)
                        except Exception as b_exc:
                            logger.warning(
                                "batch_enrichment_future_failed",
                                error=str(b_exc),
                            )

        tasks = [
            (
                i,
                chunk,
                document_id,
                source_type,
                total_chunks,
                document_title,
                feature_settings,
                precomputed_enrichments.get(str(i)),
            )
            for i, chunk in enumerate(chunks)
        ]
        processed_chunks_map = {}
        completed_count = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {
                executor.submit(_process_single_chunk, task): task[0] for task in tasks
            }
            for future in as_completed(future_to_index):
                i, processed_chunk = future.result()
                processed_chunks_map[i] = processed_chunk
                completed_count += 1

                if (
                    completed_count == 1
                    or completed_count == total_chunks
                    or completed_count % step_interval == 0
                ):
                    try:
                        update_status_in_database(
                            document_id,
                            ProcessingStatus.SUMMARISING,
                            {
                                ProcessingStatus.SUMMARISING.value: {
                                    "current_chunk": completed_count,
                                    "total_chunks": total_chunks,
                                },
                            },
                            ingestion_run_id=ingestion_run_id,
                        )
                    except Exception:
                        pass

        # Maintain exact original chunk ordering
        processed_chunks = [processed_chunks_map[i] for i in range(total_chunks)]
        logger.info(
            "summarisation_completed",
            document_id=document_id,
            processed_chunks=len(processed_chunks),
        )
        return processed_chunks
    except Exception as e:
        logger.error(
            "summarise_chunks_failed",
            document_id=document_id,
            error=str(e),
            exc_info=True,
        )
        raise Exception(f"Failed to summarise chunks: {str(e)}") from e


def vectorize_chunks_summary_and_store_in_database(
    processed_chunks,
    document_id,
    generation_id=None,
    previous_generation_id=None,
    context_groups=None,
    context_group_members=None,
    ingestion_run_id=None,
):
    """Embed chunks and durably replace the document's stored chunk set."""

    from src.rag.ingestion.chunk_persistence import vectorize_and_store_chunks

    if not generation_id:
        generation_id = str(uuid.uuid4())

    try:
        def status_callback(target_document_id, status, details=None):
            return update_status_in_database(
                target_document_id,
                status,
                details,
                ingestion_run_id=ingestion_run_id,
            )

        return vectorize_and_store_chunks(
            processed_chunks,
            document_id,
            generation_id=generation_id,
            previous_generation_id=previous_generation_id,
            context_groups=context_groups or [],
            context_group_members=context_group_members or [],
            embedding_model=openAI["embeddings"],
            oracle_client=oracle,
            app_config=appConfig,
            update_status=status_callback,
            ingestion_run_id=ingestion_run_id,
        )
    except Exception as exc:
        logger.exception(
            "vectorization_and_storage_failed",
            document_id=document_id,
            error=str(exc),
        )
        raise
