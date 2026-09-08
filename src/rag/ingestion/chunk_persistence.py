"""Embedding and durable replacement of document chunks.

The ingestion orchestrator deliberately passes its service clients into this
module.  That keeps the persistence boundary testable and prevents another
module-level singleton from becoming hidden infrastructure.
"""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Callable
from typing import Any

from src.config.logging import get_logger
from src.models.index import ProcessingStatus
from src.rag.ingestion.parent_child import is_parent_chunk_record, json_mapping
from src.rag.retrieval.bm25s_backend import invalidate_bm25s_indexes
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)


def _validated_uuid(value: Any, *, field: str) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{field} must be a valid UUID") from exc


def _validate_context_group_payloads(
    *,
    document_id: str,
    generation_id: str,
    chunk_ids: set[str],
    context_groups: list[dict[str, Any]],
    context_group_members: list[dict[str, Any]],
) -> None:
    """Reject cross-document or dangling relationships before any write occurs."""

    normalized_document_id = _validated_uuid(document_id, field="document_id")
    normalized_generation_id = _validated_uuid(generation_id, field="generation_id")
    normalized_chunk_ids = {
        _validated_uuid(chunk_id, field="document chunk id") for chunk_id in chunk_ids
    }
    group_ids: set[str] = set()
    for group in context_groups:
        group_id = _validated_uuid(group.get("id"), field="context group id")
        if group_id in group_ids:
            raise ValueError(f"Duplicate context group id {group_id}")
        group_ids.add(group_id)
        if (
            _validated_uuid(group.get("document_id"), field="context group document_id")
            != normalized_document_id
        ):
            raise ValueError(
                f"Context group {group_id} belongs to a different document"
            )
        if (
            _validated_uuid(
                group.get("generation_id"), field="context group generation_id"
            )
            != normalized_generation_id
        ):
            raise ValueError(
                f"Context group {group_id} belongs to a different generation"
            )

    seen_members: set[tuple[str, str]] = set()
    for member in context_group_members:
        group_id = _validated_uuid(
            member.get("context_group_id"), field="member context_group_id"
        )
        chunk_id = _validated_uuid(member.get("chunk_id"), field="member chunk_id")
        if group_id not in group_ids:
            raise ValueError(
                f"Context group member references unknown group {group_id}"
            )
        if chunk_id not in normalized_chunk_ids:
            raise ValueError(
                f"Context group member references missing chunk_id {chunk_id}"
            )
        member_key = (group_id, chunk_id)
        if member_key in seen_members:
            raise ValueError(f"Duplicate context group member {group_id}/{chunk_id}")
        seen_members.add(member_key)


def _validate_parent_child_rows(rows: list[dict[str, Any]]) -> None:
    """Reject dangling, cyclic or inconsistent parent relationships."""

    parent_ids = {
        str(row["id"]) for row in rows if is_parent_chunk_record(row)
    }
    actual_children: dict[str, list[str]] = {parent_id: [] for parent_id in parent_ids}
    for row in rows:
        row_id = str(row.get("id") or "")
        parent_id = row.get("parent_chunk_id")
        if row_id in parent_ids and parent_id:
            raise ValueError(f"Parent chunk {row_id} cannot reference another parent")
        if not parent_id:
            continue
        normalized_parent_id = str(parent_id)
        if normalized_parent_id == row_id:
            raise ValueError(f"Chunk {row_id} cannot be its own parent")
        if normalized_parent_id not in parent_ids:
            raise ValueError(
                f"Chunk {row_id} references missing parent {normalized_parent_id}"
            )
        actual_children[normalized_parent_id].append(row_id)

    for row in rows:
        parent_id = str(row.get("id") or "")
        if parent_id not in parent_ids:
            continue
        original = json_mapping(row.get("original_content"))
        declared = [str(value) for value in original.get("child_chunk_ids") or []]
        actual = actual_children[parent_id]
        if len(actual) < 2:
            raise ValueError(f"Parent chunk {parent_id} must own at least two children")
        if declared and declared != actual:
            raise ValueError(
                f"Parent chunk {parent_id} child IDs do not match persisted relations"
            )


def _retry(
    operation: Callable[[], Any],
    *,
    operation_name: str,
    attempts: int = 3,
    base_delay_seconds: float = 1.0,
) -> Any:
    """Run a transient external operation with bounded exponential backoff."""

    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if attempt >= attempts:
                raise
            wait_seconds = base_delay_seconds * (2 ** (attempt - 1))
            logger.warning(
                "external_operation_retry",
                operation=operation_name,
                attempt=attempt,
                wait_seconds=wait_seconds,
                error=str(exc),
            )
            time.sleep(wait_seconds)

    raise RuntimeError("retry loop exited unexpectedly")


def _status_payload(
    *,
    phase: str,
    current_batch: int,
    total_batches: int,
    processed_chunks: int,
    total_chunks: int,
    embedding_model: Any,
) -> dict[str, Any]:
    return {
        ProcessingStatus.VECTORIZATION.value: {
            "phase": phase,
            "current_batch": current_batch,
            "total_batches": total_batches,
            "processed_chunks": processed_chunks,
            "total_chunks": total_chunks,
            "device": getattr(embedding_model, "device", "unknown"),
        }
    }


def _validate_embedding_batch(
    vectors: Any,
    *,
    expected_count: int,
    expected_dimension: int,
) -> list[list[float]]:
    """Validate model output once; deterministic contract failures are not retried."""

    if hasattr(vectors, "tolist"):
        vectors = vectors.tolist()
    if not isinstance(vectors, (list, tuple)):
        raise ValueError("Embedding model must return a list of vectors")
    raw_vectors = list(vectors)
    if len(raw_vectors) != expected_count:
        raise ValueError(
            "Embedding batch cardinality mismatch: "
            f"received {len(raw_vectors)} vectors for {expected_count} texts"
        )

    result: list[list[float]] = []
    for vector_index, vector in enumerate(raw_vectors):
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        if not isinstance(vector, (list, tuple)):
            raise ValueError(
                "Embedding dimension validation failed: "
                f"vector {vector_index} is not a numeric sequence"
            )
        if len(vector) != expected_dimension:
            raise ValueError(
                "Embedding dimension validation failed: "
                f"vector {vector_index} has dimension {len(vector)}; "
                f"expected {expected_dimension}"
            )

        converted: list[float] = []
        for value in vector:
            try:
                numeric_value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "Embedding vectors must contain only numeric values"
                ) from exc
            if not math.isfinite(numeric_value):
                raise ValueError(
                    "Embedding validation failed: vectors contain non-finite values"
                )
            converted.append(numeric_value)
        if not any(value != 0.0 for value in converted):
            raise ValueError(
                "Embedding validation failed: vectors must have a positive norm"
            )
        result.append(converted)

    return result


def _delete_chunk_ids(
    oracle_client: Any,
    chunk_ids: list[str],
    *,
    operation_name: str,
    batch_size: int = 500,
) -> None:
    for start in range(0, len(chunk_ids), batch_size):
        batch_ids = chunk_ids[start : start + batch_size]
        _retry(
            lambda ids=batch_ids: (
                oracle_client.table("document_chunks").delete().in_("id", ids).execute()
            ),
            operation_name=operation_name,
        )


def _store_replacement_chunks(
    *,
    oracle_client: Any,
    document_id: str,
    processed_chunks: list[dict[str, Any]],
    embeddings: list[list[float] | None],
    embedding_model: Any,
    update_status: Callable[..., Any],
    generation_id: str,
    ingestion_run_id: str | None = None,
    previous_generation_id: str | None = None,
    context_groups: list[dict[str, Any]] | None = None,
    context_group_members: list[dict[str, Any]] | None = None,
    insert_batch_size: int = 50,
) -> list[str]:
    """Store a complete replacement and compensate failed partial inserts.

    IDs are assigned before the request and batches are upserted.  A response
    lost after a successful database write can therefore be retried idempotently,
    and every new row is known well enough to be removed on failure.
    """

    if len(processed_chunks) != len(embeddings):
        raise ValueError(
            "Embedding count does not match processed chunk count: "
            f"{len(embeddings)} embeddings for {len(processed_chunks)} chunks"
        )

    from src.rag.retrieval.local_search import materialized_lexical_search_text

    rows: list[dict[str, Any]] = []
    for index, (processed_chunk, embedding) in enumerate(
        zip(processed_chunks, embeddings, strict=True)
    ):
        row = {
            "id": str(uuid.uuid4()),
            **{
                key: value
                for key, value in processed_chunk.items()
                if not key.startswith("_")
            },
            "document_id": document_id,
            "chunk_index": index,
            "embedding": embedding,
        }
        if is_parent_chunk_record(row):
            # Parents are derived context records, never retrieval candidates.
            # Enforce this invariant at the final persistence boundary even if
            # a caller accidentally supplied an embedding.
            row["embedding"] = None
            row["lexical_content"] = None
        else:
            row["lexical_content"] = materialized_lexical_search_text(row)
        rows.append(row)

    new_chunk_ids = [
        _validated_uuid(row["id"], field="document chunk id") for row in rows
    ]
    if len(set(new_chunk_ids)) != len(new_chunk_ids):
        raise ValueError("Document chunk IDs must be unique within a generation")
    for row, normalized_id in zip(rows, new_chunk_ids, strict=True):
        row["id"] = normalized_id
    _validate_parent_child_rows(rows)
    total_batches = (len(rows) + insert_batch_size - 1) // insert_batch_size
    inserted_count = 0
    new_generation_id = generation_id

    groups = list(context_groups or [])
    members = list(context_group_members or [])
    if groups or members:
        _validate_context_group_payloads(
            document_id=document_id,
            generation_id=new_generation_id,
            chunk_ids=set(new_chunk_ids),
            context_groups=groups,
            context_group_members=members,
        )

    # Associate chunks with the new generation
    for row in rows:
        row["generation_id"] = new_generation_id

    try:
        for start in range(0, len(rows), insert_batch_size):
            batch = rows[start : start + insert_batch_size]
            result = _retry(
                lambda payload=batch: (
                    oracle_client.table("document_chunks")
                    .upsert(payload, on_conflict="id")
                    .execute()
                ),
                operation_name="upsert_document_chunk_batch",
            )
            returned = result.data or []
            if len(returned) != len(batch):
                raise RuntimeError(
                    "Chunk storage returned an incomplete batch: "
                    f"{len(returned)} of {len(batch)} rows"
                )
            inserted_count += len(returned)
            update_status(
                document_id,
                ProcessingStatus.VECTORIZATION,
                _status_payload(
                    phase="storage",
                    current_batch=(start // insert_batch_size) + 1,
                    total_batches=total_batches,
                    processed_chunks=inserted_count,
                    total_chunks=len(rows),
                    embedding_model=embedding_model,
                ),
            )

    except Exception:
        try:
            _delete_chunk_ids(
                oracle_client,
                new_chunk_ids,
                operation_name="rollback_new_document_chunks",
            )
        except Exception as cleanup_exc:
            logger.exception(
                "new_chunk_rollback_failed",
                document_id=document_id,
                error=str(cleanup_exc),
            )
        raise

    # Compare-and-Swap (CAS) to activate the new generation
    try:
        prev_gen = previous_generation_id

        def activate_rpc():
            return oracle_client.rpc(
                "activate_context_groups_and_generation",
                {
                    "p_document_id": document_id,
                    "p_new_generation_id": new_generation_id,
                    "p_previous_generation_id": prev_gen,
                    "p_context_groups": groups,
                    "p_context_group_members": members,
                    "p_ingestion_run_id": ingestion_run_id,
                },
            ).execute()

        max_attempts = 3
        activated = False
        current_active = prev_gen
        for attempt in range(max_attempts):
            try:
                # Use attempts=1 because we want to handle network timeouts explicitly in the loop
                act_res = _retry(
                    activate_rpc,
                    operation_name="activate_document_generation",
                    attempts=1,
                )
                response_row = act_res.data[0] if act_res.data else {}
                current_active = response_row.get("current_active_generation_id")
                activated = bool(response_row.get("activated", False)) and (
                    current_active == new_generation_id
                )
                break
            except Exception as net_exc:
                logger.warning(
                    "activate_document_generation_network_timeout", exc_info=net_exc
                )
                # Network Timeout Reconciliation
                recon_res = _retry(
                    lambda: (
                        oracle_client.table("project_documents")
                        .select("active_generation_id,ingestion_run_id")
                        .eq("id", document_id)
                        .execute()
                    ),
                    operation_name="reconcile_generation_after_timeout",
                )
                current_active = (
                    recon_res.data[0].get("active_generation_id")
                    if recon_res.data
                    else None
                )
                current_run = (
                    recon_res.data[0].get("ingestion_run_id")
                    if recon_res.data
                    else None
                )

                if current_active == new_generation_id and (
                    not ingestion_run_id
                    or str(current_run or "") == str(ingestion_run_id)
                ):
                    activated = True
                    break
                elif current_active == prev_gen:
                    if attempt < max_attempts - 1:
                        logger.warning(
                            "CAS activation timed out, but state is unchanged. Retrying..."
                        )
                        continue
                    else:
                        activated = False
                        break
                else:
                    logger.warning(
                        "CAS activation timed out, and a different generation took over. Cleaning up new generation."
                    )
                    activated = False
                    break

        if not activated:
            if current_active == prev_gen:
                raise RuntimeError(
                    "Concurrent ingestion CAS race condition: could not activate (state unchanged)."
                )
            else:
                raise RuntimeError(
                    "Concurrent ingestion CAS race condition: another process won the race."
                )

    except Exception as cas_exc:
        # Cleanup the new generation since we failed to activate it
        try:
            _delete_chunk_ids(
                oracle_client,
                new_chunk_ids,
                operation_name="rollback_unactivated_document_chunks",
            )
        except Exception:
            pass
        raise cas_exc

    # Activation is already committed. Cleanup is best-effort: stale generations
    # are hidden by retrieval filters and must not turn a successful ingestion
    # into a reported failure.
    try:
        if prev_gen:
            _retry(
                lambda: (
                    oracle_client.table("document_chunks")
                    .delete()
                    .eq("document_id", document_id)
                    .eq("generation_id", prev_gen)
                    .execute()
                ),
                operation_name="delete_previous_generation_chunks",
            )
        else:
            _retry(
                lambda: (
                    oracle_client.table("document_chunks")
                    .delete()
                    .eq("document_id", document_id)
                    .is_("generation_id", "null")
                    .execute()
                ),
                operation_name="delete_legacy_null_generation_chunks",
            )
    except Exception as cleanup_exc:
        logger.warning(
            "previous_generation_cleanup_deferred",
            document_id=document_id,
            previous_generation_id=prev_gen,
            error=str(cleanup_exc),
        )
    invalidate_bm25s_indexes([document_id])
    return new_chunk_ids


def vectorize_and_store_chunks(
    processed_chunks: list[dict[str, Any]],
    document_id: str,
    *,
    generation_id: str,
    embedding_model: Any,
    oracle_client: Any,
    app_config: dict[str, Any],
    update_status: Callable[..., Any],
    ingestion_run_id: str | None = None,
    previous_generation_id: str | None = None,
    context_groups: list[dict[str, Any]] | None = None,
    context_group_members: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Embed chunks in batches and durably replace their stored generation."""

    searchable_positions = [
        index
        for index, chunk in enumerate(processed_chunks)
        if not is_parent_chunk_record(chunk)
    ]
    embedding_texts = [
        normalize_persian_text(
            processed_chunks[index].get(
                "_embedding_content", processed_chunks[index]["content"]
            )
        )
        for index in searchable_positions
    ]
    batch_size = app_config["embedding_batch_size"]
    total_batches = (len(embedding_texts) + batch_size - 1) // batch_size
    embeddings: list[list[float] | None] = [None] * len(processed_chunks)
    embedded_count = 0

    update_status(
        document_id,
        ProcessingStatus.VECTORIZATION,
        _status_payload(
            phase="embedding",
            current_batch=0,
            total_batches=total_batches,
            processed_chunks=0,
            total_chunks=len(embedding_texts),
            embedding_model=embedding_model,
        ),
    )

    for start in range(0, len(embedding_texts), batch_size):
        texts = embedding_texts[start : start + batch_size]

        def embed_batch(batch_texts: list[str] = texts) -> list[list[float]]:
            return embedding_model.embed_documents(batch_texts)

        batch_embeddings = _validate_embedding_batch(
            _retry(embed_batch, operation_name="embed_document_chunk_batch"),
            expected_count=len(texts),
            expected_dimension=app_config["embedding_dimension"],
        )
        batch_positions = searchable_positions[start : start + len(batch_embeddings)]
        for position, embedding in zip(
            batch_positions, batch_embeddings, strict=True
        ):
            embeddings[position] = embedding
        embedded_count += len(batch_embeddings)
        update_status(
            document_id,
            ProcessingStatus.VECTORIZATION,
            _status_payload(
                phase="embedding",
                current_batch=(start // batch_size) + 1,
                total_batches=total_batches,
                processed_chunks=embedded_count,
                total_chunks=len(embedding_texts),
                embedding_model=embedding_model,
            ),
        )

    return _store_replacement_chunks(
        oracle_client=oracle_client,
        document_id=document_id,
        processed_chunks=processed_chunks,
        embeddings=embeddings,
        embedding_model=embedding_model,
        update_status=update_status,
        generation_id=generation_id,
        ingestion_run_id=ingestion_run_id,
        previous_generation_id=previous_generation_id,
        context_groups=context_groups,
        context_group_members=context_group_members,
    )
