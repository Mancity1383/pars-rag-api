"""Versioned evidence contracts for reproducible live RAG evaluation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any


def evidence_fingerprint(chunks: list[dict[str, Any]]) -> str:
    """Fingerprint content and structural identity, independent of row order."""

    payload = []
    for chunk in sorted(chunks, key=lambda item: str(item.get("chunk_id") or "")):
        content = str(chunk.get("content") or "")
        payload.append(
            {
                "chunk_id": str(chunk.get("chunk_id") or ""),
                "document_id": str(chunk.get("document_id") or ""),
                "generation_id": str(chunk.get("generation_id") or ""),
                "revision": int(chunk.get("revision") or 1),
                "parent_chunk_id": str(chunk.get("parent_chunk_id") or ""),
                "section_id": str(chunk.get("section_id") or ""),
                "page": str(chunk.get("page") or ""),
                "chunk_type": str(chunk.get("chunk_type") or ""),
                "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        )
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_live_evidence(
    project_id: str,
    records: list[dict[str, Any]],
    *,
    fetch_chunks: Callable[[str, list[str]], dict[str, dict[str, Any]]],
    allow_legacy: bool = False,
    allow_unreviewed_tables: bool = False,
) -> dict[str, Any]:
    """Fail before collection when Golden evidence no longer matches the index."""

    expected_ids = list(
        dict.fromkeys(
            str(chunk_id)
            for record in records
            for chunk_id in (record.get("expected_chunk_ids") or [])
            if chunk_id
        )
    )
    current = fetch_chunks(str(project_id), expected_ids) if expected_ids else {}
    errors: list[str] = []
    legacy_records: list[str] = []
    unreviewed_table_records: list[str] = []
    stale_records: list[str] = []

    for index, record in enumerate(records):
        record_id = str(record.get("id") or f"record-{index}")
        metadata = record.get("metadata") or {}
        recorded_project = str(metadata.get("project_id") or "")
        if recorded_project and recorded_project != str(project_id):
            errors.append(
                f"{record_id}: project_id={recorded_project!r} does not match "
                f"live project {str(project_id)!r}"
            )

        contains_table = bool(
            metadata.get("contains_table")
            or "table"
            in {str(item).casefold() for item in metadata.get("content_types", [])}
            or str(record.get("question_type") or "").casefold()
            in {"table", "table_reasoning"}
        )
        if (
            record.get("answerable", True)
            and contains_table
            and metadata.get("human_reviewed") is not True
        ):
            unreviewed_table_records.append(record_id)

        chunk_ids = [str(value) for value in record.get("expected_chunk_ids") or []]
        if not chunk_ids:
            continue
        missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in current]
        inactive = [
            chunk_id
            for chunk_id in chunk_ids
            if chunk_id in current and not current[chunk_id].get("is_active", False)
        ]
        if missing or inactive:
            stale_records.append(record_id)
            errors.append(
                f"{record_id}: missing chunks={missing or '[]'}, "
                f"inactive-generation chunks={inactive or '[]'}"
            )
            continue

        recorded_fingerprint = str(metadata.get("evidence_fingerprint") or "")
        if not recorded_fingerprint:
            legacy_records.append(record_id)
            continue
        actual_fingerprint = evidence_fingerprint(
            [current[chunk_id] for chunk_id in chunk_ids]
        )
        if actual_fingerprint != recorded_fingerprint:
            stale_records.append(record_id)
            errors.append(
                f"{record_id}: evidence content/structure fingerprint changed"
            )

    if legacy_records and not allow_legacy:
        errors.append(
            f"{len(legacy_records)} record(s) use the legacy chunk-id-only evidence "
            "contract; regenerate the Golden set after re-indexing"
        )
    if unreviewed_table_records and not allow_unreviewed_tables:
        errors.append(
            f"{len(unreviewed_table_records)} answerable table record(s) are not "
            "human-reviewed; table answers can be locally grounded yet globally ambiguous"
        )
    if errors:
        raise ValueError(
            "live evaluation evidence preflight failed: " + "; ".join(errors)
        )

    return {
        "record_count": len(records),
        "expected_chunk_count": len(expected_ids),
        "legacy_record_count": len(legacy_records),
        "unreviewed_table_record_count": len(unreviewed_table_records),
        "stale_record_count": len(stale_records),
    }


def validate_release_annotations(records: list[dict[str, Any]]) -> None:
    """Require reproducible evidence and reviewed table labels for release gates."""

    legacy: list[str] = []
    unreviewed_tables: list[str] = []
    for index, record in enumerate(records):
        record_id = str(record.get("id") or f"record-{index}")
        metadata = record.get("metadata") or {}
        if record.get("expected_chunk_ids") and not metadata.get(
            "evidence_fingerprint"
        ):
            legacy.append(record_id)
        content_types = {
            str(item).casefold() for item in metadata.get("content_types", [])
        }
        contains_table = bool(
            metadata.get("contains_table")
            or "table" in content_types
            or str(record.get("question_type") or "").casefold()
            in {"table", "table_reasoning"}
        )
        if (
            record.get("answerable", True)
            and contains_table
            and metadata.get("human_reviewed") is not True
        ):
            unreviewed_tables.append(record_id)

    errors = []
    if legacy:
        errors.append(
            f"{len(legacy)} record(s) lack versioned evidence_fingerprint metadata"
        )
    if unreviewed_tables:
        errors.append(
            f"{len(unreviewed_tables)} answerable table record(s) lack "
            "metadata.human_reviewed=true"
        )
    if errors:
        raise ValueError(
            "release evidence annotation gate failed: " + "; ".join(errors)
        )


__all__ = [
    "evidence_fingerprint",
    "validate_live_evidence",
    "validate_release_annotations",
]
