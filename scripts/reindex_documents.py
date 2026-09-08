"""Safely rebuild stored chunks after ingestion/chunking changes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.rag.ingestion.index import process_document  # noqa: E402
from src.services.oracle_db import oracle  # noqa: E402

_ACTIVE_STATUSES = {
    "queued",
    "processing",
    "partitioning",
    "chunking",
    "summarising",
    "vectorization",
}


def _documents(
    *, project_id: str | None, document_ids: list[str]
) -> list[dict[str, Any]]:
    query = oracle.table("project_documents").select(
        "id,project_id,filename,source_type,processing_status"
    )
    if document_ids:
        query = query.in_("id", document_ids)
    elif project_id:
        query = query.eq("project_id", project_id)
    else:
        raise ValueError("Provide --project-id or at least one --document-id")
    return query.execute().data or []


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Re-index documents with durable chunk generation replacement.",
    )
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--project-id")
    scope.add_argument("--document-id", action="append", dest="document_ids")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--status",
        action="append",
        dest="statuses",
        help="Status to include; repeat for multiple values (default: completed).",
    )
    parser.add_argument(
        "--include-active",
        action="store_true",
        help="Also process documents whose ingestion status is currently active.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first failed document instead of continuing.",
    )
    args = parser.parse_args()

    documents = _documents(
        project_id=args.project_id,
        document_ids=args.document_ids or [],
    )
    included_statuses = {
        str(value).casefold() for value in (args.statuses or ["completed"])
    }
    matching_status = [
        document
        for document in documents
        if str(document.get("processing_status") or "").casefold() in included_statuses
    ]
    selected = [
        document
        for document in matching_status
        if args.include_active
        or str(document.get("processing_status") or "").casefold()
        not in _ACTIVE_STATUSES
    ]
    skipped_active = [
        document for document in matching_status if document not in selected
    ]
    skipped_status = [
        document for document in documents if document not in matching_status
    ]
    print(
        json.dumps(
            {
                "selected": [
                    {
                        "id": document.get("id"),
                        "filename": document.get("filename"),
                        "status": document.get("processing_status"),
                    }
                    for document in selected
                ],
                "included_statuses": sorted(included_statuses),
                "skipped_active": [document.get("id") for document in skipped_active],
                "skipped_status": [document.get("id") for document in skipped_status],
                "dry_run": args.dry_run,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.dry_run:
        return 0

    failures = []
    for position, document in enumerate(selected, start=1):
        document_id = str(document["id"])
        print(
            f"[{position}/{len(selected)}] reindexing "
            f"{document.get('filename') or document_id}"
        )
        try:
            result = process_document(document_id)
            print(json.dumps(result, ensure_ascii=False))
        except Exception as exc:
            failure = {
                "document_id": document_id,
                "filename": document.get("filename"),
                "error": str(exc),
            }
            failures.append(failure)
            print(json.dumps(failure, ensure_ascii=False))
            if args.stop_on_error:
                break

    print(
        json.dumps(
            {
                "processed": len(selected) - len(failures),
                "failed": failures,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
