"""Create or resume an isolated project and ingest a local evaluation folder."""

from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.index import appConfig  # noqa: E402
from src.rag.ingestion.index import process_document  # noqa: E402
from src.services.oracle_db import oracle  # noqa: E402

SUPPORTED_EXTENSIONS = {
    ".csv",
    ".doc",
    ".docx",
    ".htm",
    ".html",
    ".json",
    ".md",
    ".pdf",
    ".ppt",
    ".pptx",
    ".tsv",
    ".txt",
    ".xls",
    ".xlsm",
    ".xlsx",
    ".xltm",
    ".xltx",
}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _resolve_owner_id(explicit: str | None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    result = oracle.table("projects").select("clerk_id").execute()
    candidates = sorted(
        {
            str(item.get("clerk_id") or "").strip()
            for item in result.data or []
            if item.get("clerk_id")
        }
    )
    if not candidates:
        raise ValueError("No existing project owner was found; pass --owner-id")
    return candidates[0]


def _create_project(name: str, description: str, owner_id: str) -> str:
    project_result = (
        oracle.table("projects")
        .insert({"name": name, "description": description, "clerk_id": owner_id})
        .execute()
    )
    if not project_result.data:
        raise RuntimeError("Oracle did not return the created project")
    project_id = str(project_result.data[0]["id"])
    settings = {
        "project_id": project_id,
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
        "cross_language_enabled": True,
        "cross_language_targets": ["fa", "en"],
        "source_priority_enabled": True,
        "auto_enrichment_enabled": False,
        "auto_question_count": 3,
        "auto_keyword_count": 12,
        "toc_hierarchy_enabled": True,
        "history_query_rewrite_enabled": False,
        "history_query_rewrite_max_messages": 6,
    }
    settings_result = oracle.table("project_settings").insert(settings).execute()
    if not settings_result.data:
        oracle.table("projects").delete().eq("id", project_id).execute()
        raise RuntimeError("Project settings creation failed; project was rolled back")
    return project_id


def _existing_documents(project_id: str) -> dict[str, dict[str, Any]]:
    result = (
        oracle.table("project_documents")
        .select("id,filename,processing_status,s3_key")
        .eq("project_id", project_id)
        .execute()
    )
    return {str(item["filename"]): item for item in result.data or []}


def _register_document(path: Path, project_id: str, owner_id: str) -> str:
    document_uuid = str(uuid.uuid4())
    storage_key = f"projects/{project_id}/documents/{document_uuid}{path.suffix.lower()}"
    storage_root = Path(appConfig.get("local_storage_dir", "uploads"))
    destination = storage_root / Path(storage_key)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, destination)
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    result = (
        oracle.table("project_documents")
        .insert(
            {
                "project_id": project_id,
                "filename": path.name,
                "s3_key": storage_key,
                "file_size": path.stat().st_size,
                "file_type": mime_type,
                "source_type": "file",
                "processing_status": "queued",
                "clerk_id": owner_id,
            }
        )
        .execute()
    )
    if not result.data:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"Could not register {path.name}")
    return str(result.data[0]["id"])


def run(args: argparse.Namespace) -> dict[str, Any]:
    folder = Path(args.folder).resolve()
    if not folder.is_dir():
        raise ValueError(f"Evaluation folder does not exist: {folder}")
    output = Path(args.output)
    owner_id = _resolve_owner_id(args.owner_id)
    project_id = args.project_id or _create_project(
        args.project_name,
        "Isolated local RAG evaluation corpus",
        owner_id,
    )
    files = sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.casefold() in SUPPORTED_EXTENSIONS
    )
    if args.filename:
        files = [path for path in files if path.name == args.filename]
        if not files:
            raise ValueError(f"Filename not found in evaluation folder: {args.filename}")

    skipped = sorted(
        path.name
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.casefold() not in SUPPORTED_EXTENSIONS
    )
    report: dict[str, Any] = {
        "project_id": project_id,
        "project_name": args.project_name,
        "folder": "<local-evaluation-corpus>",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "supported_files": len(files),
        "skipped_unsupported": skipped,
        "documents": [],
    }
    _atomic_json(output, report)
    existing = _existing_documents(project_id)

    for index, path in enumerate(files, 1):
        previous = existing.get(path.name)
        if previous and str(previous.get("processing_status")).casefold() == "completed":
            report["documents"].append(
                {
                    "filename": path.name,
                    "document_id": previous["id"],
                    "status": "completed",
                    "resumed": True,
                }
            )
            _atomic_json(output, report)
            continue

        document_id = (
            str(previous["id"])
            if previous
            else _register_document(path, project_id, owner_id)
        )
        item = {
            "filename": path.name,
            "document_id": document_id,
            "status": "processing",
            "resumed": bool(previous),
        }
        report["documents"].append(item)
        _atomic_json(output, report)
        print(f"[{index}/{len(files)}] ingesting: {path.name}", file=sys.stderr)
        try:
            result = process_document(document_id) or {}
            item["status"] = "completed"
            item["chunks_created"] = result.get("chunks_created")
        except Exception as exc:
            item["status"] = "failed"
            item["error"] = f"{type(exc).__name__}: {exc}"
            _atomic_json(output, report)
            print(f"FAILED {path.name}: {exc}", file=sys.stderr)
            continue
        _atomic_json(output, report)

    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(output, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--project-id")
    parser.add_argument("--project-name", default="RAG Evaluation")
    parser.add_argument("--owner-id")
    parser.add_argument(
        "--filename",
        help="Process only one exact filename (useful for an isolated fallback).",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "evaluation" / "results" / "folder_ingestion.json"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    report = run(build_parser().parse_args(argv))
    print(
        json.dumps(
            {
                "project_id": report["project_id"],
                "completed": sum(
                    item["status"] == "completed" for item in report["documents"]
                ),
                "failed": sum(
                    item["status"] == "failed" for item in report["documents"]
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
