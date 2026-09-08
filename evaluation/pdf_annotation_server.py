"""Local-only HTTP backend for blinded PDF annotation assignments."""

from __future__ import annotations

import copy
import json
import mimetypes
import re
import shutil
import threading
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from evaluation.jsonl import load_jsonl_rows
from evaluation.pdf_annotation import (
    ACQUISITIONS,
    BLOCK_TYPES,
    LANGUAGES,
    LAYOUT_FLAGS,
    LEGIBILITY,
    STATUSES,
    AnnotationValidationError,
    validate_annotation_row,
    validate_image_hashes,
)

MAX_REQUEST_BYTES = 8 * 1024 * 1024
IMMUTABLE_FIELDS = (
    "schema_version",
    "annotation_id",
    "document_id",
    "source_file",
    "source_page_number",
    "page_image",
    "selection_tags",
    "selection_notes",
    "assignment",
)


def _safe_filename(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("._") or "annotation"


class AnnotationStore:
    """Thread-safe assignment store with validation and atomic snapshots."""

    def __init__(self, assignment_path: Path):
        self.path = assignment_path.resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Assignment file not found: {self.path}")
        self.base_dir = self.path.parent
        self.rows = load_jsonl_rows(self.path)
        if not self.rows:
            raise ValueError("Assignment has no rows")
        self.order = [str(row.get("annotation_id") or "") for row in self.rows]
        if any(not value for value in self.order) or len(self.order) != len(
            set(self.order)
        ):
            raise ValueError("Assignment contains missing or duplicate annotation IDs")
        self.by_id = dict(zip(self.order, self.rows, strict=True))
        slots = {
            str((row.get("assignment") or {}).get("annotator_slot") or "")
            for row in self.rows
        }
        if len(slots) != 1 or not next(iter(slots)):
            raise ValueError("Assignment must contain exactly one annotator slot")
        self.slot = next(iter(slots))
        for row in self.rows:
            validate_annotation_row(row)
        validate_image_hashes(self.rows, self.base_dir)
        self._lock = threading.RLock()

    def list_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "annotation_id": annotation_id,
                    "source_page_number": row["source_page_number"],
                    "source_file": Path(str(row["source_file"])).name,
                    "selection_tags": row.get("selection_tags") or [],
                    "status": (row.get("gold") or {}).get("status"),
                    "image_url": f"/api/tasks/{annotation_id}/image",
                }
                for annotation_id in self.order
                for row in (self.by_id[annotation_id],)
            ]

    def get(self, annotation_id: str) -> dict[str, Any]:
        with self._lock:
            if annotation_id not in self.by_id:
                raise KeyError(annotation_id)
            row = copy.deepcopy(self.by_id[annotation_id])
            row["page_image_url"] = f"/api/tasks/{annotation_id}/image"
            return row

    def image_path(self, annotation_id: str) -> Path:
        with self._lock:
            if annotation_id not in self.by_id:
                raise KeyError(annotation_id)
            relative = str(self.by_id[annotation_id]["page_image"]["file"])
        resolved = (self.base_dir / relative).resolve()
        allowed_root = self.base_dir.parent.resolve()
        if resolved != allowed_root and allowed_root not in resolved.parents:
            raise PermissionError("Page image escapes the annotation pack")
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        return resolved

    def _backup(self, annotation_id: str) -> Path:
        backup_dir = self.base_dir / "backups" / self.path.stem
        backup_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        destination = backup_dir / (
            f"{timestamp}__{_safe_filename(annotation_id)}__{self.path.name}"
        )
        shutil.copy2(self.path, destination)
        return destination

    def _write_atomic(self) -> None:
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for annotation_id in self.order:
                stream.write(
                    json.dumps(self.by_id[annotation_id], ensure_ascii=False) + "\n"
                )
        temporary.replace(self.path)

    def save(self, annotation_id: str, submitted: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if annotation_id not in self.by_id:
                raise KeyError(annotation_id)
            if not isinstance(submitted, dict):
                raise AnnotationValidationError(
                    "Submitted annotation must be an object"
                )
            existing = self.by_id[annotation_id]
            candidate = copy.deepcopy(existing)
            for field in IMMUTABLE_FIELDS:
                if field in submitted and submitted[field] != existing.get(field):
                    raise AnnotationValidationError(f"Immutable field changed: {field}")
            if not isinstance(submitted.get("gold"), dict):
                raise AnnotationValidationError("Submitted gold object is required")
            if not isinstance(submitted.get("annotation_provenance"), dict):
                raise AnnotationValidationError(
                    "Submitted annotation_provenance object is required"
                )
            candidate["gold"] = copy.deepcopy(submitted["gold"])
            candidate["annotation_provenance"] = copy.deepcopy(
                submitted["annotation_provenance"]
            )
            require_complete = candidate["gold"].get("status") in {
                "complete",
                "adjudicated",
            }
            validate_annotation_row(candidate, require_complete=require_complete)
            backup_path = self._backup(annotation_id)
            self.by_id[annotation_id] = candidate
            try:
                self._write_atomic()
            except Exception:
                self.by_id[annotation_id] = existing
                raise
            return {
                "row": self.get(annotation_id),
                "backup": str(backup_path.relative_to(self.base_dir)),
                "saved_at": datetime.now(UTC).isoformat(),
            }

    def validate_all(self) -> dict[str, Any]:
        errors = []
        complete = 0
        with self._lock:
            for annotation_id in self.order:
                row = self.by_id[annotation_id]
                status = (row.get("gold") or {}).get("status")
                try:
                    validate_annotation_row(
                        row,
                        require_complete=status in {"complete", "adjudicated"},
                    )
                    if status in {"complete", "adjudicated"}:
                        complete += 1
                except AnnotationValidationError as exc:
                    errors.append({"annotation_id": annotation_id, "error": str(exc)})
        return {
            "slot": self.slot,
            "pages": len(self.order),
            "complete": complete,
            "errors": errors,
            "ready": complete == len(self.order) and not errors,
        }


class AnnotationRequestHandler(BaseHTTPRequestHandler):
    server_version = "ParsIngestAnnotation/1.0"

    @property
    def annotation_server(self) -> "AnnotationHTTPServer":
        return self.server  # type: ignore[return-value]

    def log_message(self, format: str, *args: Any) -> None:
        del format, args
        return

    def _json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; "
            "img-src 'self' data:; connect-src 'self'",
        )
        self.end_headers()
        self.wfile.write(encoded)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def _static(self, path: Path) -> None:
        static_root = self.annotation_server.static_dir.resolve()
        resolved = path.resolve()
        if resolved != static_root and static_root not in resolved.parents:
            self._error(HTTPStatus.FORBIDDEN, "Static path is outside UI root")
            return
        if not resolved.is_file():
            self._error(HTTPStatus.NOT_FOUND, "Asset not found")
            return
        content = resolved.read_bytes()
        mime = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/api/config":
            store = self.annotation_server.store
            self._json(
                {
                    "slot": store.slot,
                    "assignment_file": store.path.name,
                    "enums": {
                        "statuses": sorted(STATUSES),
                        "languages": sorted(LANGUAGES),
                        "acquisitions": sorted(ACQUISITIONS),
                        "legibility": sorted(LEGIBILITY),
                        "block_types": sorted(BLOCK_TYPES),
                        "layout_flags": sorted(LAYOUT_FLAGS),
                    },
                    "validation": store.validate_all(),
                }
            )
            return
        if path == "/api/tasks":
            self._json(self.annotation_server.store.list_tasks())
            return
        match = re.fullmatch(r"/api/tasks/([^/]+)", path)
        if match:
            try:
                self._json(self.annotation_server.store.get(match.group(1)))
            except KeyError:
                self._error(HTTPStatus.NOT_FOUND, "Annotation not found")
            return
        image_match = re.fullmatch(r"/api/tasks/([^/]+)/image", path)
        if image_match:
            try:
                image_path = self.annotation_server.store.image_path(
                    image_match.group(1)
                )
            except (KeyError, FileNotFoundError):
                self._error(HTTPStatus.NOT_FOUND, "Page image not found")
                return
            except PermissionError as exc:
                self._error(HTTPStatus.FORBIDDEN, str(exc))
                return
            self._static_binary(image_path)
            return
        if path == "/api/export":
            content = self.annotation_server.store.path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="{self.annotation_server.store.path.name}"',
            )
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return
        asset = "index.html" if path == "/" else path.lstrip("/")
        self._static(self.annotation_server.static_dir / asset)

    def _static_binary(self, path: Path) -> None:
        content = path.read_bytes()
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "private, max-age=60")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as exc:
            raise AnnotationValidationError("Invalid Content-Length") from exc
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise AnnotationValidationError("Request body size is invalid")
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AnnotationValidationError("Request body is not valid JSON") from exc
        if not isinstance(payload, dict):
            raise AnnotationValidationError("Request JSON must be an object")
        return payload

    def do_PUT(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        match = re.fullmatch(r"/api/tasks/([^/]+)", path)
        if not match:
            self._error(HTTPStatus.NOT_FOUND, "Route not found")
            return
        try:
            submitted = self._read_json()
            result = self.annotation_server.store.save(match.group(1), submitted)
            self._json(result)
        except KeyError:
            self._error(HTTPStatus.NOT_FOUND, "Annotation not found")
        except AnnotationValidationError as exc:
            self._error(HTTPStatus.UNPROCESSABLE_ENTITY, str(exc))
        except Exception as exc:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Save failed: {exc}")

    def do_POST(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        if path == "/api/validate-all":
            self._json(self.annotation_server.store.validate_all())
            return
        self._error(HTTPStatus.NOT_FOUND, "Route not found")


class AnnotationHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        store: AnnotationStore,
        static_dir: Path,
    ):
        self.store = store
        self.static_dir = static_dir.resolve()
        if not (self.static_dir / "index.html").is_file():
            raise FileNotFoundError(f"Annotation UI is missing: {self.static_dir}")
        super().__init__(address, AnnotationRequestHandler)


__all__ = ["AnnotationHTTPServer", "AnnotationStore"]
