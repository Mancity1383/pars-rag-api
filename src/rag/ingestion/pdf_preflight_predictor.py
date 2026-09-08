"""Cheap page-level PDF routing adapters.

The adapters deliberately expose one small contract even though the upstream
tools use different vocabularies.  A route describes the *minimum* parser
class a page should receive:

``native_fast``
    Use the PDF text layer without OCR or a layout model.
``layout``
    Preserve columns/tables with the layout-aware parser.
``fallback``
    Use the adaptive OCR/repair parser.

Unknown or malformed upstream results fail closed.  They never silently send a
page through the native fast path.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol


class PageRoute(str, Enum):
    NATIVE_FAST = "native_fast"
    LAYOUT = "layout"
    FALLBACK = "fallback"


@dataclass(frozen=True)
class PagePrediction:
    page_number: int
    route: PageRoute
    confidence: float
    reasons: tuple[str, ...] = ()
    has_table: bool = False
    has_columns: bool = False
    upstream_route: str | None = None
    decision_stage: str = "cheap"
    visual_backend: str | None = None
    visual_labels: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "route": self.route.value,
            "confidence": round(self.confidence, 6),
            "reasons": list(self.reasons),
            "has_table": self.has_table,
            "has_columns": self.has_columns,
            "upstream_route": self.upstream_route,
            "decision_stage": self.decision_stage,
            "visual_backend": self.visual_backend,
            "visual_labels": list(self.visual_labels),
        }


@dataclass(frozen=True)
class DocumentPrediction:
    backend: str
    page_count: int
    pages: tuple[PagePrediction, ...]
    elapsed_ms: float
    backend_elapsed_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def page_numbers(self, route: PageRoute) -> list[int]:
        return [page.page_number for page in self.pages if page.route == route]

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "page_count": self.page_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "backend_elapsed_ms": (
                round(self.backend_elapsed_ms, 3)
                if self.backend_elapsed_ms is not None
                else None
            ),
            "metadata": self.metadata,
            "pages": [page.to_dict() for page in self.pages],
        }


class PDFPreflightPredictor(Protocol):
    name: str

    def predict(self, filename: str | os.PathLike[str]) -> DocumentPrediction: ...


def _bounded_confidence(value: Any, default: float = 0.5) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _pdf_inspector_reason_map(items: Any) -> dict[int, tuple[str, ...]]:
    result: dict[int, tuple[str, ...]] = {}
    for item in items or []:
        page_number = getattr(item, "page", None)
        reasons = getattr(item, "reasons", None)
        if page_number is None and isinstance(item, dict):
            page_number = item.get("page")
            reasons = item.get("reasons")
        try:
            page_number = int(page_number)
        except (TypeError, ValueError):
            continue
        result[page_number] = tuple(str(reason) for reason in (reasons or []))
    return result


class PdfInspectorPredictor:
    """Adapter for Firecrawl's native ``pdf-inspector`` detector."""

    name = "pdf-inspector"

    def predict(self, filename: str | os.PathLike[str]) -> DocumentPrediction:
        source = str(Path(filename).resolve())
        started = perf_counter()
        try:
            import pdf_inspector
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "pdf-inspector is not installed; install pdf-inspector==0.2.6"
            ) from exc

        result = pdf_inspector.detect_pdf(source)
        page_count = int(getattr(result, "page_count", 0) or 0)
        if page_count < 1:
            raise RuntimeError("pdf-inspector returned an invalid page_count")

        ocr_pages = {int(page) for page in result.pages_needing_ocr}
        table_pages = {int(page) for page in result.pages_with_tables}
        column_pages = {int(page) for page in result.pages_with_columns}
        reason_map = _pdf_inspector_reason_map(result.ocr_reasons_by_page)
        document_confidence = _bounded_confidence(result.confidence)
        encoding_issue = bool(result.has_encoding_issues)

        pages: list[PagePrediction] = []
        for page_number in range(1, page_count + 1):
            has_table = page_number in table_pages
            has_columns = page_number in column_pages
            reasons = list(reason_map.get(page_number, ()))
            if page_number in ocr_pages:
                route = PageRoute.FALLBACK
                if not reasons:
                    reasons.append("pdf_inspector_requires_ocr")
            elif encoding_issue:
                # ``has_encoding_issues`` is document-level.  Without a safe
                # page attribution it is cheaper to over-route than to emit
                # corrupted text unnoticed.
                route = PageRoute.FALLBACK
                reasons.append("document_encoding_issues")
            elif has_table or has_columns:
                route = PageRoute.LAYOUT
                if has_table:
                    reasons.append("table_detected")
                if has_columns:
                    reasons.append("columns_detected")
            else:
                route = PageRoute.NATIVE_FAST
                reasons.append("text_layer_sufficient")

            pages.append(
                PagePrediction(
                    page_number=page_number,
                    route=route,
                    confidence=document_confidence,
                    reasons=tuple(dict.fromkeys(reasons)),
                    has_table=has_table,
                    has_columns=has_columns,
                    upstream_route=str(result.pdf_type),
                )
            )

        elapsed_ms = (perf_counter() - started) * 1000.0
        return DocumentPrediction(
            backend=self.name,
            page_count=page_count,
            pages=tuple(pages),
            elapsed_ms=elapsed_ms,
            backend_elapsed_ms=float(result.processing_time_ms),
            metadata={
                "pdf_type": str(result.pdf_type),
                "is_complex_layout": bool(result.is_complex_layout),
                "has_encoding_issues": encoding_issue,
            },
        )


_GLYPHRUSH_FALLBACK_ROUTES = {
    "ocr_fallback",
    "needs_fallback",
    "unsupported",
}
_GLYPHRUSH_LAYOUT_FLAGS = {"layout_uncertain", "table_uncertain"}
_GLYPHRUSH_FALLBACK_FLAGS = {
    "requires_ocr",
    "broken_encoding",
    "unsupported_feature",
}


class GlyphRushPredictor:
    """Adapter for the official GlyphRush ``inspect --pages`` JSON CLI."""

    name = "glyphrush"

    def __init__(
        self,
        binary: str | os.PathLike[str],
        *,
        timeout_seconds: float = 120.0,
        extra_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self.binary = str(Path(binary).resolve())
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.extra_path = str(Path(extra_path).resolve()) if extra_path else None

    def predict(self, filename: str | os.PathLike[str]) -> DocumentPrediction:
        if not Path(self.binary).is_file():
            raise RuntimeError(f"GlyphRush binary not found: {self.binary}")

        source = str(Path(filename).resolve())
        environment = os.environ.copy()
        if self.extra_path:
            environment["PATH"] = self.extra_path + os.pathsep + environment.get(
                "PATH", ""
            )
        started = perf_counter()
        completed = subprocess.run(
            [
                self.binary,
                "--backend",
                "lopdf",
                "inspect",
                source,
                "--pages",
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_seconds,
            env=environment,
            shell=False,
        )
        elapsed_ms = (perf_counter() - started) * 1000.0
        if completed.returncode != 0:
            message = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                f"GlyphRush inspect failed ({completed.returncode}): {message[:500]}"
            )
        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError("GlyphRush returned invalid JSON") from exc

        raw_pages = payload.get("pages")
        page_count = int(payload.get("page_count") or 0)
        if not isinstance(raw_pages, list) or page_count < 1:
            raise RuntimeError("GlyphRush returned an invalid inspect envelope")

        # Keep visually stored Persian glyphs out of the native path. The
        # layout parser preserves structure and may invoke OCR when needed.

        from src.rag.ingestion.pdf_rtl import pages_with_visual_persian_glyphs

        visual_glyph_pages = pages_with_visual_persian_glyphs(
            source,
            range(1, page_count + 1),
        )

        pages: list[PagePrediction] = []
        seen_pages: set[int] = set()
        backend_elapsed_us = 0
        for raw_page in raw_pages:
            page_number = int(raw_page.get("page_index", -1)) + 1
            if page_number < 1 or page_number > page_count or page_number in seen_pages:
                raise RuntimeError("GlyphRush returned invalid or duplicate page indices")
            seen_pages.add(page_number)

            upstream_route = str(raw_page.get("route") or "unknown")
            flags = {str(item) for item in (raw_page.get("quality_flags") or [])}
            reasons = [str(item) for item in (raw_page.get("reasons") or [])]
            if page_number in visual_glyph_pages:
                flags.add("layout_uncertain")
                reasons.append("visual_order_persian_glyphs")
            layout = raw_page.get("layout") or {}
            has_table = int(layout.get("table_blocks") or 0) > 0
            has_columns = any("column" in reason for reason in reasons)

            if (
                upstream_route in _GLYPHRUSH_FALLBACK_ROUTES
                or flags & _GLYPHRUSH_FALLBACK_FLAGS
            ):
                route = PageRoute.FALLBACK
            elif has_table or has_columns or flags & _GLYPHRUSH_LAYOUT_FLAGS:
                route = PageRoute.LAYOUT
            elif upstream_route == "native_fast_path":
                route = PageRoute.NATIVE_FAST
            else:
                # New/unknown upstream route: fail closed at page granularity.
                route = PageRoute.FALLBACK
                reasons.append(f"unknown_glyphrush_route:{upstream_route}")

            if flags:
                reasons.extend(f"quality_flag:{flag}" for flag in sorted(flags))
            timings = raw_page.get("timings") or {}
            backend_elapsed_us += sum(
                int(value or 0) for value in timings.values() if isinstance(value, int)
            )
            confidence = 0.95 if route == PageRoute.NATIVE_FAST and not flags else 0.8
            pages.append(
                PagePrediction(
                    page_number=page_number,
                    route=route,
                    confidence=confidence,
                    reasons=tuple(dict.fromkeys(reasons)),
                    has_table=has_table,
                    has_columns=has_columns,
                    upstream_route=upstream_route,
                )
            )

        if len(seen_pages) != page_count:
            raise RuntimeError(
                f"GlyphRush returned {len(seen_pages)} pages for page_count={page_count}"
            )
        pages.sort(key=lambda page: page.page_number)
        return DocumentPrediction(
            backend=self.name,
            page_count=page_count,
            pages=tuple(pages),
            elapsed_ms=elapsed_ms,
            backend_elapsed_ms=backend_elapsed_us / 1000.0,
            metadata={
                "backend": payload.get("backend"),
                "worker_count": payload.get("worker_count"),
                "warning_count": payload.get("warnings_count", 0),
                "parser_version": (payload.get("metadata") or {}).get(
                    "parser_version"
                ),
            },
        )


def make_preflight_predictor(
    backend: str,
    *,
    glyphrush_binary: str | os.PathLike[str] | None = None,
    glyphrush_runtime_dir: str | os.PathLike[str] | None = None,
    timeout_seconds: float = 120.0,
    visual_backend: str = "pp-doclayout-s",
    visual_python: str | os.PathLike[str] | None = None,
    visual_worker_script: str | os.PathLike[str] | None = None,
    visual_model_dir: str | os.PathLike[str] | None = None,
    visual_model_name: str = "PP-DocLayout-S",
    visual_device: str = "cpu",
    visual_threshold: float = 0.35,
    visual_render_scale: int = 1280,
    max_visual_pages: int = 12,
    max_visual_fraction: float = 0.08,
) -> PDFPreflightPredictor:
    normalized = backend.strip().lower().replace("_", "-")
    if normalized in {"pdf-inspector", "pdfinspector"}:
        return PdfInspectorPredictor()
    if normalized in {"glyphrush", "glyph-rush"}:
        if not glyphrush_binary:
            raise RuntimeError("PDF_PREFLIGHT_GLYPHRUSH_BIN is required for GlyphRush")
        return GlyphRushPredictor(
            glyphrush_binary,
            timeout_seconds=timeout_seconds,
            extra_path=glyphrush_runtime_dir,
        )
    if normalized in {"cascade", "glyphrush-cascade"}:
        if not glyphrush_binary:
            raise RuntimeError("PDF_PREFLIGHT_GLYPHRUSH_BIN is required for cascade")
        if not visual_python:
            raise RuntimeError("PDF_PREFLIGHT_VISUAL_PYTHON is required for cascade")
        if not visual_worker_script:
            visual_worker_script = Path(__file__).with_name("paddle_layout_worker.py")
        from src.rag.ingestion.pdf_layout_cascade import (
            CascadePreflightPredictor,
            SubprocessVisualLayoutDetector,
        )

        base = GlyphRushPredictor(
            glyphrush_binary,
            timeout_seconds=timeout_seconds,
            extra_path=glyphrush_runtime_dir,
        )
        visual = SubprocessVisualLayoutDetector(
            backend=visual_backend,
            python_executable=visual_python,
            worker_script=visual_worker_script,
            model_dir=visual_model_dir,
            model_name=visual_model_name,
            device=visual_device,
            threshold=visual_threshold,
            render_scale=visual_render_scale,
            startup_timeout_seconds=timeout_seconds,
            request_timeout_seconds=timeout_seconds,
        )
        return CascadePreflightPredictor(
            base,
            visual,
            max_visual_pages=max_visual_pages,
            max_visual_fraction=max_visual_fraction,
        )
    raise ValueError(
        "PDF preflight backend must be 'pdf-inspector', 'glyphrush', or 'cascade'"
    )


__all__ = [
    "DocumentPrediction",
    "GlyphRushPredictor",
    "PagePrediction",
    "PageRoute",
    "PdfInspectorPredictor",
    "make_preflight_predictor",
]
