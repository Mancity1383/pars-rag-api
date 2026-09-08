"""Budget-aware, page-level cascade for PDF parser routing.

The first stage combines an existing cheap predictor (normally GlyphRush)
with inexpensive PyMuPDF page signals.  Only ambiguous pages are rendered and
sent to a visual layout detector.  Hard OCR/text-layer failures are terminal:
the visual stage is never allowed to downgrade them.

The module intentionally keeps visual inference behind a small protocol so
PP-DocLayout-S and DocLayout-YOLO can be benchmarked under the same policy.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import queue
import subprocess
import threading
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

from src.config.index import appConfig
from src.rag.ingestion.pdf_preflight_predictor import (
    DocumentPrediction,
    PagePrediction,
    PageRoute,
    PDFPreflightPredictor,
)
from src.rag.ingestion.pdf_text_quality import (
    CRITICAL_NATIVE_TEXT_REASONS,
    evaluate_text_quality,
)


@dataclass(frozen=True)
class CheapPageSignals:
    """Language-aware signals extracted without rasterization or OCR."""

    page_number: int
    text_chars: int = 0
    rtl_chars: int = 0
    latin_chars: int = 0
    mixed_rtl_ltr: bool = False
    widget_count: int = 0
    annotation_count: int = 0
    text_block_count: int = 0
    drawing_line_count: int = 0
    image_coverage: float = 0.0
    has_columns: bool = False
    broken_text_layer: bool = False
    reasons: tuple[str, ...] = ()

    @property
    def is_structurally_suspicious(self) -> bool:
        return bool(
            self.mixed_rtl_ltr
            or self.widget_count
            or self.has_columns
            or self.drawing_line_count >= 12
            or self.annotation_count >= 3
            or self.image_coverage >= 0.18
        )


@dataclass(frozen=True)
class VisualBox:
    label: str
    score: float
    coordinate: tuple[float, float, float, float]


@dataclass(frozen=True)
class VisualPagePrediction:
    page_number: int
    width: float
    height: float
    boxes: tuple[VisualBox, ...]

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(box.label for box in self.boxes))


class CheapPageProfiler(Protocol):
    def profile(
        self, filename: str | os.PathLike[str], page_numbers: list[int]
    ) -> dict[int, CheapPageSignals]: ...


class VisualLayoutDetector(Protocol):
    name: str

    def predict_pages(
        self, filename: str | os.PathLike[str], page_numbers: list[int]
    ) -> dict[int, VisualPagePrediction]: ...


def _strong_script_counts(text: str) -> tuple[int, int]:
    rtl = 0
    latin = 0
    for character in text:
        codepoint = ord(character)
        if (
            0x0590 <= codepoint <= 0x08FF
            or 0xFB1D <= codepoint <= 0xFDFF
            or 0xFE70 <= codepoint <= 0xFEFF
        ):
            rtl += 1
        elif (
            0x0041 <= codepoint <= 0x005A
            or 0x0061 <= codepoint <= 0x007A
            or 0x00C0 <= codepoint <= 0x024F
        ):
            latin += 1
    return rtl, latin


def _looks_like_columns(blocks: list[Any], page_width: float) -> bool:
    candidates: list[tuple[float, float, float, float]] = []
    for block in blocks:
        if len(block) < 5 or len(str(block[4] or "").strip()) < 20:
            continue
        x0, y0, x1, y1 = map(float, block[:4])
        if x1 > x0 and y1 > y0:
            candidates.append((x0, y0, x1, y1))
    if len(candidates) < 4 or page_width <= 0:
        return False

    left = [block for block in candidates if block[2] <= page_width * 0.58]
    right = [block for block in candidates if block[0] >= page_width * 0.42]
    if len(left) < 2 or len(right) < 2:
        return False
    overlap_pairs = 0
    for left_block in left:
        for right_block in right:
            vertical_overlap = min(left_block[3], right_block[3]) - max(
                left_block[1], right_block[1]
            )
            if vertical_overlap > 0:
                overlap_pairs += 1
                if overlap_pairs >= 2:
                    return True
    return False


def _drawing_line_count(drawings: list[Any]) -> int:
    count = 0
    for drawing in drawings:
        for item in drawing.get("items", ()) if isinstance(drawing, dict) else ():
            if item and item[0] in {"l", "re", "qu"}:
                count += 1
    return count


class PyMuPDFCheapProfiler:
    """Extract cheap geometry/text signals from selected PDF pages."""

    def profile(
        self, filename: str | os.PathLike[str], page_numbers: list[int]
    ) -> dict[int, CheapPageSignals]:
        if not page_numbers:
            return {}
        try:
            import pymupdf as fitz
        except ImportError as exc:  # pragma: no cover - deployment dependent
            try:
                import fitz  # type: ignore[no-redef]
            except ImportError:
                raise RuntimeError(
                    "PyMuPDF is required by the cascade profiler"
                ) from exc

        result: dict[int, CheapPageSignals] = {}
        with fitz.open(str(filename)) as document:
            for page_number in sorted(set(page_numbers)):
                if not 1 <= page_number <= len(document):
                    continue
                page = document[page_number - 1]
                reasons: list[str] = []
                try:
                    text = page.get_text("text") or ""
                    blocks = page.get_text("blocks", sort=True) or []
                except Exception:  # noqa: BLE001 - malformed PDF isolation
                    text, blocks = "", []
                    reasons.append("pymupdf_text_extraction_failed")

                rtl_chars, latin_chars = _strong_script_counts(text)
                mixed = rtl_chars >= 12 and latin_chars >= 12
                if mixed:
                    reasons.append("mixed_rtl_ltr_text")

                try:
                    widgets = list(page.widgets() or [])
                except Exception:  # noqa: BLE001 - malformed widget tree
                    widgets = []
                if widgets:
                    reasons.append("interactive_form_widgets")

                try:
                    annotations = list(page.annots() or [])
                except Exception:  # noqa: BLE001 - malformed annotation tree
                    annotations = []

                try:
                    drawings = page.get_drawings() or []
                except Exception:  # noqa: BLE001 - malformed vector content
                    drawings = []
                line_count = _drawing_line_count(drawings)
                if line_count >= 12:
                    reasons.append("dense_vector_rules")

                page_area = max(1.0, float(page.rect.width * page.rect.height))
                image_coverage = 0.0
                try:
                    for image in page.get_images(full=True) or []:
                        for rectangle in page.get_image_rects(image[0]) or []:
                            image_coverage = max(
                                image_coverage,
                                float(rectangle.width * rectangle.height) / page_area,
                            )
                except Exception:  # noqa: BLE001 - malformed image references
                    reasons.append("pymupdf_image_geometry_failed")
                if image_coverage >= 0.18:
                    reasons.append("material_image_region")

                has_columns = _looks_like_columns(blocks, float(page.rect.width))
                if has_columns:
                    reasons.append("geometric_multi_column")

                text_quality = evaluate_text_quality(text)
                replacement_count = text.count("\ufffd") + text.count("\x00")
                quality_reasons = set(text_quality.get("reasons", ()))
                broken_text = bool(
                    len(text.strip()) >= 40
                    and (
                        replacement_count / max(1, len(text)) >= 0.01
                        or (
                            text_quality.get("characters", 0) >= 80
                            and (
                                float(text_quality.get("score", 0.0))
                                < float(appConfig.get("pdf_min_partition_page_quality", 0.62))
                                or bool(CRITICAL_NATIVE_TEXT_REASONS & quality_reasons)
                            )
                        )
                    )
                )
                if broken_text:
                    reasons.append("broken_text_layer")
                    reasons.extend(
                        f"native_text_quality:{reason}"
                        for reason in sorted(quality_reasons)
                    )

                result[page_number] = CheapPageSignals(
                    page_number=page_number,
                    text_chars=len(text.strip()),
                    rtl_chars=rtl_chars,
                    latin_chars=latin_chars,
                    mixed_rtl_ltr=mixed,
                    widget_count=len(widgets),
                    annotation_count=len(annotations),
                    text_block_count=len(blocks),
                    drawing_line_count=line_count,
                    image_coverage=min(1.0, image_coverage),
                    has_columns=has_columns,
                    broken_text_layer=broken_text,
                    reasons=tuple(reasons),
                )
        return result


class SubprocessVisualLayoutDetector:
    """Persistent JSON-lines client for the isolated visual model runtime."""

    _READY_PREFIX = "PARSING_READY\t"
    _RESULT_PREFIX = "PARSING_RESULT\t"

    def __init__(
        self,
        *,
        backend: str,
        python_executable: str | os.PathLike[str],
        worker_script: str | os.PathLike[str],
        model_dir: str | os.PathLike[str] | None = None,
        model_name: str = "PP-DocLayout-S",
        device: str = "cpu",
        threshold: float = 0.35,
        render_scale: int = 1280,
        startup_timeout_seconds: float = 90.0,
        request_timeout_seconds: float = 120.0,
    ) -> None:
        self.name = backend.strip().lower().replace("_", "-")
        self.python_executable = str(Path(python_executable).resolve())
        self.worker_script = str(Path(worker_script).resolve())
        self.model_dir = str(Path(model_dir).resolve()) if model_dir else None
        self.model_name = model_name
        self.device = device
        self.threshold = max(0.05, min(0.95, float(threshold)))
        self.render_scale = max(768, min(2048, int(render_scale)))
        self.startup_timeout_seconds = max(10.0, float(startup_timeout_seconds))
        self.request_timeout_seconds = max(10.0, float(request_timeout_seconds))
        self._process: subprocess.Popen[str] | None = None
        self._messages: queue.Queue[str | None] = queue.Queue()
        self._logs: deque[str] = deque(maxlen=80)
        self._lock = threading.Lock()
        atexit.register(self.close)

    def _start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        if not Path(self.python_executable).is_file():
            raise RuntimeError(
                f"Visual worker Python not found: {self.python_executable}"
            )
        if not Path(self.worker_script).is_file():
            raise RuntimeError(f"Visual worker script not found: {self.worker_script}")

        command = [
            self.python_executable,
            "-u",
            self.worker_script,
            "--backend",
            self.name,
            "--model-name",
            self.model_name,
            "--device",
            self.device,
            "--threshold",
            str(self.threshold),
            "--render-scale",
            str(self.render_scale),
        ]
        if self.model_dir:
            command.extend(["--model-dir", self.model_dir])
        environment = os.environ.copy()
        environment.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        self._messages = queue.Queue()
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=environment,
            shell=False,
        )

        def _reader() -> None:
            process = self._process
            if process is None or process.stdout is None:
                return
            for line in process.stdout:
                self._messages.put(line.rstrip("\r\n"))
            self._messages.put(None)

        threading.Thread(target=_reader, daemon=True).start()
        deadline = perf_counter() + self.startup_timeout_seconds
        while True:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                self.close()
                raise RuntimeError("Visual layout worker startup timed out")
            try:
                message = self._messages.get(timeout=remaining)
            except queue.Empty as exc:
                self.close()
                raise RuntimeError("Visual layout worker startup timed out") from exc
            if message is None:
                details = "\n".join(self._logs)
                raise RuntimeError(
                    f"Visual layout worker exited during startup: {details}"
                )
            if message.startswith(self._READY_PREFIX):
                payload = json.loads(message[len(self._READY_PREFIX) :])
                if payload.get("status") != "ready":
                    raise RuntimeError(f"Visual worker did not become ready: {payload}")
                return
            self._logs.append(message)

    def predict_pages(
        self, filename: str | os.PathLike[str], page_numbers: list[int]
    ) -> dict[int, VisualPagePrediction]:
        requested = sorted({int(page) for page in page_numbers if int(page) > 0})
        if not requested:
            return {}
        with self._lock:
            self._start()
            process = self._process
            if process is None or process.stdin is None:
                raise RuntimeError("Visual layout worker is unavailable")
            request_id = uuid.uuid4().hex
            process.stdin.write(
                json.dumps(
                    {
                        "request_id": request_id,
                        "filename": str(Path(filename).resolve()),
                        "page_numbers": requested,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            process.stdin.flush()

            deadline = perf_counter() + self.request_timeout_seconds
            while True:
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    self.close()
                    raise RuntimeError("Visual layout inference timed out")
                try:
                    message = self._messages.get(timeout=remaining)
                except queue.Empty as exc:
                    self.close()
                    raise RuntimeError("Visual layout inference timed out") from exc
                if message is None:
                    details = "\n".join(self._logs)
                    self.close()
                    raise RuntimeError(f"Visual layout worker exited: {details}")
                if not message.startswith(self._RESULT_PREFIX):
                    self._logs.append(message)
                    continue
                payload = json.loads(message[len(self._RESULT_PREFIX) :])
                if payload.get("request_id") != request_id:
                    continue
                if payload.get("error"):
                    raise RuntimeError(str(payload["error"]))

                predictions: dict[int, VisualPagePrediction] = {}
                for item in payload.get("pages") or []:
                    boxes = tuple(
                        VisualBox(
                            label=str(box.get("label") or "unknown").casefold(),
                            score=float(box.get("score") or 0.0),
                            coordinate=tuple(
                                float(value)
                                for value in (box.get("coordinate") or [0, 0, 0, 0])
                            ),
                        )
                        for box in item.get("boxes") or []
                        if len(box.get("coordinate") or []) == 4
                    )
                    page_number = int(item["page_number"])
                    predictions[page_number] = VisualPagePrediction(
                        page_number=page_number,
                        width=float(item.get("width") or 1.0),
                        height=float(item.get("height") or 1.0),
                        boxes=boxes,
                    )
                missing = set(requested) - set(predictions)
                if missing:
                    raise RuntimeError(
                        f"Visual worker omitted pages: {sorted(missing)}"
                    )
                return predictions

    def close(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        try:
            if process.stdin:
                process.stdin.close()
        except OSError:
            pass
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()


_HARD_FALLBACK_MARKERS = {
    "quality_flag:requires_ocr",
    "quality_flag:broken_encoding",
    "document_encoding_issues",
    "high_image_coverage_without_native_text",
    "rotated_page",
}

_STRUCTURAL_LABELS = {
    "algorithm",
    "chart",
    "chemicalblock",
    "code",
    "diagram",
    "equation",
    "figure",
    "form",
    "formula",
    "seal",
    "sidebartext",
    "table",
    "tableofcontents",
}

_TEXT_LABELS = {
    "abstract",
    "bibliography",
    "doc_title",
    "paragraph_title",
    "reference",
    "references",
    "sectionheader",
    "text",
}


def _is_hard_fallback(page: PagePrediction, signals: CheapPageSignals | None) -> bool:
    reasons = set(page.reasons)
    if any(reason.startswith("unknown_glyphrush_route:") for reason in reasons):
        return True
    if reasons & _HARD_FALLBACK_MARKERS:
        return True
    return bool(signals and signals.broken_text_layer)


def _has_confident_cheap_layout(
    page: PagePrediction, signals: CheapPageSignals | None
) -> bool:
    """Promote high-precision geometry without paying for raster inference."""
    if not signals:
        return bool(page.has_table or page.has_columns)
    return bool(
        page.has_table
        or page.has_columns
        or signals.widget_count > 0
        or signals.has_columns
        or signals.drawing_line_count >= 40
        or (
            page.route in {PageRoute.LAYOUT, PageRoute.FALLBACK}
            and signals.drawing_line_count >= 12
        )
    )


def _visual_has_columns(prediction: VisualPagePrediction) -> bool:
    text_boxes = [
        box
        for box in prediction.boxes
        if box.label in _TEXT_LABELS and box.score >= 0.35
    ]
    if len(text_boxes) < 4 or prediction.width <= 0:
        return False
    left = [box for box in text_boxes if box.coordinate[2] <= prediction.width * 0.60]
    right = [box for box in text_boxes if box.coordinate[0] >= prediction.width * 0.40]
    if len(left) < 2 or len(right) < 2:
        return False
    overlaps = 0
    for first in left:
        for second in right:
            if min(first.coordinate[3], second.coordinate[3]) > max(
                first.coordinate[1], second.coordinate[1]
            ):
                overlaps += 1
                if overlaps >= 2:
                    return True
    return False


def _visual_structure(
    prediction: VisualPagePrediction,
) -> tuple[bool, bool, bool, tuple[str, ...]]:
    page_area = max(1.0, prediction.width * prediction.height)
    labels: list[str] = []
    has_table = False
    structural = False
    for box in prediction.boxes:
        if box.score < 0.35:
            continue
        label = box.label.replace("_", "").replace(" ", "")
        area = max(0.0, box.coordinate[2] - box.coordinate[0]) * max(
            0.0, box.coordinate[3] - box.coordinate[1]
        )
        if label == "table":
            has_table = True
        if label in _STRUCTURAL_LABELS or (
            label in {"image", "picture"} and area / page_area >= 0.08
        ):
            structural = True
            labels.append(box.label)
    has_columns = _visual_has_columns(prediction)
    if has_columns:
        labels.append("multi_column")
    return (
        structural or has_columns,
        has_table,
        has_columns,
        tuple(dict.fromkeys(labels)),
    )


class CascadePreflightPredictor:
    """Cheap-first router with budgeted visual escalation and safe failures."""

    name = "cascade"

    def __init__(
        self,
        base_predictor: PDFPreflightPredictor,
        visual_detector: VisualLayoutDetector,
        *,
        profiler: CheapPageProfiler | None = None,
        max_visual_pages: int = 12,
        max_visual_fraction: float = 0.08,
    ) -> None:
        self.base_predictor = base_predictor
        self.visual_detector = visual_detector
        self.profiler = profiler or PyMuPDFCheapProfiler()
        self.max_visual_pages = max(1, int(max_visual_pages))
        self.max_visual_fraction = max(0.01, min(1.0, float(max_visual_fraction)))

    @staticmethod
    def _priority(page: PagePrediction, signals: CheapPageSignals | None) -> int:
        signal_bonus = 0
        if signals:
            signal_bonus = sum(
                [
                    30 if signals.widget_count > 0 else 0,
                    20 if signals.has_columns else 0,
                    20 if signals.drawing_line_count >= 12 else 0,
                    15 if signals.image_coverage >= 0.18 else 0,
                    5 if signals.mixed_rtl_ltr else 0,
                ]
            )
        # A cheap predictor already requesting an expensive parser is the
        # highest-value target for visual disambiguation. This removes costly
        # false fallbacks before spending budget on merely suspicious native
        # pages.
        if page.route == PageRoute.FALLBACK:
            return 200 + signal_bonus
        if page.route == PageRoute.LAYOUT:
            return 160 + signal_bonus
        if page.route == PageRoute.NATIVE_FAST and signals:
            return 100 + signal_bonus
        return 0

    def predict(self, filename: str | os.PathLike[str]) -> DocumentPrediction:
        started = perf_counter()
        base = self.base_predictor.predict(filename)
        profile_candidates = [
            page.page_number
            for page in base.pages
            if page.route != PageRoute.FALLBACK or not _is_hard_fallback(page, None)
        ]
        profiler_error: str | None = None
        try:
            signals = self.profiler.profile(filename, profile_candidates)
        except Exception as exc:  # noqa: BLE001 - optional profiler boundary
            signals = {}
            profiler_error = str(exc)

        candidates: list[PagePrediction] = []
        hard_fallback_pages: set[int] = set()
        cheap_layout_pages: set[int] = set()
        for page in base.pages:
            page_signals = signals.get(page.page_number)
            if _is_hard_fallback(page, page_signals):
                hard_fallback_pages.add(page.page_number)
                continue
            if _has_confident_cheap_layout(page, page_signals):
                cheap_layout_pages.add(page.page_number)
                continue
            if (
                page.route in {PageRoute.LAYOUT, PageRoute.FALLBACK}
                or page_signals
                and page_signals.is_structurally_suspicious
            ):
                candidates.append(page)

        budget = min(
            self.max_visual_pages,
            max(1, math.ceil(base.page_count * self.max_visual_fraction)),
        )
        candidates.sort(
            key=lambda page: (
                -self._priority(page, signals.get(page.page_number)),
                page.page_number,
            )
        )
        selected = candidates[:budget]
        selected_numbers = [page.page_number for page in selected]
        budget_deferred = {page.page_number for page in candidates[budget:]}

        visual_error: str | None = None
        try:
            visual = self.visual_detector.predict_pages(filename, selected_numbers)
        except Exception as exc:  # noqa: BLE001 - optional model boundary
            visual = {}
            visual_error = str(exc)

        output: list[PagePrediction] = []
        visual_routes = {route.value: 0 for route in PageRoute}
        for page in base.pages:
            page_signals = signals.get(page.page_number)
            reasons = list(page.reasons)
            if page_signals:
                reasons.extend(page_signals.reasons)

            decision_stage = "cheap"
            visual_backend: str | None = None
            visual_labels: tuple[str, ...] = ()
            route = page.route
            confidence = page.confidence
            has_table = page.has_table
            has_columns = page.has_columns or bool(
                page_signals and page_signals.has_columns
            )

            if page.page_number in hard_fallback_pages:
                route = PageRoute.FALLBACK
                confidence = max(confidence, 0.97)
                reasons.append("cascade_hard_fallback")
            elif page.page_number in cheap_layout_pages:
                route = PageRoute.LAYOUT
                confidence = max(confidence, 0.92)
                reasons.append("cascade_confident_cheap_layout")
                decision_stage = "cheap_geometry"
            elif page.page_number in budget_deferred:
                decision_stage = "budget_guard"
                if page.route == PageRoute.NATIVE_FAST:
                    route = PageRoute.LAYOUT
                    reasons.append("visual_budget_exhausted_safe_layout")
                else:
                    reasons.append("visual_budget_exhausted_keep_base")
            elif page.page_number in selected_numbers:
                decision_stage = "visual"
                visual_backend = self.visual_detector.name
                visual_page = visual.get(page.page_number)
                if visual_page is None:
                    if page.route == PageRoute.NATIVE_FAST:
                        route = PageRoute.LAYOUT
                    reasons.append("visual_detector_failed_keep_safe_route")
                    confidence = min(confidence, 0.5)
                else:
                    structural, visual_table, visual_columns, labels = (
                        _visual_structure(visual_page)
                    )
                    visual_labels = labels
                    has_table = has_table or visual_table
                    has_columns = has_columns or visual_columns
                    if structural:
                        route = PageRoute.LAYOUT
                        confidence = 0.90
                        reasons.extend(f"visual_structure:{label}" for label in labels)
                    elif page_signals and page_signals.broken_text_layer:
                        route = PageRoute.FALLBACK
                        confidence = 0.95
                        reasons.append("cheap_broken_text_overrides_visual")
                    else:
                        route = PageRoute.NATIVE_FAST
                        confidence = 0.78
                        reasons.append("visual_simple_layout")

            visual_routes[route.value] += 1
            output.append(
                PagePrediction(
                    page_number=page.page_number,
                    route=route,
                    confidence=confidence,
                    reasons=tuple(dict.fromkeys(reasons)),
                    has_table=has_table,
                    has_columns=has_columns,
                    upstream_route=page.upstream_route,
                    decision_stage=decision_stage,
                    visual_backend=visual_backend,
                    visual_labels=visual_labels,
                )
            )

        elapsed_ms = (perf_counter() - started) * 1000.0
        return DocumentPrediction(
            backend=self.name,
            page_count=base.page_count,
            pages=tuple(output),
            elapsed_ms=elapsed_ms,
            backend_elapsed_ms=base.backend_elapsed_ms,
            metadata={
                "base_backend": base.backend,
                "visual_backend": self.visual_detector.name,
                "visual_budget_pages": budget,
                "visual_selected_pages": selected_numbers,
                "visual_deferred_pages": sorted(budget_deferred),
                "hard_fallback_pages": sorted(hard_fallback_pages),
                "cheap_layout_pages": sorted(cheap_layout_pages),
                "profiler_error": profiler_error,
                "visual_error": visual_error,
                "final_route_counts": visual_routes,
                "base_metadata": base.metadata,
            },
        )


__all__ = [
    "CascadePreflightPredictor",
    "CheapPageSignals",
    "PyMuPDFCheapProfiler",
    "SubprocessVisualLayoutDetector",
    "VisualBox",
    "VisualPagePrediction",
]
