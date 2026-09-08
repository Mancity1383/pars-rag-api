"""Budget-aware page routing for the PDF ingestion ensemble.

The router deliberately separates *prediction* from *verification*:

1. cheap, parser-independent and fast-parser features estimate the utility of
   running a more expensive parser;
2. a hard knapsack-like budget selects pages by expected gain per cost unit;
3. :mod:`pdf_ensemble` still compares the produced elements and can roll back
   to the fast parser when the prediction was wrong.

The learned model is optional.  With no trusted local artifact the same API
uses conservative, deterministic estimates, which keeps ingestion available
before a project-specific training set has been collected.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.config.logging import get_logger
from src.rag.ingestion.pdf_quality import (
    evaluate_page_elements,
    evaluate_structure_coverage,
    evaluate_text_quality,
)

logger = get_logger(__name__)

ARTIFACT_SCHEMA_VERSION = "parsing-page-router-v1"
PRIMARY_PARSER = "pymupdf4llm-layout"
ADAPTIVE_PARSER = "adaptive"
DOCLING_PARSER = "docling"

FEATURE_NAMES = (
    "page_width",
    "page_height",
    "page_aspect_ratio",
    "page_rotation_quadrants",
    "native_characters",
    "native_words",
    "native_blocks",
    "native_quality",
    "native_whitespace_ratio",
    "native_invalid_ratio",
    "native_long_token_ratio",
    "native_rtl_token_ratio",
    "primary_characters",
    "primary_elements",
    "primary_tables",
    "primary_images",
    "primary_quality",
    "primary_structure",
    "primary_to_native_character_ratio",
    "source_images",
    "source_image_area_ratio",
    "source_drawings",
    "expected_tables",
    "expected_images",
    "expected_table_captions",
    "expected_figure_captions",
    "multi_column_score",
    "scanned_page_score",
)


def _bounded(value: Any, lower: float = 0.0, upper: float = 1.0) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return lower
    if not math.isfinite(numeric):
        return lower
    return max(lower, min(upper, numeric))


def feature_vector(features: Mapping[str, Any]) -> list[float]:
    """Return a stable model input vector, rejecting neither sparse nor old PDFs."""
    vector: list[float] = []
    for name in FEATURE_NAMES:
        try:
            value = float(features.get(name, 0.0) or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        vector.append(value if math.isfinite(value) else 0.0)
    return vector


def page_utility(text_quality: float, structure_quality: float) -> float:
    """Combine text and structure into the router target, not the paper metric.

    The downstream paper evaluation must still report text, structure, evidence
    recall and citation accuracy separately.  This scalar exists only so a
    resource allocator can compare candidate actions.
    """
    return round(
        (0.65 * _bounded(text_quality)) + (0.35 * _bounded(structure_quality)),
        6,
    )


def _multi_column_score(blocks: list[Any], page_width: float) -> float:
    """Estimate two-column evidence from simultaneous left/right text blocks."""
    if page_width <= 0:
        return 0.0
    usable: list[tuple[float, float, float, float]] = []
    for block in blocks:
        try:
            x0, y0, x1, y1, text = block[:5]
            if len(str(text).strip()) < 20:
                continue
            usable.append((float(x0), float(y0), float(x1), float(y1)))
        except (TypeError, ValueError):
            continue
    if len(usable) < 2:
        return 0.0

    left = [box for box in usable if box[2] <= page_width * 0.58]
    right = [box for box in usable if box[0] >= page_width * 0.42]
    if not left or not right:
        return 0.0
    overlaps = 0
    comparisons = 0
    for left_box in left:
        for right_box in right:
            comparisons += 1
            vertical_overlap = max(
                0.0,
                min(left_box[3], right_box[3]) - max(left_box[1], right_box[1]),
            )
            shorter = max(
                1.0,
                min(left_box[3] - left_box[1], right_box[3] - right_box[1]),
            )
            if vertical_overlap / shorter >= 0.25:
                overlaps += 1
    density = overlaps / max(1, comparisons)
    block_support = min(1.0, (len(left) + len(right)) / 8.0)
    return round(density * block_support, 6)


def _source_image_area_ratio(page: Any) -> float:
    page_area = max(1.0, float(page.rect.width) * float(page.rect.height))
    total_area = 0.0
    seen: set[tuple[int, tuple[float, float, float, float]]] = set()
    try:
        images = page.get_images(full=True)
    except Exception:
        images = []
    for image in images:
        try:
            xref = int(image[0])
            rects = page.get_image_rects(xref)
        except Exception:
            continue
        for rect in rects:
            key = (
                xref,
                (
                    round(float(rect.x0), 2),
                    round(float(rect.y0), 2),
                    round(float(rect.x1), 2),
                    round(float(rect.y1), 2),
                ),
            )
            if key in seen:
                continue
            seen.add(key)
            total_area += max(0.0, float(rect.width) * float(rect.height))
    return round(min(1.0, total_area / page_area), 6)


def extract_page_features(
    filename: str | Path,
    primary_pages: Mapping[int, list[Any]],
    structure_expectations: Mapping[int, Mapping[str, Any]],
    *,
    ignored_pages: Iterable[int] = (),
) -> dict[int, dict[str, float]]:
    """Extract cheap numerical features once for every non-ignored PDF page."""
    import fitz

    ignored = {int(page) for page in ignored_pages}
    result: dict[int, dict[str, float]] = {}
    with fitz.open(str(filename)) as document:
        for page in document:
            page_number = int(page.number) + 1
            if page_number in ignored:
                continue
            primary = list(primary_pages.get(page_number, []))
            expected = dict(structure_expectations.get(page_number, {}))
            try:
                native_text = page.get_text("text", sort=True) or ""
            except Exception:
                native_text = ""
            try:
                words = page.get_text("words", sort=True) or []
            except Exception:
                words = []
            try:
                blocks = page.get_text("blocks", sort=True) or []
            except Exception:
                blocks = []
            try:
                source_images = len({int(item[0]) for item in page.get_images(full=True)})
            except Exception:
                source_images = 0
            try:
                source_drawings = len(page.get_drawings())
            except Exception:
                source_drawings = 0

            native_quality = evaluate_text_quality(native_text)
            primary_quality = evaluate_page_elements(primary)
            primary_structure = evaluate_structure_coverage(
                primary,
                {page_number: expected},
            )["score"]
            width = max(1.0, float(page.rect.width))
            height = max(1.0, float(page.rect.height))
            image_area_ratio = _source_image_area_ratio(page)
            native_characters = int(native_quality.get("characters", 0) or 0)
            scanned_score = _bounded(
                (1.0 - min(1.0, native_characters / 120.0))
                * max(image_area_ratio, 1.0 if source_images and native_characters < 12 else 0.0)
            )
            result[page_number] = {
                "page_width": width,
                "page_height": height,
                "page_aspect_ratio": width / height,
                "page_rotation_quadrants": (int(page.rotation or 0) % 360) / 90.0,
                "native_characters": float(native_characters),
                "native_words": float(len(words)),
                "native_blocks": float(len(blocks)),
                "native_quality": float(native_quality.get("score", 0.0) or 0.0),
                "native_whitespace_ratio": float(
                    native_quality.get("whitespace_ratio", 0.0) or 0.0
                ),
                "native_invalid_ratio": float(
                    native_quality.get("invalid_ratio", 0.0) or 0.0
                ),
                "native_long_token_ratio": float(
                    native_quality.get("long_token_ratio", 0.0) or 0.0
                ),
                "native_rtl_token_ratio": float(
                    native_quality.get("rtl_token_ratio", 0.0) or 0.0
                ),
                "primary_characters": float(
                    primary_quality.get("characters", 0) or 0
                ),
                "primary_elements": float(len(primary)),
                "primary_tables": float(primary_quality.get("tables", 0) or 0),
                "primary_images": float(primary_quality.get("images", 0) or 0),
                "primary_quality": float(primary_quality.get("score", 0.0) or 0.0),
                "primary_structure": float(primary_structure),
                "primary_to_native_character_ratio": min(
                    4.0,
                    float(primary_quality.get("characters", 0) or 0)
                    / max(1.0, float(native_characters)),
                ),
                "source_images": float(source_images),
                "source_image_area_ratio": image_area_ratio,
                "source_drawings": float(source_drawings),
                "expected_tables": float(expected.get("tables", 0) or 0),
                "expected_images": float(expected.get("images", 0) or 0),
                "expected_table_captions": float(
                    expected.get("table_captions", 0) or 0
                ),
                "expected_figure_captions": float(
                    expected.get("figure_captions", 0) or 0
                ),
                "multi_column_score": _multi_column_score(blocks, width),
                "scanned_page_score": scanned_score,
            }
    return result


@dataclass(frozen=True)
class RouteOption:
    page_number: int
    parser: str
    predicted_utility: float
    baseline_utility: float
    expected_gain: float
    cost_units: float
    mandatory: bool
    reasons: tuple[str, ...]
    prediction_source: str

    @property
    def gain_per_cost(self) -> float:
        return self.expected_gain / max(1e-9, self.cost_units)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["gain_per_cost"] = round(self.gain_per_cost, 6)
        payload["reasons"] = list(self.reasons)
        return payload


@dataclass(frozen=True)
class AllocationResult:
    selected: tuple[RouteOption, ...]
    skipped: tuple[RouteOption, ...]
    spent_units: float
    budget_units: float | None


class PageRouter:
    """Predict parser utility from a trusted local artifact or safe heuristics."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        parser_costs: Mapping[str, float] | None = None,
        minimum_gain: float = 0.005,
    ) -> None:
        self.parser_costs = {
            ADAPTIVE_PARSER: 1.0,
            DOCLING_PARSER: 6.0,
            **dict(parser_costs or {}),
        }
        self.minimum_gain = max(0.0, float(minimum_gain))
        self.models: dict[str, Any] = {}
        self.model_metadata: dict[str, Any] = {}
        if model_path:
            self._load_model(Path(model_path))

    @property
    def learned(self) -> bool:
        return bool(self.models)

    def _load_model(self, path: Path) -> None:
        if not path.is_file():
            logger.warning("pdf_page_router_model_missing", model_path=str(path))
            return
        try:
            import joblib

            artifact = joblib.load(path)
            if not isinstance(artifact, dict):
                raise ValueError("artifact must be a dictionary")
            if artifact.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
                raise ValueError(
                    "unsupported artifact schema: "
                    f"{artifact.get('schema_version')!r}"
                )
            if tuple(artifact.get("feature_names") or ()) != FEATURE_NAMES:
                raise ValueError("feature schema does not match this runtime")
            models = artifact.get("models") or {}
            if not isinstance(models, dict) or not models:
                raise ValueError("artifact contains no parser models")
            self.models = dict(models)
            self.model_metadata = {
                key: value
                for key, value in artifact.items()
                if key not in {"models"}
            }
            artifact_costs = artifact.get("parser_costs") or {}
            for parser, cost in artifact_costs.items():
                if float(cost) > 0:
                    self.parser_costs[str(parser)] = float(cost)
            logger.info(
                "pdf_page_router_model_loaded",
                model_path=str(path),
                parsers=sorted(self.models),
                model_family=artifact.get("model_family"),
            )
        except Exception as exc:
            self.models = {}
            self.model_metadata = {}
            logger.warning(
                "pdf_page_router_model_rejected",
                model_path=str(path),
                error=str(exc),
            )

    @staticmethod
    def baseline_utility(features: Mapping[str, Any]) -> float:
        return page_utility(
            float(features.get("primary_quality", 0.0) or 0.0),
            float(features.get("primary_structure", 0.0) or 0.0),
        )

    @staticmethod
    def _heuristic_utility(parser: str, features: Mapping[str, Any]) -> float:
        baseline = PageRouter.baseline_utility(features)
        text_gap = 1.0 - _bounded(features.get("primary_quality", 0.0))
        structure_gap = 1.0 - _bounded(features.get("primary_structure", 0.0))
        scanned = _bounded(features.get("scanned_page_score", 0.0))
        rtl = _bounded(features.get("native_rtl_token_ratio", 0.0))
        columns = _bounded(features.get("multi_column_score", 0.0))
        has_table = float(features.get("expected_tables", 0.0) or 0.0) > 0
        has_visual = float(features.get("expected_images", 0.0) or 0.0) > 0

        if parser == ADAPTIVE_PARSER:
            gain = (
                0.34 * text_gap
                + 0.20 * structure_gap
                + 0.22 * scanned
                + 0.07 * rtl
                + 0.05 * columns
                + (0.04 if has_visual else 0.0)
            )
        elif parser == DOCLING_PARSER:
            gain = (
                0.22 * text_gap
                + 0.43 * structure_gap
                + 0.16 * scanned
                + 0.07 * columns
                + (0.09 if has_table else 0.0)
                + (0.05 if has_visual else 0.0)
            )
        else:
            gain = 0.0
        return _bounded(baseline + gain)

    def predict_utility(
        self,
        parser: str,
        features: Mapping[str, Any],
    ) -> tuple[float, str]:
        model = self.models.get(parser)
        if model is not None:
            try:
                prediction = float(model.predict([feature_vector(features)])[0])
                return _bounded(prediction), "learned"
            except Exception as exc:
                logger.warning(
                    "pdf_page_router_prediction_failed",
                    parser=parser,
                    error=str(exc),
                )
        return self._heuristic_utility(parser, features), "heuristic"

    def make_option(
        self,
        page_number: int,
        parser: str,
        features: Mapping[str, Any],
        *,
        mandatory: bool = False,
        reasons: Iterable[str] = (),
    ) -> RouteOption:
        baseline = self.baseline_utility(features)
        predicted, source = self.predict_utility(parser, features)
        return RouteOption(
            page_number=int(page_number),
            parser=str(parser),
            predicted_utility=round(predicted, 6),
            baseline_utility=round(baseline, 6),
            expected_gain=round(predicted - baseline, 6),
            cost_units=max(1e-6, float(self.parser_costs.get(parser, 1.0))),
            mandatory=bool(mandatory),
            reasons=tuple(str(reason) for reason in reasons if str(reason)),
            prediction_source=source,
        )

    def allocate(
        self,
        options: Iterable[RouteOption],
        budget_units: float | None,
    ) -> AllocationResult:
        """Allocate a hard upgrade budget, prioritizing safety then gain/cost."""
        candidates = list(options)
        if budget_units is None or float(budget_units) <= 0:
            return AllocationResult(
                selected=tuple(candidates),
                skipped=(),
                spent_units=round(sum(item.cost_units for item in candidates), 6),
                budget_units=None,
            )

        budget = max(0.0, float(budget_units))
        ranked = sorted(
            candidates,
            key=lambda item: (
                not item.mandatory,
                -item.gain_per_cost,
                -item.expected_gain,
                item.page_number,
                item.parser,
            ),
        )
        selected: list[RouteOption] = []
        skipped: list[RouteOption] = []
        spent = 0.0
        selected_pages: set[int] = set()
        for option in ranked:
            useful = option.mandatory or option.expected_gain >= self.minimum_gain
            fits = spent + option.cost_units <= budget + 1e-9
            if useful and fits and option.page_number not in selected_pages:
                selected.append(option)
                selected_pages.add(option.page_number)
                spent += option.cost_units
            else:
                skipped.append(option)
        selected.sort(key=lambda item: (item.page_number, item.parser))
        skipped.sort(key=lambda item: (item.page_number, item.parser))
        return AllocationResult(
            selected=tuple(selected),
            skipped=tuple(skipped),
            spent_units=round(spent, 6),
            budget_units=budget,
        )


def annotate_page_provenance(
    elements: Iterable[Any],
    provenance: Mapping[str, Any],
) -> None:
    """Attach compact, JSON-serializable page routing evidence to elements."""
    record = dict(provenance)
    for element in elements:
        metadata = getattr(element, "metadata", None)
        if metadata is None:
            continue
        metadata.parser_name = record.get("selected_parser")
        metadata.parser_provenance = dict(record)

