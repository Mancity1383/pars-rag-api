"""Page-routed PDF partitioning driven by a cheap preflight predictor."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.page_router import annotate_page_provenance
from src.rag.ingestion.pdf_preflight_predictor import (
    DocumentPrediction,
    PageRoute,
    make_preflight_predictor,
)
from src.rag.ingestion.pdf_quality import (
    elements_by_page,
    evaluate_page_elements,
    inspect_material_pdf_pages,
)

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _configured_predictor() -> Any:
    """Keep heavyweight visual model workers alive across PDF jobs."""
    return make_preflight_predictor(
        appConfig.get("pdf_preflight_backend", "cascade"),
        glyphrush_binary=appConfig.get("pdf_preflight_glyphrush_bin") or None,
        glyphrush_runtime_dir=(
            appConfig.get("pdf_preflight_glyphrush_runtime_dir") or None
        ),
        timeout_seconds=appConfig.get("pdf_preflight_timeout_seconds", 120.0),
        visual_backend=appConfig.get("pdf_preflight_visual_backend", "pp-doclayout-s"),
        visual_python=appConfig.get("pdf_preflight_visual_python") or None,
        visual_worker_script=(
            appConfig.get("pdf_preflight_visual_worker_script") or None
        ),
        visual_model_dir=appConfig.get("pdf_preflight_visual_model_dir") or None,
        visual_model_name=appConfig.get(
            "pdf_preflight_visual_model_name", "PP-DocLayout-S"
        ),
        visual_device=appConfig.get("pdf_preflight_visual_device", "cpu"),
        visual_threshold=appConfig.get("pdf_preflight_visual_threshold", 0.35),
        visual_render_scale=appConfig.get("pdf_preflight_visual_render_scale", 1280),
        max_visual_pages=appConfig.get("pdf_preflight_visual_max_pages", 12),
        max_visual_fraction=appConfig.get("pdf_preflight_visual_max_fraction", 0.08),
    )


def _run_group(
    route: PageRoute,
    filename: str,
    languages: list[str],
    page_numbers: list[int],
) -> list[Any]:
    if not page_numbers:
        return []
    if route == PageRoute.NATIVE_FAST:
        from src.rag.ingestion.pymupdf_native_partitioning import (
            partition_pdf_pymupdf_native,
        )

        return partition_pdf_pymupdf_native(filename, page_numbers=page_numbers)
    if route == PageRoute.LAYOUT:
        from src.rag.ingestion.pymupdf4llm_partitioning import (
            partition_pdf_pymupdf4llm,
        )

        return partition_pdf_pymupdf4llm(
            filename,
            languages,
            require_layout=True,
            page_numbers=page_numbers,
        )

    from src.rag.ingestion.pdf_partitioning import partition_pdf_adaptive

    return partition_pdf_adaptive(
        filename,
        languages,
        page_numbers=page_numbers,
    )


def _verified_repair_pages(
    prediction: DocumentPrediction,
    pages: dict[int, list[Any]],
) -> list[int]:
    threshold = float(appConfig.get("pdf_min_partition_page_quality", 0.62))
    repair: list[int] = []
    for predicted in prediction.pages:
        if predicted.route == PageRoute.FALLBACK:
            continue
        evaluation = evaluate_page_elements(pages.get(predicted.page_number, []))
        missing_table = predicted.has_table and evaluation["tables"] < 1
        if evaluation["score"] < threshold or missing_table:
            repair.append(predicted.page_number)
    return repair


def partition_pdf_predictive(
    filename: str | Path,
    languages: list[str] | None,
    *,
    predictor: Any | None = None,
) -> list[Any]:
    """Route each page to native, layout, or adaptive parsing and verify it.

    The preflight backend is selected by ``PDF_PREFLIGHT_BACKEND``.  A caller
    may inject a predictor in tests or offline benchmarks.  Fast/layout pages
    that fail the existing page quality gate are reparsed adaptively before
    any result is returned.
    """
    from src.rag.ingestion.element_context import normalize_elements_context
    from src.rag.ingestion.pdf_partitioning import resolve_ocr_languages

    source = str(Path(filename).resolve())
    languages = resolve_ocr_languages(languages)
    if predictor is None:
        predictor = _configured_predictor()

    prediction_started = perf_counter()
    prediction = predictor.predict(source)
    prediction_ms = (perf_counter() - prediction_started) * 1000.0
    if prediction.page_count != len(prediction.pages):
        raise RuntimeError(
            "Preflight predictor did not return exactly one route per page"
        )

    elements: list[Any] = []
    parser_ms: dict[str, float] = {}
    attempted_by_page: dict[int, list[str]] = {
        page.page_number: [] for page in prediction.pages
    }
    selected_by_page: dict[int, str] = {}

    for route in PageRoute:
        page_numbers = prediction.page_numbers(route)
        if not page_numbers:
            continue
        started = perf_counter()
        try:
            route_elements = _run_group(route, source, languages, page_numbers)
        except Exception:
            # Native/layout are optimizations.  Their operational failure must
            # not take down ingestion; escalate those pages to the adaptive
            # safety parser.  The fallback route itself is already terminal.
            if route == PageRoute.FALLBACK:
                raise
            logger.warning(
                "pdf_predictive_route_failed_escalating",
                route=route.value,
                pages=page_numbers,
                exc_info=True,
            )
            route_elements = _run_group(
                PageRoute.FALLBACK,
                source,
                languages,
                page_numbers,
            )
            for page_number in page_numbers:
                attempted_by_page[page_number].extend(
                    [route.value, PageRoute.FALLBACK.value]
                )
                selected_by_page[page_number] = PageRoute.FALLBACK.value
        else:
            for page_number in page_numbers:
                attempted_by_page[page_number].append(route.value)
                selected_by_page[page_number] = route.value
        parser_ms[route.value] = (perf_counter() - started) * 1000.0
        elements.extend(route_elements)

    pages = elements_by_page(elements)
    repair_pages = _verified_repair_pages(prediction, pages)
    repair_ms = 0.0
    if repair_pages:
        started = perf_counter()
        repaired = _run_group(
            PageRoute.FALLBACK,
            source,
            languages,
            repair_pages,
        )
        repair_ms = (perf_counter() - started) * 1000.0
        repaired_by_page = elements_by_page(repaired)
        for page_number in repair_pages:
            if repaired_by_page.get(page_number):
                pages[page_number] = repaired_by_page[page_number]
                attempted_by_page[page_number].append(PageRoute.FALLBACK.value)
                selected_by_page[page_number] = PageRoute.FALLBACK.value

    missing_material_pages = sorted(inspect_material_pdf_pages(source) - set(pages))
    if missing_material_pages:
        raise RuntimeError(
            "Predictive parsing returned no elements for material source pages: "
            f"{missing_material_pages}"
        )

    prediction_by_page = {page.page_number: page for page in prediction.pages}
    final_elements: list[Any] = []
    for page_number in range(1, prediction.page_count + 1):
        page_elements = pages.get(page_number, [])
        predicted = prediction_by_page[page_number]
        annotate_page_provenance(
            page_elements,
            {
                "page_number": page_number,
                "selected_parser": selected_by_page.get(
                    page_number, predicted.route.value
                ),
                "selection_reason": (
                    "post_parse_quality_repair"
                    if page_number in repair_pages
                    else "preflight_prediction"
                ),
                "attempted_parsers": attempted_by_page[page_number],
                "prediction_source": prediction.backend,
                "predicted_route": predicted.route.value,
                "prediction_confidence": predicted.confidence,
                "routing_reasons": list(predicted.reasons),
            },
        )
        final_elements.extend(page_elements)

    logger.info(
        "pdf_predictive_partition_completed",
        predictor=prediction.backend,
        page_count=prediction.page_count,
        predicted_routes={
            route.value: len(prediction.page_numbers(route)) for route in PageRoute
        },
        repaired_pages=repair_pages,
        preflight_ms=round(prediction_ms, 3),
        parser_ms={key: round(value, 3) for key, value in parser_ms.items()},
        repair_ms=round(repair_ms, 3),
    )
    return normalize_elements_context(final_elements, source)


__all__ = ["partition_pdf_predictive"]
