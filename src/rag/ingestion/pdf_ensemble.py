"""PDF Ensemble Partitioner - Persian & English aware.

This module combines fast layout-aware PDF extraction (PyMuPDF4LLM) with
adaptive OCR/native parsing, evaluating quality page-by-page.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.page_router import (
    ADAPTIVE_PARSER,
    DOCLING_PARSER,
    PageRouter,
    annotate_page_provenance,
    extract_page_features,
)
from src.rag.ingestion.pdf_quality import (
    elements_by_page,
    evaluate_page_elements,
    evaluate_partition,
    evaluate_structure_coverage,
    inspect_pdf_structure,
)

logger = get_logger(__name__)

from src.rag.ingestion.pdf_ensemble_support import (
    ElementList,
    _check_quality_gate,
    _detect_page_language,
    _filter_navigation_pages,
    _fragmented_image_pages,
    _merge_docling_page,
    _open_pdf_safe,
    _page_route_reasons,
    _page_text,
    _partition_with_docling,
    _select_page,
    _structure_repair_pages,
)


def partition_pdf_ensemble(
    filename: str | Path,
    languages: list[str] | None,
) -> ElementList:
    """Ensemble PDF partitioner with Persian and English multi-lingual support."""
    from src.rag.ingestion.pdf_partitioning import (
        partition_pdf_adaptive,
        resolve_ocr_languages,
    )
    from src.rag.ingestion.pymupdf4llm_partitioning import (
        partition_pdf_pymupdf4llm,
    )

    filename_str = str(filename)
    languages = resolve_ocr_languages(languages)
    page_min = appConfig.get("pdf_min_partition_page_quality", 0.62)

    total_pages, navigation_pages = _open_pdf_safe(filename_str)
    structure_exp = {
        page_number: expected
        for page_number, expected in inspect_pdf_structure(filename_str).items()
        if page_number not in navigation_pages
    }

    router = PageRouter(
        appConfig.get("pdf_router_model_path") or None,
        parser_costs={
            ADAPTIVE_PARSER: appConfig.get("pdf_router_adaptive_cost", 1.0),
            DOCLING_PARSER: appConfig.get("pdf_router_docling_cost", 6.0),
        },
        minimum_gain=appConfig.get("pdf_router_min_gain", 0.005),
    )
    configured_budget = float(appConfig.get("pdf_router_budget_units", 0.0) or 0.0)
    remaining_budget: float | None = (
        configured_budget if configured_budget > 0 else None
    )

    # ── Primary pass ──────────────────────────────────────────────────────
    primary_elements: ElementList = []
    primary_error: str | None = None
    primary_started = perf_counter()
    try:
        primary_elements = partition_pdf_pymupdf4llm(
            filename_str,
            languages,
            require_layout=True,
        )
    except Exception as exc:
        primary_error = str(exc)
        logger.warning(
            "pdf_ensemble_primary_unavailable",
            parser="pymupdf4llm-layout",
            error=primary_error,
        )
    primary_elapsed_ms = (perf_counter() - primary_started) * 1000.0

    # ── Fallback: adaptive only ───────────────────────────────────────────
    if not primary_elements:
        adaptive_started = perf_counter()
        adaptive = _filter_navigation_pages(
            partition_pdf_adaptive(filename_str, languages),
            navigation_pages,
        )
        adaptive_elapsed_ms = (perf_counter() - adaptive_started) * 1000.0
        quality = evaluate_partition(
            adaptive,
            total_pages,
            page_min,
            ignored_pages=navigation_pages,
        )
        structure = evaluate_structure_coverage(adaptive, structure_exp)
        adaptive_pages = elements_by_page(adaptive)
        active_page_count = max(1, total_pages - len(navigation_pages))
        for page_number, page_elements in adaptive_pages.items():
            annotate_page_provenance(
                page_elements,
                {
                    "page_number": page_number,
                    "selected_parser": ADAPTIVE_PARSER,
                    "selection_reason": "primary_unavailable",
                    "attempted_parsers": ["pymupdf4llm-layout", ADAPTIVE_PARSER],
                    "prediction_source": "safety_fallback",
                    "estimated_cost_units": router.parser_costs[ADAPTIVE_PARSER],
                    "observed_parser_ms_per_page": round(
                        adaptive_elapsed_ms / active_page_count,
                        3,
                    ),
                },
            )
        logger.info(
            "pdf_ensemble_completed",
            primary_error=primary_error,
            parser_by_page={ADAPTIVE_PARSER: active_page_count},
            final_quality=quality["score"],
            structure_quality=structure["score"],
            missing_structures=structure["missing_pages"],
            bad_pages=sorted(set(quality["bad_pages"]) - navigation_pages),
            primary_elapsed_ms=round(primary_elapsed_ms, 3),
            adaptive_elapsed_ms=round(adaptive_elapsed_ms, 3),
        )
        _check_quality_gate(quality, structure, navigation_pages, "Adaptive PDF")
        return adaptive

    # ── Evaluate primary and allocate adaptive page work ──────────────────
    primary_elements = _filter_navigation_pages(primary_elements, navigation_pages)
    primary_quality = evaluate_partition(
        primary_elements,
        total_pages,
        page_min,
        ignored_pages=navigation_pages,
    )
    primary_structure = evaluate_structure_coverage(primary_elements, structure_exp)
    fragmented = _fragmented_image_pages(primary_elements, structure_exp)
    primary_pages = elements_by_page(primary_elements)
    page_features = extract_page_features(
        filename_str,
        primary_pages,
        structure_exp,
        ignored_pages=navigation_pages,
    )

    bad_primary_pages = set(primary_quality["bad_pages"]) - navigation_pages
    missing_primary_structure = (
        set(primary_structure["missing_pages"]) - navigation_pages
    )
    rtl_pages = {
        page_number
        for page_number, page_elements in primary_pages.items()
        if _detect_page_language(_page_text(page_elements))
        in {"persian", "rtl", "mixed"}
    } - navigation_pages
    mandatory_adaptive_pages = (
        bad_primary_pages | missing_primary_structure | fragmented
    ) - navigation_pages
    adaptive_candidate_pages = sorted(
        mandatory_adaptive_pages | rtl_pages
    )
    adaptive_options = [
        router.make_option(
            page_number,
            ADAPTIVE_PARSER,
            page_features.get(page_number, {}),
            mandatory=page_number in mandatory_adaptive_pages,
            reasons=_page_route_reasons(
                page_number,
                bad_pages=bad_primary_pages,
                missing_structure_pages=missing_primary_structure,
                fragmented_pages=fragmented,
                rtl_pages=rtl_pages,
            ),
        )
        for page_number in adaptive_candidate_pages
    ]
    adaptive_allocation = router.allocate(adaptive_options, remaining_budget)
    fallback_pages = [item.page_number for item in adaptive_allocation.selected]
    adaptive_option_by_page = {
        item.page_number: item for item in adaptive_allocation.selected
    }
    if remaining_budget is not None:
        remaining_budget = max(
            0.0,
            remaining_budget - adaptive_allocation.spent_units,
        )

    # ── Primary sufficient, or the hard budget admits no upgrade ──────────
    if not fallback_pages:
        skipped_pages = {
            item.page_number for item in adaptive_allocation.skipped
        }
        primary_page_ms = primary_elapsed_ms / max(1, len(primary_pages))
        for page_number, page_elements in primary_pages.items():
            annotate_page_provenance(
                page_elements,
                {
                    "page_number": page_number,
                    "selected_parser": "pymupdf4llm-layout",
                    "selection_reason": (
                        "upgrade_skipped_by_budget"
                        if page_number in skipped_pages
                        else "fast_parser_sufficient"
                    ),
                    "attempted_parsers": ["pymupdf4llm-layout"],
                    "prediction_source": (
                        "learned" if router.learned else "heuristic"
                    ),
                    "estimated_cost_units": 0.0,
                    "observed_parser_ms_per_page": round(primary_page_ms, 3),
                },
            )
        logger.info(
            "pdf_ensemble_completed",
            parser_by_page={"pymupdf4llm-layout": len(primary_pages)},
            final_quality=primary_quality["score"],
            structure_quality=primary_structure["score"],
            bad_pages=sorted(bad_primary_pages),
            router_model_loaded=router.learned,
            router_budget_units=(configured_budget or None),
            router_spent_units=0.0,
            router_skipped=[item.to_dict() for item in adaptive_allocation.skipped],
            primary_elapsed_ms=round(primary_elapsed_ms, 3),
        )
        if adaptive_candidate_pages:
            _check_quality_gate(
                primary_quality,
                primary_structure,
                navigation_pages,
                "Budget-limited ensemble PDF",
            )
        return primary_elements

    # ── Selective adaptive parse, followed by verifier/rollback ───────────
    adaptive_started = perf_counter()
    adaptive_elements = _filter_navigation_pages(
        partition_pdf_adaptive(filename_str, languages, page_numbers=fallback_pages),
        navigation_pages,
    )
    adaptive_elapsed_ms = (perf_counter() - adaptive_started) * 1000.0
    adaptive_pages = elements_by_page(adaptive_elements)

    final_elements: ElementList = []
    parser_by_page = {
        "pymupdf4llm-layout": 0,
        "adaptive": 0,
        "adaptive-rtl": 0,
        "hybrid-figure": 0,
        "empty": 0,
    }
    route_records: dict[int, dict[str, Any]] = {}
    primary_page_ms = primary_elapsed_ms / max(1, len(primary_pages))
    adaptive_page_ms = adaptive_elapsed_ms / max(1, len(fallback_pages))

    for page_num in range(1, total_pages + 1):
        if page_num in navigation_pages:
            continue
        selected, parser = _select_page(
            page_num=page_num,
            primary=primary_pages.get(page_num, []),
            adaptive=adaptive_pages.get(page_num, []),
            fallback_pages=fallback_pages,
            fragmented_pages=fragmented,
            page_exp=structure_exp,
        )
        final_elements.extend(selected)
        parser_by_page[parser] += 1
        option = adaptive_option_by_page.get(page_num)
        attempted_adaptive = page_num in adaptive_option_by_page
        route_records[page_num] = {
            "page_number": page_num,
            "selected_parser": parser,
            "selection_reason": parser,
            "attempted_parsers": (
                ["pymupdf4llm-layout", ADAPTIVE_PARSER]
                if attempted_adaptive
                else ["pymupdf4llm-layout"]
            ),
            "prediction_source": (
                option.prediction_source
                if option is not None
                else ("learned" if router.learned else "heuristic")
            ),
            "predicted_utility": (
                option.predicted_utility if option is not None else None
            ),
            "baseline_utility": (
                option.baseline_utility if option is not None else None
            ),
            "expected_gain": option.expected_gain if option is not None else None,
            "routing_reasons": list(option.reasons) if option is not None else [],
            "estimated_cost_units": option.cost_units if option is not None else 0.0,
            "observed_primary_ms_per_page": round(primary_page_ms, 3),
            "observed_upgrade_ms_per_page": (
                round(adaptive_page_ms, 3) if attempted_adaptive else 0.0
            ),
            "verifier_rollback": attempted_adaptive
            and parser == "pymupdf4llm-layout",
        }

    final_quality = evaluate_partition(
        final_elements,
        total_pages,
        page_min,
        ignored_pages=navigation_pages,
    )
    final_structure = evaluate_structure_coverage(final_elements, structure_exp)
    docling_error: str | None = None
    docling_pages_used: list[int] = []
    docling_text_pages: list[int] = []
    docling_allocation = router.allocate([], remaining_budget)
    docling_elapsed_ms = 0.0

    # Docling is comparatively expensive, so use it only to repair pages that
    # still have weak text or missing structures after the fast/adaptive pass.
    actionable_bad = sorted(set(final_quality["bad_pages"]) - navigation_pages)
    needs_text_repair = final_quality["score"] < appConfig["pdf_min_quality"]
    structure_repair_pages = _structure_repair_pages(final_structure)
    docling_candidates = sorted(
        structure_repair_pages
        | (set(actionable_bad) if needs_text_repair else set())
    )
    if docling_candidates:
        current_pages = elements_by_page(final_elements)
        docling_options = []
        for page_number in docling_candidates:
            current_quality = evaluate_page_elements(
                current_pages.get(page_number, [])
            )["score"]
            current_structure = evaluate_structure_coverage(
                current_pages.get(page_number, []),
                {
                    page_number: structure_exp.get(
                        page_number,
                        {"tables": 0, "images": 0},
                    )
                },
            )["score"]
            current_features = dict(page_features.get(page_number, {}))
            current_features["primary_quality"] = current_quality
            current_features["primary_structure"] = current_structure
            docling_options.append(
                router.make_option(
                    page_number,
                    DOCLING_PARSER,
                    current_features,
                    mandatory=True,
                    reasons=(
                        "post_adaptive_text_repair"
                        if page_number in actionable_bad
                        else "post_adaptive_structure_repair",
                    ),
                )
            )
        docling_allocation = router.allocate(docling_options, remaining_budget)
        repair_pages = [item.page_number for item in docling_allocation.selected]
        if remaining_budget is not None:
            remaining_budget = max(
                0.0,
                remaining_budget - docling_allocation.spent_units,
            )
        if repair_pages:
            try:
                docling_started = perf_counter()
                docling_elements = _filter_navigation_pages(
                    _partition_with_docling(
                        filename_str,
                        languages,
                        repair_pages,
                    ),
                    navigation_pages,
                )
                docling_elapsed_ms = (perf_counter() - docling_started) * 1000.0
                docling_pages = elements_by_page(docling_elements)
                current_pages = elements_by_page(final_elements)
                repaired: ElementList = []
                per_page_docling_ms = docling_elapsed_ms / max(1, len(repair_pages))
                option_by_page = {
                    item.page_number: item for item in docling_allocation.selected
                }
                for page_num in range(1, total_pages + 1):
                    if page_num in navigation_pages:
                        continue
                    current_page = current_pages.get(page_num, [])
                    docling_page = docling_pages.get(page_num, [])
                    merged, text_replaced = _merge_docling_page(
                        current_page,
                        docling_page,
                        structure_exp.get(
                            page_num,
                            {"tables": 0, "images": 0},
                        ),
                        page_min,
                    )
                    repaired.extend(merged)
                    option = option_by_page.get(page_num)
                    if option is not None:
                        record = route_records.setdefault(page_num, {})
                        record.setdefault("attempted_parsers", []).append(
                            DOCLING_PARSER
                        )
                        record["docling_predicted_utility"] = (
                            option.predicted_utility
                        )
                        record["docling_expected_gain"] = option.expected_gain
                        record["estimated_cost_units"] = round(
                            float(record.get("estimated_cost_units", 0.0) or 0.0)
                            + option.cost_units,
                            6,
                        )
                        record["observed_docling_ms_per_page"] = round(
                            per_page_docling_ms,
                            3,
                        )
                    if merged != current_page:
                        docling_pages_used.append(page_num)
                        route_records[page_num]["selected_parser"] = (
                            "docling-text"
                            if text_replaced
                            else f"{route_records[page_num]['selected_parser']}+docling-structure"
                        )
                        route_records[page_num]["selection_reason"] = (
                            "verified_docling_text_repair"
                            if text_replaced
                            else "verified_docling_structure_repair"
                        )
                    elif option is not None:
                        route_records[page_num]["docling_verifier_rollback"] = True
                    if text_replaced:
                        docling_text_pages.append(page_num)
                final_elements = repaired
                final_quality = evaluate_partition(
                    final_elements,
                    total_pages,
                    page_min,
                    ignored_pages=navigation_pages,
                )
                final_structure = evaluate_structure_coverage(
                    final_elements,
                    structure_exp,
                )
            except Exception as exc:
                docling_elapsed_ms = (perf_counter() - docling_started) * 1000.0
                docling_error = str(exc)
                logger.warning(
                    "pdf_ensemble_docling_repair_unavailable",
                    error=docling_error,
                    exc_info=True,
                )

    final_pages = elements_by_page(final_elements)
    for page_number, page_elements in final_pages.items():
        record = route_records.setdefault(
            page_number,
            {
                "page_number": page_number,
                "selected_parser": "pymupdf4llm-layout",
                "selection_reason": "fast_parser_sufficient",
                "attempted_parsers": ["pymupdf4llm-layout"],
                "estimated_cost_units": 0.0,
            },
        )
        verified_quality = evaluate_page_elements(page_elements)["score"]
        verified_structure = evaluate_structure_coverage(
            page_elements,
            {
                page_number: structure_exp.get(
                    page_number,
                    {"tables": 0, "images": 0},
                )
            },
        )["score"]
        record["verified_text_quality"] = verified_quality
        record["verified_structure_quality"] = verified_structure
        record["router_model_loaded"] = router.learned
        record["document_budget_units"] = configured_budget or None
        annotate_page_provenance(page_elements, record)

    total_router_spent = round(
        adaptive_allocation.spent_units + docling_allocation.spent_units,
        6,
    )
    logger.info(
        "pdf_ensemble_completed",
        primary_quality=primary_quality["score"],
        final_quality=final_quality["score"],
        structure_quality=final_structure["score"],
        missing_structures=final_structure["missing_pages"],
        parser_by_page=parser_by_page,
        fallback_candidates=adaptive_candidate_pages,
        fallback_pages=fallback_pages,
        fragmented_pages=sorted(fragmented),
        bad_pages=sorted(set(final_quality["bad_pages"]) - navigation_pages),
        docling_candidates=docling_candidates,
        docling_pages_used=docling_pages_used,
        docling_text_pages=docling_text_pages,
        docling_error=docling_error,
        router_model_loaded=router.learned,
        router_budget_units=(configured_budget or None),
        router_spent_units=total_router_spent,
        router_skipped=[
            item.to_dict()
            for item in (
                *adaptive_allocation.skipped,
                *docling_allocation.skipped,
            )
        ],
        page_route_trace=[route_records[key] for key in sorted(route_records)],
        primary_elapsed_ms=round(primary_elapsed_ms, 3),
        adaptive_elapsed_ms=round(adaptive_elapsed_ms, 3),
        docling_elapsed_ms=round(docling_elapsed_ms, 3),
    )

    _check_quality_gate(
        final_quality, final_structure, navigation_pages, "Ensemble PDF"
    )
    from src.rag.ingestion.element_context import normalize_elements_context

    return normalize_elements_context(final_elements, str(filename))
