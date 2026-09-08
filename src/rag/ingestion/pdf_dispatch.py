"""Configured PDF backend dispatch with shared quality gates."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from unstructured.documents.elements import ElementMetadata, Text

from src.config.index import appConfig
from src.config.logging import get_logger
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)

SUPPORTED_STRATEGIES = {
    "predictive",
    "ensemble",
    "docling",
    "adaptive",
    "hi_res",
    "auto",
    "ocr_only",
    "pypdf",
    "tesseract",
    "paddleocr",
    "fast",
}


@dataclass(frozen=True)
class PDFInspection:
    total_pages: int | None
    navigation_pages: set[int]
    structure_expectations: dict[int, Any]
    material_pages: set[int] | None = None


def _validate_pdf_resource_limits(filename: str) -> int:
    """Reject pathological page counts before any expensive parser starts."""
    import fitz

    with fitz.open(filename) as document:
        page_count = len(document)
    maximum = max(1, int(appConfig.get("pdf_ingestion_max_pages", 2000)))
    if page_count < 1:
        raise ValueError("PDF contains no pages")
    if page_count > maximum:
        raise ValueError(
            f"PDF has {page_count} pages; configured maximum is {maximum}"
        )
    return page_count


def _inspect_pdf(filename: str, *, include_structure: bool = True) -> PDFInspection:
    try:
        import fitz

        from src.rag.ingestion.pdf_partitioning import (
            _find_toc_pages,
            _is_toc_page,
        )
        from src.rag.ingestion.pdf_quality import (
            inspect_pdf_structure,
            page_has_material_content,
        )

        with fitz.open(filename) as document:
            total_pages = len(document)
            material_pages = {
                page.number + 1 for page in document if page_has_material_content(page)
            }
            navigation_pages = _find_toc_pages(document) | {
                page.number + 1
                for page in document
                if _is_toc_page(normalize_persian_text(page.get_text("text") or ""))
            }
            if not appConfig.get("pdf_skip_navigation_pages", True):
                navigation_pages = set()
        expectations = (
            {
                number: expected
                for number, expected in inspect_pdf_structure(filename).items()
                if number not in navigation_pages
            }
            if include_structure
            else {}
        )
        return PDFInspection(
            total_pages,
            navigation_pages,
            expectations,
            material_pages,
        )
    except Exception as exc:
        logger.warning("pdf_preflight_inspection_failed", error=str(exc))
        return PDFInspection(None, set(), {}, None)


def _partition_docling(filename: str, languages: list[str]) -> list[Any]:
    from src.rag.ingestion.docling_partitioning import partition_pdf_docling

    return partition_pdf_docling(
        filename,
        languages,
        device=appConfig.get("docling_device", "auto"),
        ocr_enabled=appConfig.get("docling_ocr_enabled", True),
        image_scale=appConfig.get("docling_image_scale", 2.0),
        timeout_seconds=appConfig.get("docling_timeout_seconds", 300),
        num_threads=appConfig.get("docling_num_threads", 4),
        batch_size=appConfig.get("docling_batch_size", 8),
        queue_size=appConfig.get("docling_queue_size", 16),
        page_batch_size=appConfig.get("docling_page_batch_size", 10),
        max_image_pixels=appConfig.get("docling_max_image_pixels", 2097152),
        max_image_bytes=appConfig.get("docling_max_image_bytes", 1048576),
    )


def _partition_pypdf(filename: str, _languages: list[str]) -> list[Any]:
    import pypdf

    result = []
    for index, page in enumerate(pypdf.PdfReader(filename).pages):
        text = page.extract_text() or ""
        if text.strip():
            result.append(
                Text(
                    text=normalize_persian_text(text),
                    metadata=ElementMetadata(
                        filename=os.path.basename(filename),
                        page_number=index + 1,
                    ),
                )
            )
    return result


def _partition_tesseract(filename: str, languages: list[str]) -> list[Any]:
    import fitz

    from src.rag.ingestion.pdf_partitioning import _ocr_page

    result = []
    with fitz.open(filename) as document:
        for page in document:
            result.extend(_ocr_page(page, languages))
    return result


def _partition_unstructured(
    filename: str,
    languages: list[str],
    strategy: str,
) -> list[Any]:
    from unstructured.partition.pdf import partition_pdf

    kwargs: dict[str, Any] = {"filename": filename, "strategy": strategy}
    if strategy in {"hi_res", "auto"}:
        kwargs.update(
            infer_table_structure=True,
            languages=languages,
            detect_language_per_element=True,
            pdf_image_dpi=appConfig["pdf_ocr_dpi"],
        )
        if appConfig["pdf_extract_forms"]:
            kwargs["extract_forms"] = True
    elif strategy == "ocr_only":
        kwargs["languages"] = languages
    if strategy == "hi_res":
        kwargs.update(
            extract_image_block_types=["Image", "Table"],
            extract_image_block_to_payload=True,
        )
    try:
        return partition_pdf(**kwargs)
    except NotImplementedError as exc:
        if kwargs.pop(
            "extract_forms", None
        ) and "Form extraction not yet available" in str(exc):
            logger.warning(
                "unstructured_form_extraction_unavailable_retrying",
                strategy=strategy,
                error=str(exc),
            )
            return partition_pdf(**kwargs)
        raise


def _run_strategy(
    strategy: str,
    filename: str,
    languages: list[str],
) -> list[Any]:
    if strategy == "predictive":
        from src.rag.ingestion.pdf_predictive_partitioning import (
            partition_pdf_predictive,
        )

        return partition_pdf_predictive(filename, languages)
    if strategy == "ensemble":
        from src.rag.ingestion.pdf_ensemble import partition_pdf_ensemble

        return partition_pdf_ensemble(filename, languages)
    if strategy == "docling":
        return _partition_docling(filename, languages)
    if strategy == "adaptive":
        from src.rag.ingestion.pdf_partitioning import partition_pdf_adaptive

        return partition_pdf_adaptive(filename, languages)
    if strategy == "pypdf":
        return _partition_pypdf(filename, languages)
    if strategy == "tesseract":
        return _partition_tesseract(filename, languages)
    if strategy == "paddleocr":
        from src.rag.ingestion.paddleocr_partitioning import partition_pdf_paddleocr

        return partition_pdf_paddleocr(filename)
    return _partition_unstructured(filename, languages, strategy)


def _passes_quality_gate(
    elements: list[Any],
    strategy: str,
    inspection: PDFInspection,
) -> bool:
    from src.rag.ingestion.pdf_quality import (
        evaluate_partition,
        evaluate_structure_coverage,
    )

    quality = evaluate_partition(
        elements,
        total_pages=inspection.total_pages,
        minimum_page_quality=appConfig.get("pdf_min_partition_page_quality", 0.62),
        ignored_pages=inspection.navigation_pages,
    )
    if quality["score"] < appConfig["pdf_min_quality"]:
        raise ValueError(
            f"quality gate rejected {strategy}: {quality['score']} < "
            f"{appConfig['pdf_min_quality']}; bad_pages={quality['bad_pages']}"
        )
    bad_pages = sorted(set(quality["bad_pages"]) - inspection.navigation_pages)
    bad_material_pages = (
        sorted(set(bad_pages) & inspection.material_pages)
        if inspection.material_pages is not None
        else bad_pages
    )
    if bad_material_pages:
        raise ValueError(
            f"quality gate rejected {strategy}: low-quality or missing material "
            f"pages={bad_material_pages}; quality_score={quality['score']}"
        )
    structure = evaluate_structure_coverage(
        elements,
        inspection.structure_expectations,
    )
    structure_mode = str(
        appConfig.get("pdf_structure_gate_mode", "reject")
    ).strip().casefold()
    minimum_structure = float(appConfig.get("pdf_min_structure_quality", 0.75))
    if structure_mode == "reject" and structure["score"] < minimum_structure:
        raise ValueError(
            f"quality gate rejected {strategy}: structure quality "
            f"{structure['score']:.3f} < {minimum_structure:.3f}; "
            f"missing={structure['missing_pages']}"
        )
    if structure["missing_pages"]:
        logger.warning(
            "pdf_partition_accepted_with_low_confidence_pages",
            strategy=strategy,
            bad_pages=bad_pages,
            structure_score=structure["score"],
            missing_structures=structure["missing_pages"],
            quality_score=quality["score"],
        )
    logger.info(
        "pdf_partition_strategy_succeeded",
        strategy=strategy,
        element_count=len(elements),
        quality_score=quality["score"],
        coverage=quality["coverage"],
        structure_score=structure["score"],
    )
    return True


def partition_pdf_with_fallback(filename: str) -> list[Any]:
    """Try configured backends in order and return the first quality result."""

    _validate_pdf_resource_limits(filename)
    languages = appConfig["ocr_languages"]
    strategies = appConfig["pdf_partition_strategies"]
    full_inspection: PDFInspection | None = None
    fast_inspection: PDFInspection | None = None
    for strategy in strategies:
        if strategy not in SUPPORTED_STRATEGIES:
            logger.warning(
                "pdf_partition_unknown_strategy_skipped",
                strategy=strategy,
            )
            continue
        try:
            elements = _run_strategy(strategy, filename, languages)
            if not elements:
                logger.warning(
                    "pdf_partition_strategy_returned_no_elements",
                    strategy=strategy,
                    languages=languages,
                )
                continue
            if strategy == "ensemble":
                if fast_inspection is None:
                    # Ensemble already performs its own full structure and
                    # repair pass, so repeating geometry inspection here is
                    # unnecessary.
                    fast_inspection = _inspect_pdf(
                        filename,
                        include_structure=False,
                    )
                inspection = fast_inspection
            else:
                # Predictive parsing checks page coverage and basic table
                # presence internally, but independent structure identities,
                # figures and caption links still need the shared gate.
                if full_inspection is None:
                    full_inspection = _inspect_pdf(filename)
                inspection = full_inspection
            _passes_quality_gate(elements, strategy, inspection)
            return elements
        except Exception as exc:
            logger.warning(
                "pdf_partition_strategy_failed",
                strategy=strategy,
                languages=languages,
                error=str(exc),
                exc_info=True,
            )
    raise ValueError(
        "All configured PDF partition strategies failed or returned zero "
        f"elements: {strategies}"
    )
