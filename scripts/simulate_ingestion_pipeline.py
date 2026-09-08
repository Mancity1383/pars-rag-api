"""Production-connected simulation for the PDF ingestion subsystem.

The simulation creates one deterministic six-page PDF corpus, runs real
PyMuPDF profiling/native extraction/quality/structure code, then exercises the
page-routing and predictive orchestration layers with deterministic visual and
expensive-parser doubles. No Oracle, external LLM, OCR binary, or downloaded
layout model is required.
"""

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
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from unstructured.documents.elements import (  # noqa: E402
    ElementMetadata,
    Image,
    Table,
    Text,
)

from src.rag.ingestion.pdf_dispatch import (  # noqa: E402
    _inspect_pdf,
    _passes_quality_gate,
)
from src.rag.ingestion.pdf_layout_cascade import (  # noqa: E402
    CascadePreflightPredictor,
    PyMuPDFCheapProfiler,
    VisualBox,
    VisualPagePrediction,
)
from src.rag.ingestion.pdf_preflight_predictor import (  # noqa: E402
    DocumentPrediction,
    PagePrediction,
    PageRoute,
)
from src.rag.ingestion.pdf_quality import (  # noqa: E402
    elements_by_page,
    evaluate_partition,
    evaluate_structure_coverage,
    evaluate_text_quality,
    inspect_pdf_structure,
)
from src.rag.ingestion.pdf_rtl import (  # noqa: E402
    pages_with_visual_persian_glyphs,
)
from src.rag.ingestion.pymupdf_native_partitioning import (  # noqa: E402
    partition_pdf_pymupdf_native,
)
from src.utils.persian_normalizer import normalize_search_text  # noqa: E402

PERSIAN_SENTENCE = "شرایط خرید اقساطی شاهین"
ENGLISH_SENTENCE = "Native ingestion preserves the searchable evidence layer."


class _StaticBasePredictor:
    name = "simulation-cheap"

    def __init__(self, pages: list[PagePrediction]):
        self.pages = tuple(pages)

    def predict(self, _filename: str) -> DocumentPrediction:
        return DocumentPrediction(
            backend=self.name,
            page_count=len(self.pages),
            pages=self.pages,
            elapsed_ms=0.1,
        )


class _StaticVisualDetector:
    name = "simulation-visual"

    def __init__(self, predictions: dict[int, VisualPagePrediction]):
        self.predictions = predictions
        self.calls: list[list[int]] = []

    def predict_pages(
        self,
        _filename: str,
        page_numbers: list[int],
    ) -> dict[int, VisualPagePrediction]:
        self.calls.append(list(page_numbers))
        return {
            page_number: self.predictions[page_number] for page_number in page_numbers
        }


def _page_prediction(
    page_number: int,
    route: PageRoute,
    *reasons: str,
    has_table: bool = False,
) -> PagePrediction:
    return PagePrediction(
        page_number=page_number,
        route=route,
        confidence=0.82,
        reasons=tuple(reasons),
        has_table=has_table,
        upstream_route="simulation",
    )


def _visual_text_page(page_number: int) -> VisualPagePrediction:
    return VisualPagePrediction(
        page_number=page_number,
        width=612,
        height=792,
        boxes=(
            VisualBox(
                label="text",
                score=0.95,
                coordinate=(50, 60, 560, 720),
            ),
        ),
    )


def _font_path() -> Path:
    candidates = [
        Path("C:/Windows/Fonts/tahoma.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError("No Unicode TrueType font was found for the simulation")


def create_synthetic_corpus(output_pdf: Path) -> None:
    """Create native, RTL, column, table, scan, and blank PDF pages."""
    import arabic_reshaper
    from bidi.algorithm import get_display
    from PIL import Image as PILImage
    from PIL import ImageDraw, ImageFont
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    font_path = _font_path()
    font_name = "IngestionSimulationUnicode"
    if font_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(font_name, str(font_path)))

    width, height = letter
    document = canvas.Canvas(str(output_pdf), pagesize=letter, pageCompression=1)
    document.setTitle("ParsIngest deterministic ingestion simulation corpus")

    # Page 1: clean native English, single column.
    document.setFont(font_name, 15)
    document.drawString(55, height - 65, "Page 1 - Native English")
    document.setFont(font_name, 11)
    for index in range(8):
        document.drawString(
            65,
            height - 110 - index * 24,
            f"{ENGLISH_SENTENCE} Record ID EN-{index + 1:02d}.",
        )
    document.showPage()

    # Page 2: visually stored Persian presentation forms plus Latin text.
    document.setFont(font_name, 15)
    document.drawString(55, height - 65, "Page 2 - Mixed Persian English")
    document.setFont(font_name, 13)
    persian_lines = [
        PERSIAN_SENTENCE,
        "این صفحه برای بررسی ترتیب منطقی متن فارسی طراحی شده است",
        "پردازش اسناد سازمانی فارسی و انگلیسی باید دقیق و سریع باشد",
    ]
    for index, logical in enumerate(persian_lines):
        visual = get_display(arabic_reshaper.reshape(logical))
        document.drawRightString(width - 60, height - 120 - index * 35, visual)
    document.setFont(font_name, 11)
    document.drawString(
        60,
        height - 250,
        "Enterprise PDF RAG keeps identifiers MIX-2048 and source pages.",
    )
    document.showPage()

    # Page 3: independent, vertically overlapping left/right text blocks.
    document.setFont(font_name, 15)
    document.drawString(55, height - 55, "Page 3 - Two Columns")
    document.setFont(font_name, 9)
    left_column = document.beginText(45, height - 105)
    left_column.setFont(font_name, 9)
    left_column.setLeading(58)
    right_column = document.beginText(width / 2 + 18, height - 105)
    right_column.setFont(font_name, 9)
    right_column.setLeading(58)
    for index in range(6):
        left_column.textLine(
            f"Left block {index + 1}: alpha evidence remains in reading order."
        )
        right_column.textLine(
            f"Right block {index + 1}: beta evidence is a separate column."
        )
    document.drawText(left_column)
    document.drawText(right_column)
    document.showPage()

    # Page 4: vector-grid table with stable identifiers and numeric values.
    document.setFont(font_name, 15)
    document.drawString(55, height - 55, "Page 4 - Table Heavy")
    left, top = 55, height - 100
    column_widths = [95, 150, 95, 110]
    row_height = 34
    rows = 8
    x_positions = [left]
    for column_width in column_widths:
        x_positions.append(x_positions[-1] + column_width)
    for x in x_positions:
        document.line(x, top, x, top - rows * row_height)
    for row in range(rows + 1):
        y = top - row * row_height
        document.line(left, y, x_positions[-1], y)
    table_rows = [
        ["ID", "Description", "Value", "Unit"],
        *[
            [f"T-{index:02d}", f"Measurement row {index}", str(index * 7), "bar"]
            for index in range(1, rows)
        ],
    ]
    document.setFont(font_name, 9)
    for row_index, row in enumerate(table_rows):
        y = top - row_index * row_height - 21
        for column_index, value in enumerate(row):
            document.drawString(x_positions[column_index] + 5, y, value)
    document.showPage()

    # Page 5: raster-only scan with no searchable text layer.
    scan = PILImage.new("RGB", (1224, 1584), "white")
    draw = ImageDraw.Draw(scan)
    scan_font = ImageFont.truetype(str(font_path), 34)
    draw.rectangle((60, 60, 1164, 1524), outline="black", width=4)
    draw.text((110, 140), "SCANNED PAGE - OCR REQUIRED", fill="black", font=scan_font)
    for index in range(12):
        draw.text(
            (110, 240 + index * 85),
            f"Raster evidence line {index + 1}: SCAN-{100 + index}",
            fill="black",
            font=scan_font,
        )
    document.drawImage(
        ImageReader(scan),
        0,
        0,
        width=width,
        height=height,
        preserveAspectRatio=False,
        mask="auto",
    )
    document.showPage()

    # Page 6: intentional blank page; coverage checks must not invent evidence.
    document.showPage()
    document.save()


def _predict_corpus(
    corpus: Path,
) -> tuple[DocumentPrediction, _StaticVisualDetector]:
    pages = [
        _page_prediction(1, PageRoute.NATIVE_FAST, "clean_text_layer"),
        _page_prediction(2, PageRoute.LAYOUT, "quality_flag:layout_uncertain"),
        _page_prediction(3, PageRoute.NATIVE_FAST, "cheap_text_layer"),
        _page_prediction(
            4,
            PageRoute.LAYOUT,
            "table_line_density",
            has_table=True,
        ),
        _page_prediction(
            5,
            PageRoute.FALLBACK,
            "high_image_coverage_without_native_text",
        ),
        _page_prediction(6, PageRoute.NATIVE_FAST, "blank_page"),
    ]
    visual = _StaticVisualDetector({2: _visual_text_page(2)})
    predictor = CascadePreflightPredictor(
        _StaticBasePredictor(pages),
        visual,
        profiler=PyMuPDFCheapProfiler(),
        max_visual_pages=2,
        max_visual_fraction=1.0,
    )
    return predictor.predict(str(corpus)), visual


def _synthetic_expensive_elements(
    route: PageRoute,
    filename: str,
    _languages: list[str],
    page_numbers: list[int],
) -> list[Any]:
    if route == PageRoute.NATIVE_FAST:
        return partition_pdf_pymupdf_native(filename, page_numbers=page_numbers)
    elements: list[Any] = []
    for page_number in page_numbers:
        metadata = ElementMetadata(page_number=page_number)
        if route == PageRoute.LAYOUT and page_number == 3:
            elements.append(
                Text(
                    "Left and right column evidence preserved as layout text.",
                    metadata=metadata,
                )
            )
        elif route == PageRoute.LAYOUT and page_number == 4:
            elements.append(
                Table(
                    "[TABLE]\n[SCHEMA] ID | Description | Value | Unit\n"
                    "[ROW 1] ID: T-01; Description: Measurement row 1; "
                    "Value: 7; Unit: bar",
                    metadata=metadata,
                )
            )
        elif route == PageRoute.FALLBACK and page_number == 5:
            elements.append(
                Text(
                    "OCR recovered raster evidence SCAN-100 through SCAN-111.",
                    metadata=metadata,
                )
            )
            elements.append(Image("Scanned source page", metadata=metadata))
    return elements


def _run_predictive_orchestration(
    corpus: Path,
    prediction: DocumentPrediction,
) -> list[Any]:
    import src.rag.ingestion.pdf_predictive_partitioning as predictive

    class _Predictor:
        def predict(self, _filename: str) -> DocumentPrediction:
            return prediction

    original_run_group = predictive._run_group
    predictive._run_group = _synthetic_expensive_elements
    try:
        return predictive.partition_pdf_predictive(
            corpus,
            ["fas", "eng"],
            predictor=_Predictor(),
        )
    finally:
        predictive._run_group = original_run_group


def run_simulation(corpus: Path) -> dict[str, Any]:
    create_synthetic_corpus(corpus)

    import fitz

    with fitz.open(corpus) as document:
        page_count = len(document)
        rendered_page_sizes = []
        for page in document:
            pixmap = page.get_pixmap(matrix=fitz.Matrix(0.5, 0.5), alpha=False)
            rendered_page_sizes.append(
                (pixmap.width, pixmap.height, len(pixmap.samples))
            )

    profiler = PyMuPDFCheapProfiler()
    signals = profiler.profile(str(corpus), list(range(1, page_count + 1)))
    prediction, visual = _predict_corpus(corpus)
    routes = {page.page_number: page.route.value for page in prediction.pages}

    native = partition_pdf_pymupdf_native(str(corpus), page_numbers=[1, 2])
    native_pages = elements_by_page(native)
    page_1_text = "\n".join(element.text for element in native_pages.get(1, []))
    page_2_text = "\n".join(element.text for element in native_pages.get(2, []))
    normalized_page_2 = normalize_search_text(page_2_text)
    normalized_expected_persian = normalize_search_text(PERSIAN_SENTENCE)

    scanned_native = partition_pdf_pymupdf_native(str(corpus), page_numbers=[5])
    structure = inspect_pdf_structure(str(corpus), page_numbers=[4, 5])
    native_table = partition_pdf_pymupdf_native(str(corpus), page_numbers=[4])
    native_structure_score = evaluate_structure_coverage(
        native_table, {4: structure[4]}
    )

    predictive_elements = _run_predictive_orchestration(corpus, prediction)
    predictive_pages = elements_by_page(predictive_elements)
    predictive_structure = evaluate_structure_coverage(
        predictive_elements,
        {4: structure[4], 5: structure[5]},
    )
    predictive_quality = evaluate_partition(
        predictive_elements,
        total_pages=page_count,
        ignored_pages={6},
        minimum_page_quality=0.62,
    )

    inspection = _inspect_pdf(str(corpus), include_structure=True)
    incomplete_rejected = False
    try:
        _passes_quality_gate(
            native_pages.get(1, []), "simulation-incomplete", inspection
        )
    except ValueError:
        incomplete_rejected = True

    clean_quality = evaluate_text_quality(ENGLISH_SENTENCE * 4)
    corrupt_quality = evaluate_text_quality("Ã© (cid:12) � " * 50)
    visual_persian_pages = pages_with_visual_persian_glyphs(
        str(corpus),
        range(1, page_count + 1),
    )

    provenance_records = [
        getattr(element.metadata, "parser_provenance", None)
        for element in predictive_elements
        if getattr(element, "metadata", None) is not None
    ]
    checks = {
        "pdf_reopens_with_six_pages": page_count == 6,
        "every_page_renders_nonempty": len(rendered_page_sizes) == 6
        and all(
            width > 0 and height > 0 and samples > 0
            for width, height, samples in rendered_page_sizes
        ),
        "native_english_text_preserved": ENGLISH_SENTENCE in page_1_text,
        "persian_logical_order_preserved": normalized_expected_persian
        in normalized_page_2,
        "visual_persian_glyph_page_detected": 2 in visual_persian_pages,
        "mixed_script_signal_detected": signals[2].mixed_rtl_ltr,
        "two_column_geometry_detected": signals[3].has_columns,
        "table_vector_density_detected": signals[4].drawing_line_count >= 12,
        "scan_image_coverage_detected": signals[5].image_coverage >= 0.9,
        "scan_has_no_native_text": scanned_native == [],
        "source_table_detected": structure[4]["tables"] >= 1,
        "full_page_scan_not_misclassified_as_figure": structure[5]["images"] == 0,
        "native_baseline_does_not_fake_table": native_structure_score["detected_tables"]
        == 0,
        "cascade_routes_native_simple_page": routes[1] == PageRoute.NATIVE_FAST.value,
        "cascade_routes_columns_to_layout": routes[3] == PageRoute.LAYOUT.value,
        "cascade_routes_table_to_layout": routes[4] == PageRoute.LAYOUT.value,
        "cascade_keeps_scan_in_fallback": routes[5] == PageRoute.FALLBACK.value,
        "visual_model_only_called_for_uncertain_page": visual.calls == [[2]],
        "predictive_output_covers_all_material_pages": set(range(1, 6)).issubset(
            predictive_pages
        ),
        "predictive_structure_preserved": predictive_structure["missing_pages"] == {},
        "predictive_quality_passes": predictive_quality["score"] >= 0.9
        and predictive_quality["bad_pages"] == [],
        "routing_provenance_attached": bool(provenance_records)
        and all(isinstance(record, dict) for record in provenance_records),
        "corrupt_text_scores_below_clean_text": corrupt_quality["score"]
        < clean_quality["score"],
        "incomplete_material_pages_rejected": incomplete_rejected,
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "status": "passed" if not failed else "failed",
        "checks_passed": sum(checks.values()),
        "checks_total": len(checks),
        "failed_checks": failed,
        "corpus": str(corpus.resolve()),
        "routes": routes,
        "signals": {
            page_number: {
                "text_chars": signal.text_chars,
                "mixed_rtl_ltr": signal.mixed_rtl_ltr,
                "has_columns": signal.has_columns,
                "drawing_line_count": signal.drawing_line_count,
                "image_coverage": round(signal.image_coverage, 4),
                "reasons": list(signal.reasons),
            }
            for page_number, signal in signals.items()
        },
        "quality": {
            "predictive": predictive_quality,
            "clean_text": clean_quality,
            "corrupt_text": corrupt_quality,
        },
        "structure": {
            "source": structure,
            "predictive": predictive_structure,
        },
        "checks": checks,
    }


def run_real_pipeline(corpus: Path) -> dict[str, Any]:
    """Run the configured production fallback chain on the synthetic corpus."""
    from src.rag.ingestion.pdf_dispatch import partition_pdf_with_fallback

    try:
        elements = partition_pdf_with_fallback(str(corpus))
    except Exception as exc:  # noqa: BLE001 - integration result, reported verbatim
        return {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "checks": {},
        }

    pages = elements_by_page(elements)
    quality = evaluate_partition(
        elements,
        total_pages=6,
        ignored_pages={6},
        minimum_page_quality=0.62,
    )
    expected_structure = inspect_pdf_structure(str(corpus), page_numbers=[4])
    structure = evaluate_structure_coverage(elements, expected_structure)
    page_2_text = "\n".join(
        str(getattr(element, "text", "") or "") for element in pages.get(2, [])
    )
    page_5_text = "\n".join(
        str(getattr(element, "text", "") or "") for element in pages.get(5, [])
    )
    provenance = [
        getattr(getattr(element, "metadata", None), "parser_provenance", None)
        for element in elements
    ]
    checks = {
        "material_pages_covered": set(range(1, 6)).issubset(pages),
        "persian_order_preserved": normalize_search_text(PERSIAN_SENTENCE)
        in normalize_search_text(page_2_text),
        "scan_ocr_evidence_recovered": "SCAN-100" in page_5_text,
        "table_preserved": structure["detected_tables"] >= 1
        and structure["missing_pages"] == {},
        "quality_gate_passes": quality["score"] >= 0.9 and quality["bad_pages"] == [],
        "production_provenance_present": any(
            isinstance(record, dict) for record in provenance
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "status": "passed" if not failed else "failed",
        "checks_passed": sum(checks.values()),
        "checks_total": len(checks),
        "failed_checks": failed,
        "element_count": len(elements),
        "page_element_counts": {
            page_number: len(page_elements)
            for page_number, page_elements in sorted(pages.items())
        },
        "parser_names": sorted(
            {
                str(getattr(element.metadata, "parser_name", "") or "")
                for element in elements
                if getattr(element, "metadata", None) is not None
            }
        ),
        "quality": quality,
        "structure": structure,
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-pdf",
        type=Path,
        default=PROJECT_ROOT / "output" / "pdf" / "ingestion_simulation_corpus.pdf",
    )
    parser.add_argument(
        "--run-real-pipeline",
        action="store_true",
        help="also execute the configured GlyphRush/layout/OCR fallback chain",
    )
    args = parser.parse_args()
    report = run_simulation(args.output_pdf)
    if args.run_real_pipeline:
        real_pipeline = run_real_pipeline(args.output_pdf)
        report["real_pipeline"] = real_pipeline
        if real_pipeline["status"] != "passed":
            report["status"] = "failed"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
