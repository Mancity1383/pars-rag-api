import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from evaluation.scripts.benchmark_pdf_preflight_predictors import _gold_oracle
from src.rag.ingestion.pdf_layout_cascade import (
    CascadePreflightPredictor,
    CheapPageSignals,
    PyMuPDFCheapProfiler,
    VisualBox,
    VisualPagePrediction,
)
from src.rag.ingestion.pdf_preflight_predictor import (
    DocumentPrediction,
    GlyphRushPredictor,
    PagePrediction,
    PageRoute,
    PdfInspectorPredictor,
    make_preflight_predictor,
)


@pytest.mark.unit
def test_pdf_inspector_maps_ocr_layout_and_native_pages(monkeypatch, tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-test")
    result = SimpleNamespace(
        page_count=3,
        pages_needing_ocr=[3],
        pages_with_tables=[2],
        pages_with_columns=[],
        ocr_reasons_by_page=[SimpleNamespace(page=3, reasons=["scanned"])],
        confidence=0.9,
        has_encoding_issues=False,
        pdf_type="mixed",
        is_complex_layout=True,
        processing_time_ms=2,
    )
    monkeypatch.setitem(
        sys.modules,
        "pdf_inspector",
        SimpleNamespace(detect_pdf=lambda _path: result),
    )

    prediction = PdfInspectorPredictor().predict(pdf)

    assert [page.route for page in prediction.pages] == [
        PageRoute.NATIVE_FAST,
        PageRoute.LAYOUT,
        PageRoute.FALLBACK,
    ]
    assert prediction.pages[1].has_table is True
    assert prediction.pages[2].reasons == ("scanned",)


@pytest.mark.unit
def test_pdf_inspector_encoding_issue_fails_closed(monkeypatch, tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-test")
    result = SimpleNamespace(
        page_count=2,
        pages_needing_ocr=[],
        pages_with_tables=[],
        pages_with_columns=[],
        ocr_reasons_by_page=[],
        confidence=1.0,
        has_encoding_issues=True,
        pdf_type="text_based",
        is_complex_layout=False,
        processing_time_ms=1,
    )
    monkeypatch.setitem(
        sys.modules,
        "pdf_inspector",
        SimpleNamespace(detect_pdf=lambda _path: result),
    )

    prediction = PdfInspectorPredictor().predict(pdf)

    assert all(page.route == PageRoute.FALLBACK for page in prediction.pages)


@pytest.mark.unit
def test_glyphrush_maps_routes_and_unknown_route_fails_closed(monkeypatch, tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-test")
    binary = tmp_path / "glyphrush.exe"
    binary.write_bytes(b"binary")
    payload = {
        "backend": "lopdf",
        "metadata": {"parser_version": "0.1.0"},
        "page_count": 3,
        "worker_count": 1,
        "warnings_count": 0,
        "pages": [
            {
                "page_index": 0,
                "route": "native_fast_path",
                "quality_flags": [],
                "reasons": [],
                "layout": {"table_blocks": 0},
                "timings": {},
            },
            {
                "page_index": 1,
                "route": "native_fast_path",
                "quality_flags": ["table_uncertain"],
                "reasons": ["table_line_density"],
                "layout": {"table_blocks": 1},
                "timings": {},
            },
            {
                "page_index": 2,
                "route": "future_route",
                "quality_flags": [],
                "reasons": [],
                "layout": {"table_blocks": 0},
                "timings": {},
            },
        ],
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=json.dumps(payload),
            stderr="",
        ),
    )

    prediction = GlyphRushPredictor(binary).predict(pdf)

    assert [page.route for page in prediction.pages] == [
        PageRoute.NATIVE_FAST,
        PageRoute.LAYOUT,
        PageRoute.FALLBACK,
    ]
    assert "unknown_glyphrush_route:future_route" in prediction.pages[2].reasons


@pytest.mark.unit
def test_predictor_factory_rejects_unknown_backend():
    with pytest.raises(ValueError, match="pdf-inspector.*glyphrush"):
        make_preflight_predictor("not-a-backend")


@pytest.mark.unit
def test_predictor_factory_builds_cascade_without_starting_visual_worker(tmp_path):
    glyphrush = tmp_path / "glyphrush.exe"
    glyphrush.write_bytes(b"binary")
    worker = tmp_path / "worker.py"
    worker.write_text("# not started by construction\n", encoding="utf-8")

    predictor = make_preflight_predictor(
        "cascade",
        glyphrush_binary=glyphrush,
        visual_python=sys.executable,
        visual_worker_script=worker,
    )

    assert isinstance(predictor, CascadePreflightPredictor)
    assert predictor.visual_detector.name == "pp-doclayout-s"


class _FakeBasePredictor:
    name = "fake-cheap"

    def __init__(self, pages):
        self.pages = tuple(pages)

    def predict(self, _filename):
        return DocumentPrediction(
            backend=self.name,
            page_count=len(self.pages),
            pages=self.pages,
            elapsed_ms=1.0,
        )


class _FakeProfiler:
    def __init__(self, signals):
        self.signals = signals

    def profile(self, _filename, page_numbers):
        return {
            page: self.signals[page] for page in page_numbers if page in self.signals
        }


class _FakeVisualDetector:
    name = "fake-visual"

    def __init__(self, predictions=None, error=None):
        self.predictions = predictions or {}
        self.error = error
        self.calls = []

    def predict_pages(self, _filename, page_numbers):
        self.calls.append(list(page_numbers))
        if self.error:
            raise self.error
        return {page: self.predictions[page] for page in page_numbers}


def _page(page_number, route, reasons=()):
    return PagePrediction(
        page_number=page_number,
        route=route,
        confidence=0.8,
        reasons=tuple(reasons),
        upstream_route="test",
    )


def _visual(page_number, *labels):
    return VisualPagePrediction(
        page_number=page_number,
        width=1000,
        height=1400,
        boxes=tuple(
            VisualBox(label=label, score=0.9, coordinate=(50, 50, 950, 800))
            for label in labels
        ),
    )


@pytest.mark.unit
def test_cascade_never_downgrades_hard_ocr_fallback(tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-test")
    visual = _FakeVisualDetector()
    predictor = CascadePreflightPredictor(
        _FakeBasePredictor(
            [
                _page(
                    1,
                    PageRoute.FALLBACK,
                    ("quality_flag:requires_ocr",),
                )
            ]
        ),
        visual,
        profiler=_FakeProfiler({}),
    )

    prediction = predictor.predict(pdf)

    assert prediction.pages[0].route == PageRoute.FALLBACK
    assert prediction.pages[0].decision_stage == "cheap"
    assert visual.calls == [[]]


@pytest.mark.unit
def test_cheap_profiler_marks_printable_artificial_spacing_as_broken(tmp_path):
    fitz = pytest.importorskip("fitz")
    pdf = tmp_path / "broken-text-layer.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_textbox(
        fitz.Rect(72, 72, 520, 760),
        " ".join("printablebutunusabletextlayer" * 25),
        fontsize=10,
    )
    document.save(pdf)
    document.close()

    signals = PyMuPDFCheapProfiler().profile(pdf, [1])[1]

    assert signals.broken_text_layer is True
    assert "broken_text_layer" in signals.reasons


@pytest.mark.unit
def test_cascade_broken_text_overrides_base_layout_route(tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-test")
    predictor = CascadePreflightPredictor(
        _FakeBasePredictor([_page(1, PageRoute.LAYOUT)]),
        _FakeVisualDetector(),
        profiler=_FakeProfiler(
            {
                1: CheapPageSignals(
                    page_number=1,
                    text_chars=500,
                    has_columns=True,
                    broken_text_layer=True,
                    reasons=("broken_text_layer",),
                )
            }
        ),
    )

    prediction = predictor.predict(pdf)

    assert prediction.pages[0].route == PageRoute.FALLBACK
    assert prediction.pages[0].decision_stage == "cheap"


@pytest.mark.unit
def test_cascade_escalates_suspicious_native_page_to_visual_layout(tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-test")
    signals = {
        1: CheapPageSignals(
            page_number=1,
            text_chars=400,
            rtl_chars=180,
            latin_chars=80,
            mixed_rtl_ltr=True,
            reasons=("mixed_rtl_ltr_text",),
        )
    }
    visual = _FakeVisualDetector({1: _visual(1, "table")})
    predictor = CascadePreflightPredictor(
        _FakeBasePredictor([_page(1, PageRoute.NATIVE_FAST)]),
        visual,
        profiler=_FakeProfiler(signals),
    )

    prediction = predictor.predict(pdf)

    page = prediction.pages[0]
    assert page.route == PageRoute.LAYOUT
    assert page.decision_stage == "visual"
    assert page.visual_backend == "fake-visual"
    assert page.has_table is True
    assert "visual_structure:table" in page.reasons
    assert visual.calls == [[1]]


@pytest.mark.unit
def test_cascade_can_downgrade_soft_layout_uncertainty_when_visual_is_simple(
    tmp_path,
):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-test")
    visual = _FakeVisualDetector({1: _visual(1, "text")})
    predictor = CascadePreflightPredictor(
        _FakeBasePredictor(
            [_page(1, PageRoute.FALLBACK, ("quality_flag:table_uncertain",))]
        ),
        visual,
        profiler=_FakeProfiler({1: CheapPageSignals(page_number=1, text_chars=500)}),
    )

    prediction = predictor.predict(pdf)

    assert prediction.pages[0].route == PageRoute.NATIVE_FAST
    assert "visual_simple_layout" in prediction.pages[0].reasons


@pytest.mark.unit
def test_cascade_promotes_strong_geometry_without_visual_inference(tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-test")
    visual = _FakeVisualDetector()
    predictor = CascadePreflightPredictor(
        _FakeBasePredictor(
            [_page(1, PageRoute.FALLBACK, ("quality_flag:table_uncertain",))]
        ),
        visual,
        profiler=_FakeProfiler(
            {
                1: CheapPageSignals(
                    page_number=1,
                    text_chars=800,
                    drawing_line_count=80,
                    has_columns=True,
                )
            }
        ),
    )

    prediction = predictor.predict(pdf)

    assert prediction.pages[0].route == PageRoute.LAYOUT
    assert prediction.pages[0].decision_stage == "cheap_geometry"
    assert "cascade_confident_cheap_layout" in prediction.pages[0].reasons
    assert visual.calls == [[]]


@pytest.mark.unit
def test_cascade_visual_failure_fails_suspicious_native_page_to_layout(tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-test")
    signals = {
        1: CheapPageSignals(page_number=1, mixed_rtl_ltr=True),
    }
    predictor = CascadePreflightPredictor(
        _FakeBasePredictor([_page(1, PageRoute.NATIVE_FAST)]),
        _FakeVisualDetector(error=RuntimeError("model unavailable")),
        profiler=_FakeProfiler(signals),
    )

    prediction = predictor.predict(pdf)

    assert prediction.pages[0].route == PageRoute.LAYOUT
    assert prediction.metadata["visual_error"] == "model unavailable"
    assert "visual_detector_failed_keep_safe_route" in prediction.pages[0].reasons


@pytest.mark.unit
def test_cascade_budget_defers_pages_without_unsafe_native_route(tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-test")
    pages = [_page(number, PageRoute.NATIVE_FAST) for number in range(1, 5)]
    signals = {
        number: CheapPageSignals(page_number=number, mixed_rtl_ltr=True)
        for number in range(1, 5)
    }
    visual = _FakeVisualDetector({1: _visual(1, "text")})
    predictor = CascadePreflightPredictor(
        _FakeBasePredictor(pages),
        visual,
        profiler=_FakeProfiler(signals),
        max_visual_pages=1,
        max_visual_fraction=1.0,
    )

    prediction = predictor.predict(pdf)

    assert prediction.pages[0].route == PageRoute.NATIVE_FAST
    assert all(page.route == PageRoute.LAYOUT for page in prediction.pages[1:])
    assert all(page.decision_stage == "budget_guard" for page in prediction.pages[1:])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("attributes", "tables", "figures", "flags", "expected"),
    [
        (
            {"acquisition": "scan", "legibility": "clear", "layout": []},
            [],
            [],
            [],
            PageRoute.FALLBACK.value,
        ),
        (
            {"acquisition": "native", "legibility": "clear", "layout": ["form"]},
            [],
            [],
            [],
            PageRoute.LAYOUT.value,
        ),
        (
            {
                "acquisition": "native",
                "legibility": "clear",
                "layout": ["single_column"],
            },
            [],
            [],
            [],
            PageRoute.NATIVE_FAST.value,
        ),
    ],
)
def test_human_gold_is_mapped_to_minimum_safe_route(
    attributes, tables, figures, flags, expected
):
    route, reasons = _gold_oracle(
        {
            "gold": {
                "page_attributes": attributes,
                "tables": tables,
                "figures": figures,
                "quality_flags": flags,
            }
        }
    )

    assert route == expected
    assert reasons
