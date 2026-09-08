from __future__ import annotations

import pytest
from unstructured.documents.elements import ElementMetadata, Text

from src.config.index import appConfig
from src.rag.ingestion.pdf_dispatch import PDFInspection, _passes_quality_gate
from src.rag.ingestion.pdf_preflight_predictor import (
    DocumentPrediction,
    PagePrediction,
    PageRoute,
)


def test_quality_gate_rejects_missing_material_pages_but_not_known_blank_pages():
    previous_minimum = appConfig["pdf_min_quality"]
    appConfig["pdf_min_quality"] = 0.0
    try:
        elements = [
            Text(
                "Complete evidence on the first source page.",
                metadata=ElementMetadata(page_number=1),
            )
        ]
        inspection = PDFInspection(
            total_pages=3,
            navigation_pages=set(),
            structure_expectations={},
            material_pages={1, 2},
        )

        try:
            _passes_quality_gate(elements, "simulation", inspection)
        except ValueError as exc:
            assert "material source pages" not in str(exc)
            assert "pages=[2]" in str(exc)
        else:
            raise AssertionError("missing material page was accepted")
    finally:
        appConfig["pdf_min_quality"] = previous_minimum


def test_predictive_parser_rejects_uncovered_material_source_page(monkeypatch):
    import src.rag.ingestion.pdf_predictive_partitioning as predictive

    prediction = DocumentPrediction(
        backend="simulation",
        page_count=1,
        pages=(
            PagePrediction(
                page_number=1,
                route=PageRoute.FALLBACK,
                confidence=1.0,
                reasons=("requires_ocr",),
            ),
        ),
        elapsed_ms=0.0,
    )

    class _Predictor:
        def predict(self, _filename):
            return prediction

    monkeypatch.setattr(predictive, "_run_group", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        predictive,
        "inspect_material_pdf_pages",
        lambda _filename: {1},
    )

    with pytest.raises(RuntimeError, match=r"material source pages: \[1\]"):
        predictive.partition_pdf_predictive(
            "material-page.pdf",
            ["fas", "eng"],
            predictor=_Predictor(),
        )


def test_dispatch_rejects_missing_required_structure(monkeypatch):
    elements = [
        Text(
            "Complete readable evidence on the source page.",
            metadata=ElementMetadata(page_number=1),
        )
    ]
    inspection = PDFInspection(
        total_pages=1,
        navigation_pages=set(),
        structure_expectations={
            1: {
                "tables": 1,
                "images": 0,
                "table_captions": 0,
                "figure_captions": 0,
                "table_signatures": [],
            }
        },
        material_pages={1},
    )
    monkeypatch.setitem(appConfig, "pdf_min_quality", 0.0)
    monkeypatch.setitem(appConfig, "pdf_structure_gate_mode", "reject")
    monkeypatch.setitem(appConfig, "pdf_min_structure_quality", 0.75)

    with pytest.raises(ValueError, match="structure quality"):
        _passes_quality_gate(elements, "simulation", inspection)


def test_dispatch_warn_mode_keeps_best_effort_structure(monkeypatch):
    elements = [
        Text(
            "Complete readable evidence on the source page.",
            metadata=ElementMetadata(page_number=1),
        )
    ]
    inspection = PDFInspection(
        total_pages=1,
        navigation_pages=set(),
        structure_expectations={1: {"tables": 1}},
        material_pages={1},
    )
    monkeypatch.setitem(appConfig, "pdf_min_quality", 0.0)
    monkeypatch.setitem(appConfig, "pdf_structure_gate_mode", "warn")
    monkeypatch.setitem(appConfig, "pdf_min_structure_quality", 0.75)

    assert _passes_quality_gate(elements, "simulation", inspection)
