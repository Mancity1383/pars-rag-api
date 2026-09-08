import json

import pytest
from unstructured.documents.elements import ElementMetadata, NarrativeText

from evaluation.page_router_training import build_training_matrix, train_router
from src.rag.ingestion.page_router import (
    ADAPTIVE_PARSER,
    DOCLING_PARSER,
    PageRouter,
    annotate_page_provenance,
    extract_page_features,
)

pytestmark = [pytest.mark.unit]


def _features(**overrides):
    values = {
        "primary_quality": 0.9,
        "primary_structure": 1.0,
        "native_quality": 0.95,
        "native_characters": 200,
        "native_rtl_token_ratio": 0.0,
        "scanned_page_score": 0.0,
        "multi_column_score": 0.0,
        "expected_tables": 0.0,
        "expected_images": 0.0,
    }
    values.update(overrides)
    return values


def test_hard_budget_prioritizes_mandatory_then_gain_per_cost():
    router = PageRouter(
        parser_costs={ADAPTIVE_PARSER: 1.0, DOCLING_PARSER: 4.0}
    )
    mandatory = router.make_option(
        3,
        ADAPTIVE_PARSER,
        _features(primary_quality=0.1),
        mandatory=True,
        reasons=("low_text_quality",),
    )
    high_gain = router.make_option(
        2,
        ADAPTIVE_PARSER,
        _features(primary_quality=0.35, scanned_page_score=0.9),
    )
    low_gain = router.make_option(
        1,
        ADAPTIVE_PARSER,
        _features(primary_quality=0.85),
    )

    allocation = router.allocate([low_gain, high_gain, mandatory], budget_units=2.0)

    assert [item.page_number for item in allocation.selected] == [2, 3]
    assert [item.page_number for item in allocation.skipped] == [1]
    assert allocation.spent_units == 2.0


def test_unlimited_budget_preserves_every_quality_triggered_candidate():
    router = PageRouter(minimum_gain=0.99)
    options = [
        router.make_option(page, ADAPTIVE_PARSER, _features())
        for page in (1, 2, 3)
    ]

    allocation = router.allocate(options, budget_units=None)

    assert [item.page_number for item in allocation.selected] == [1, 2, 3]
    assert not allocation.skipped


def test_page_feature_extraction_detects_scanned_image_page(tmp_path):
    fitz = pytest.importorskip("fitz")
    pillow = pytest.importorskip("PIL.Image")

    image_path = tmp_path / "scan.png"
    pillow.new("RGB", (900, 1200), "white").save(image_path)
    pdf_path = tmp_path / "scan.pdf"
    document = fitz.open()
    page = document.new_page(width=600, height=800)
    page.insert_image(page.rect, filename=str(image_path))
    document.save(pdf_path)
    document.close()

    features = extract_page_features(
        pdf_path,
        primary_pages={1: []},
        structure_expectations={1: {"tables": 0, "images": 1}},
    )[1]

    assert features["source_images"] == 1
    assert features["source_image_area_ratio"] > 0.95
    assert features["scanned_page_score"] > 0.95


def test_provenance_is_json_serializable_and_attached_to_elements():
    element = NarrativeText(
        "A healthy source paragraph.",
        metadata=ElementMetadata(page_number=4),
    )
    record = {
        "page_number": 4,
        "selected_parser": "adaptive",
        "expected_gain": 0.12,
        "attempted_parsers": ["pymupdf4llm-layout", "adaptive"],
    }

    annotate_page_provenance([element], record)

    assert element.metadata.parser_name == "adaptive"
    assert element.metadata.parser_provenance == record
    json.dumps(element.metadata.parser_provenance)


def _synthetic_training_rows(document_count=6, pages_per_document=4):
    rows = []
    for document_index in range(document_count):
        for page_index in range(pages_per_document):
            scanned = float(page_index % 3 == 0)
            structure_gap = 0.55 if page_index % 2 else 0.05
            primary_text = 0.35 if scanned else 0.88
            features = _features(
                primary_quality=primary_text,
                primary_structure=1.0 - structure_gap,
                scanned_page_score=scanned,
                expected_tables=float(structure_gap > 0.5),
                native_rtl_token_ratio=float(document_index % 2),
            )
            adaptive_utility = min(
                1.0,
                0.65 * (primary_text + 0.45 * scanned + 0.05)
                + 0.35 * (1.0 - structure_gap + 0.1),
            )
            docling_utility = min(
                1.0,
                0.65 * (primary_text + 0.12)
                + 0.35 * (1.0 - structure_gap + 0.5 * structure_gap),
            )
            rows.append(
                {
                    "document_id": f"doc-{document_index}",
                    "page_number": page_index + 1,
                    "features": features,
                    "outcomes": {
                        ADAPTIVE_PARSER: {"gold_utility": adaptive_utility},
                        DOCLING_PARSER: {"gold_utility": docling_utility},
                    },
                }
            )
    return rows


def test_training_requires_document_grouped_data():
    rows = _synthetic_training_rows(document_count=1, pages_per_document=12)
    with pytest.raises(ValueError, match="two documents"):
        build_training_matrix(rows)


def test_trained_artifact_loads_and_predicts(tmp_path):
    joblib = pytest.importorskip("joblib")
    artifact = train_router(
        _synthetic_training_rows(),
        families=("extra_trees", "hist_gradient_boosting"),
    )
    model_path = tmp_path / "router.joblib"
    joblib.dump(artifact, model_path)

    router = PageRouter(model_path)
    prediction, source = router.predict_utility(
        ADAPTIVE_PARSER,
        _features(primary_quality=0.2, scanned_page_score=1.0),
    )

    assert router.learned
    assert source == "learned"
    assert 0.0 <= prediction <= 1.0
    assert artifact["model_family"] in {
        "extra_trees",
        "hist_gradient_boosting",
    }
    assert all(metric["folds"] >= 2 for metric in artifact["cross_validation"])


def test_ensemble_enforces_upgrade_budget_and_persists_page_route(
    tmp_path,
    monkeypatch,
):
    fitz = pytest.importorskip("fitz")
    from src.rag.ingestion import (
        pdf_ensemble,
        pdf_partitioning,
        pymupdf4llm_partitioning,
    )

    pdf_path = tmp_path / "budgeted.pdf"
    document = fitz.open()
    document.new_page()
    document.new_page()
    document.save(pdf_path)
    document.close()

    broken = NarrativeText(
        "Thispagehasoneextremelylongjoinedtokenwithoutwordboundariesandneedsrepair"
        "becauseallcriticalenterpriseevidencewasmergedintoonesearchincompatible"
        "sequenceandtheparsermustrecovernormalwordandlineboundaries",
        metadata=ElementMetadata(page_number=1),
    )
    repaired = NarrativeText(
        "This page has readable repaired text with valid word boundaries.",
        metadata=ElementMetadata(page_number=1),
    )
    persian = NarrativeText(
        "این صفحه فارسی خوانا است اما فقط یک ارتقای اختیاری محسوب می شود.",
        metadata=ElementMetadata(page_number=2),
    )
    requested_pages = []

    monkeypatch.setattr(
        pymupdf4llm_partitioning,
        "partition_pdf_pymupdf4llm",
        lambda *args, **kwargs: [broken, persian],
    )

    def adaptive(*args, **kwargs):
        requested_pages.extend(kwargs.get("page_numbers") or [])
        return [repaired]

    monkeypatch.setattr(pdf_partitioning, "partition_pdf_adaptive", adaptive)
    monkeypatch.setitem(pdf_ensemble.appConfig, "pdf_router_budget_units", 1.0)
    monkeypatch.setitem(pdf_ensemble.appConfig, "pdf_router_adaptive_cost", 1.0)
    monkeypatch.setitem(pdf_ensemble.appConfig, "pdf_router_docling_cost", 6.0)
    monkeypatch.setitem(pdf_ensemble.appConfig, "pdf_structure_gate_mode", "warn")

    elements = pdf_ensemble.partition_pdf_ensemble(pdf_path, ["fas", "eng"])

    assert requested_pages == [1]
    page_one = next(item for item in elements if item.metadata.page_number == 1)
    page_two = next(item for item in elements if item.metadata.page_number == 2)
    assert page_one.text == repaired.text
    assert page_one.metadata.parser_provenance["selected_parser"] == "adaptive"
    assert page_one.metadata.parser_provenance["document_budget_units"] == 1.0
    assert page_two.metadata.parser_provenance["selected_parser"] == (
        "pymupdf4llm-layout"
    )
