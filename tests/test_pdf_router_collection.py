import json

import pytest

from evaluation.scripts.collect_pdf_router_dataset import (
    _load_existing_rows,
    _load_selection_manifest,
    _merge_forced_candidate_outcomes,
    _run_candidate,
    _write_rows_atomic,
)

pytestmark = pytest.mark.unit


def test_selection_manifest_loads_sorted_unique_pages(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-placeholder")
    manifest = tmp_path / "selection.json"
    manifest.write_text(
        json.dumps(
            {
                "documents": [
                    {"file": str(pdf_path), "pages": [3, 1, 3, 2]}
                ]
            }
        ),
        encoding="utf-8",
    )

    assert _load_selection_manifest(manifest) == [
        (pdf_path.resolve(), [1, 2, 3], {"tags": [], "notes": ""})
    ]


def test_atomic_checkpoint_replaces_duplicate_page_row(tmp_path):
    output = tmp_path / "pilot.jsonl"
    key = ("doc-sha", 4)
    _write_rows_atomic(
        output,
        {
            key: {
                "document_id": key[0],
                "page_number": key[1],
                "source_file": "a.pdf",
                "outcomes": {"adaptive": {"utility": 0.8}},
            }
        },
    )
    replacement = _load_existing_rows(output)
    replacement[key]["outcomes"]["adaptive"]["utility"] = 0.9
    _write_rows_atomic(output, replacement)

    rows = output.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    assert json.loads(rows[0])["outcomes"]["adaptive"]["utility"] == 0.9


def test_per_page_timing_marks_only_first_in_process_call_cold():
    from unstructured.documents.elements import ElementMetadata, NarrativeText

    def parser(pages):
        return [
            NarrativeText(
                text=f"page {page}",
                metadata=ElementMetadata(page_number=page),
            )
            for page in pages
        ]

    pages, latencies, phases, error = _run_candidate(
        [2, 5],
        parser,
        per_page_timing=True,
        warmed=False,
    )

    assert error is None
    assert set(pages) == {2, 5}
    assert set(latencies) == {2, 5}
    assert phases == {2: "cold_start_in_process", 5: "warm_in_process"}


def test_forced_rerun_replaces_only_requested_candidate_outcome():
    existing = {
        "outcomes": {
            "pymupdf4llm-layout": {"utility": 0.8},
            "adaptive": {"utility": 0.0},
            "docling": {"utility": 0.7},
        }
    }
    rerun = {
        "outcomes": {
            "pymupdf4llm-layout": {"utility": 0.9},
            "adaptive": {"utility": 1.0},
        },
        "timing_mode": "per_page",
        "ingestion_overhead": {"structure_inspection_latency_ms": 12.0},
    }

    merged = _merge_forced_candidate_outcomes(existing, rerun, ("adaptive",))

    assert merged["outcomes"]["pymupdf4llm-layout"]["utility"] == 0.8
    assert merged["outcomes"]["docling"]["utility"] == 0.7
    assert merged["outcomes"]["adaptive"]["utility"] == 1.0
    assert merged["rerun_history"][0]["candidate_parsers"] == ["adaptive"]
