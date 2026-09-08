import pytest

from evaluation.scripts.summarize_pdf_parser_pilot import summarize

pytestmark = pytest.mark.unit


def _row(document_id, page_number, primary_utility, candidate_utility):
    def outcome(utility, latency):
        return {
            "utility": utility,
            "text_quality": utility,
            "structure_quality": utility,
            "characters": 500,
            "tables": 0,
            "images": 0,
            "element_count": 2,
            "latency_ms": latency,
        }

    return {
        "document_id": document_id,
        "source_file": f"{document_id}.pdf",
        "page_number": page_number,
        "outcomes": {
            "primary": outcome(primary_utility, 10),
            "candidate": outcome(candidate_utility, 20),
        },
        "subgroups": {"scanned": page_number == 2, "table_heavy": False},
    }


def test_pilot_summary_reports_paired_direction_and_latency_ratio():
    report = summarize(
        [
            _row("doc-a", 1, 0.7, 0.9),
            _row("doc-b", 2, 0.8, 0.8),
        ],
        primary="primary",
    )

    comparison = report["paired_vs_primary"]["candidate"]
    assert report["status"] == "diagnostic_proxy_pilot_not_paper_evidence"
    assert comparison["better_pages"] == 1
    assert comparison["equal_pages"] == 1
    assert comparison["worse_pages"] == 0
    assert comparison["median_latency_ratio_to_primary"] == 2.0


def test_pilot_summary_rejects_duplicate_document_pages():
    row = _row("doc-a", 1, 0.7, 0.9)
    with pytest.raises(ValueError, match="duplicate"):
        summarize([row, row], primary="primary")
