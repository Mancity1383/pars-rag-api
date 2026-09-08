from __future__ import annotations

import csv
import xml.etree.ElementTree as ET

import pytest

from evaluation.reporting import write_csv, write_manifest, write_markdown, write_svg

pytestmark = [pytest.mark.eval, pytest.mark.unit]


def test_csv_report_preserves_columns_unicode_and_missing_values(tmp_path):
    path = write_csv(
        [
            {"id": "fa-1", "question": "فشار چیست؟", "score": 1.0},
            {"id": "en-1", "question": "Which port?", "optional": None},
        ],
        tmp_path / "nested" / "results.csv",
    )

    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["question"] == "فشار چیست؟"
    assert rows[0]["score"] == "1.0"
    assert rows[1]["optional"] == ""


def test_markdown_report_contains_aggregate_and_per_record_values(tmp_path):
    path = write_markdown(
        {"context_recall": 0.75, "faithfulness": 1.0},
        [
            {
                "id": "record-1",
                "question_type": "factoid",
                "lexical_grounding": 0.5,
                "semantic_grounding": None,
                "faithfulness": 1.0,
                "context_precision": 0.75,
                "noise_robustness": None,
            }
        ],
        tmp_path / "report.md",
    )
    content = path.read_text(encoding="utf-8")

    assert "Evaluated records: **1**" in content
    assert "| `context_recall` | 0.7500 |" in content
    assert "| record-1 | factoid | 0.5000 |  | 1.0000 | 0.7500 |  |" in content


def test_svg_report_is_valid_xml_and_clamps_to_supported_metrics(tmp_path):
    path = write_svg(
        {"faithfulness": 0.5, "context_recall": 1.0, "latency_ms": 120.0},
        tmp_path / "summary.svg",
    )
    content = path.read_text(encoding="utf-8")
    root = ET.fromstring(content)

    assert root.tag.endswith("svg")
    assert "faithfulness" in content
    assert "context_recall" in content
    assert "latency_ms" not in content
    assert 'width="240"' in content


def test_manifest_and_markdown_capture_release_provenance(tmp_path):
    manifest = {
        "timestamp_utc": "2026-08-20T00:00:00+00:00",
        "dataset_sha256": "abc123",
        "git_commit": "deadbeef",
        "python_version": "3.12.5",
        "gate": {"passed": False, "failures": ["faithfulness=0.7 < 0.85"]},
    }
    manifest_path = write_manifest(manifest, tmp_path / "manifest.json")
    report_path = write_markdown(
        {"faithfulness": 0.7},
        [],
        tmp_path / "report.md",
        manifest=manifest,
    )

    assert '"dataset_sha256": "abc123"' in manifest_path.read_text(encoding="utf-8")
    report = report_path.read_text(encoding="utf-8")
    assert "Gate result: **FAIL**" in report
    assert "faithfulness=0.7 < 0.85" in report
