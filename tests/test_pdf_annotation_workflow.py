import hashlib
import json

import pytest

from evaluation.pdf_annotation import (
    AnnotationValidationError,
    compare_annotation_pair,
    normalized_edit_disagreement,
    validate_annotation_row,
)
from evaluation.scripts.finalize_pdf_single_annotation import (
    finalize_single_annotation,
)
from evaluation.scripts.prepare_pdf_double_annotation import prepare_assignments
from evaluation.scripts.score_pdf_double_annotation import score_annotations

pytestmark = pytest.mark.unit


def _row(annotation_id="doc-p0001", status="complete"):
    return {
        "schema_version": 1,
        "annotation_id": annotation_id,
        "document_id": "doc",
        "source_file": "doc.pdf",
        "source_page_number": 1,
        "page_image": {"file": "pages/page.png", "sha256": "unused"},
        "selection_tags": [],
        "machine_prefill_not_gold": {"native_text": "draft"},
        "gold": {
            "status": status,
            "page_attributes": {
                "language": "mixed",
                "acquisition": "native",
                "layout": ["single_column", "mixed_rtl_ltr"],
                "legibility": "clear",
            },
            "reference_text": "سلام retrieval",
            "text_blocks": [
                {
                    "block_id": "b1",
                    "bbox": [0.1, 0.1, 0.9, 0.2],
                    "type": "heading",
                    "text": "سلام retrieval",
                }
            ],
            "tables": [],
            "figures": [],
            "reading_order": ["b1"],
            "quality_flags": [],
            "notes": "",
        },
        "annotation_provenance": {
            "annotator_id": "annotator-1",
            "completed_at": "2026-08-24T10:00:00Z",
        },
    }


def test_complete_annotation_contract_and_persian_normalized_edit():
    validate_annotation_row(_row(), require_complete=True)
    assert normalized_edit_disagreement("ي ك", "ی ک") == 0.0


def test_annotation_contract_rejects_invalid_bbox_and_reading_order():
    row = _row()
    row["gold"]["text_blocks"][0]["bbox"] = [0.8, 0.1, 0.2, 0.3]
    row["gold"]["reading_order"] = ["missing"]

    with pytest.raises(AnnotationValidationError, match="positive width"):
        validate_annotation_row(row, require_complete=True)


def test_pair_agreement_matches_regions_even_when_block_ids_differ():
    left = _row()
    right = _row()
    right["gold"]["text_blocks"][0]["block_id"] = "x9"
    right["gold"]["reading_order"] = ["x9"]

    metrics = compare_annotation_pair(left, right)

    assert metrics["text_edit_disagreement"] == 0.0
    assert metrics["block_detection_f1"] == 1.0
    assert metrics["block_type_agreement"] == 1.0
    assert metrics["reading_order_pair_agreement"] == 1.0


def test_prepare_assignments_removes_machine_prefill_and_shuffles_slots(tmp_path):
    pack = tmp_path / "pack"
    pages = pack / "pages"
    pages.mkdir(parents=True)
    image_path = pages / "page.png"
    image_path.write_bytes(b"fake-png-for-hash-contract")
    rows = [_row(f"doc-p{index:04d}", status="unannotated") for index in range(1, 5)]
    for row in rows:
        row["gold"]["reference_text"] = ""
        row["gold"]["text_blocks"] = []
        row["gold"]["reading_order"] = []
        row["annotation_provenance"] = {}
        row["page_image"]["sha256"] = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()
    template = pack / "annotation_template.jsonl"
    template.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    output = pack / "double_annotation"
    manifest = prepare_assignments(template, output, seed=42)
    annotator_a = [
        json.loads(line)
        for line in (output / "annotator_a.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    annotator_b = [
        json.loads(line)
        for line in (output / "annotator_b.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    machine_draft = json.loads(
        (output / "machine_drafts_not_gold.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )

    assert manifest["pages"] == 4
    assert all("machine_prefill_not_gold" not in row for row in annotator_a)
    assert [row["annotation_id"] for row in annotator_a] != [
        row["annotation_id"] for row in annotator_b
    ]
    assert machine_draft["machine_prefill_not_gold"]["suggested_page_attributes"]
    assert "suggested_native_structure" in machine_draft["machine_prefill_not_gold"]


def test_incomplete_pairs_are_blocked_from_agreement_scoring(tmp_path):
    left = _row(status="unannotated")
    right = _row(status="unannotated")
    for row in (left, right):
        row["gold"]["reference_text"] = ""
        row["gold"]["text_blocks"] = []
        row["gold"]["reading_order"] = []
        row["annotation_provenance"] = {}
    left_path = tmp_path / "a.jsonl"
    right_path = tmp_path / "b.jsonl"
    left_path.write_text(json.dumps(left, ensure_ascii=False) + "\n", encoding="utf-8")
    right_path.write_text(
        json.dumps(right, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    report, queue = score_annotations(left_path, right_path)

    assert report["status"] == "not_ready"
    assert report["completed_pairs"] == 0
    assert queue[0]["reasons"] == ["independent_annotation_incomplete"]


def test_prepare_refuses_to_overwrite_started_human_annotation(tmp_path):
    pack = tmp_path / "pack"
    pages = pack / "pages"
    pages.mkdir(parents=True)
    image_path = pages / "page.png"
    image_path.write_bytes(b"page-image")
    row = _row(status="unannotated")
    row["gold"]["reference_text"] = ""
    row["gold"]["text_blocks"] = []
    row["gold"]["reading_order"] = []
    row["annotation_provenance"] = {}
    row["page_image"]["sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
    template = pack / "annotation_template.jsonl"
    template.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    output = pack / "double_annotation"
    prepare_assignments(template, output, seed=1)

    annotator_a_path = output / "annotator_a.jsonl"
    annotator_a = json.loads(annotator_a_path.read_text(encoding="utf-8"))
    annotator_a["gold"]["status"] = "in_progress"
    annotator_a_path.write_text(
        json.dumps(annotator_a, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        prepare_assignments(template, output, seed=1)


def test_complete_slot_a_can_be_promoted_to_single_annotator_gold(tmp_path):
    pack = tmp_path / "pack"
    pages = pack / "pages"
    source_dir = pack / "double_annotation"
    pages.mkdir(parents=True)
    source_dir.mkdir()
    image_path = pages / "page.png"
    image_path.write_bytes(b"immutable-page-image")
    row = _row()
    row["page_image"] = {
        "file": "../pages/page.png",
        "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
    }
    row["assignment"] = {"annotator_slot": "A"}
    source = source_dir / "annotator_a.jsonl"
    source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    output = pack / "gold" / "annotator_a.gold.jsonl"

    report = finalize_single_annotation(source, output, accepted_slot="A")
    promoted = json.loads(output.read_text(encoding="utf-8"))

    assert report["status"] == "ready_for_single_annotator_evaluation"
    assert report["pages"] == 1
    assert promoted["gold_acceptance"]["independent_annotations"] == 1
    assert promoted["gold_acceptance"]["inter_annotator_agreement_available"] is False
    assert row == json.loads(source.read_text(encoding="utf-8"))


def test_single_annotator_promotion_rejects_wrong_slot(tmp_path):
    pages = tmp_path / "pages"
    source_dir = tmp_path / "double_annotation"
    pages.mkdir()
    source_dir.mkdir()
    image_path = pages / "page.png"
    image_path.write_bytes(b"page")
    row = _row()
    row["page_image"] = {
        "file": "../pages/page.png",
        "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
    }
    row["assignment"] = {"annotator_slot": "B"}
    source = source_dir / "annotator_b.jsonl"
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expected annotator slot A"):
        finalize_single_annotation(
            source,
            tmp_path / "gold" / "output.jsonl",
            accepted_slot="A",
        )
