import hashlib
import json

import pytest

from evaluation.pdf_annotation import AnnotationValidationError
from evaluation.pdf_annotation_server import AnnotationStore

pytestmark = pytest.mark.unit


def _assignment_row(image_sha256):
    return {
        "schema_version": 1,
        "annotation_id": "doc-p0001",
        "document_id": "doc",
        "source_file": "doc.pdf",
        "source_page_number": 1,
        "page_image": {
            "file": "../pages/page.png",
            "sha256": image_sha256,
        },
        "selection_tags": ["persian"],
        "selection_notes": "",
        "assignment": {
            "annotator_slot": "A",
            "assignment_id": "assignment-a",
            "parser_blinded": True,
            "machine_prefill_visible": False,
        },
        "gold": {
            "status": "unannotated",
            "page_attributes": {
                "language": "unknown",
                "acquisition": "unknown",
                "layout": [],
                "legibility": "unknown",
            },
            "reference_text": "",
            "text_blocks": [],
            "tables": [],
            "figures": [],
            "reading_order": [],
            "quality_flags": [],
            "notes": "",
        },
        "annotation_provenance": {
            "annotator_slot": "A",
            "annotator_id": "",
            "started_at": "",
            "completed_at": "",
            "annotation_tool": "",
            "annotation_guideline_version": "pdf-gold-v1",
        },
    }


def _store(tmp_path):
    pack = tmp_path / "pack"
    assignment_dir = pack / "double_annotation"
    pages = pack / "pages"
    assignment_dir.mkdir(parents=True)
    pages.mkdir()
    image = pages / "page.png"
    image.write_bytes(b"image-content")
    row = _assignment_row(hashlib.sha256(image.read_bytes()).hexdigest())
    path = assignment_dir / "annotator_a.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return AnnotationStore(path), path


def test_store_loads_blinded_slot_and_resolves_verified_image(tmp_path):
    store, _path = _store(tmp_path)

    assert store.slot == "A"
    assert store.list_tasks()[0]["status"] == "unannotated"
    assert store.image_path("doc-p0001").name == "page.png"
    assert store.get("doc-p0001")["page_image_url"].endswith("/image")


def test_store_saves_only_editable_fields_atomically_with_backup(tmp_path):
    store, path = _store(tmp_path)
    submitted = store.get("doc-p0001")
    submitted["gold"]["status"] = "in_progress"
    submitted["gold"]["reference_text"] = "متن در حال بررسی"
    submitted["annotation_provenance"]["annotator_id"] = "ann-a"

    result = store.save("doc-p0001", submitted)
    persisted = json.loads(path.read_text(encoding="utf-8"))

    assert persisted["gold"]["status"] == "in_progress"
    assert persisted["document_id"] == "doc"
    assert (path.parent / result["backup"]).is_file()


def test_store_rejects_immutable_mutation_and_invalid_completion(tmp_path):
    store, _path = _store(tmp_path)
    submitted = store.get("doc-p0001")
    submitted["source_page_number"] = 2
    with pytest.raises(AnnotationValidationError, match="Immutable field"):
        store.save("doc-p0001", submitted)

    submitted = store.get("doc-p0001")
    submitted["gold"]["status"] = "complete"
    submitted["annotation_provenance"]["annotator_id"] = "ann-a"
    submitted["annotation_provenance"]["completed_at"] = "2026-08-24T10:00:00Z"
    with pytest.raises(AnnotationValidationError, match="reference_text"):
        store.save("doc-p0001", submitted)


def test_store_validate_all_counts_only_valid_complete_pages(tmp_path):
    store, _path = _store(tmp_path)
    before = store.validate_all()

    submitted = store.get("doc-p0001")
    submitted["gold"].update(
        {
            "status": "complete",
            "page_attributes": {
                "language": "persian",
                "acquisition": "native",
                "layout": ["single_column"],
                "legibility": "clear",
            },
            "reference_text": "عنوان",
            "text_blocks": [
                {
                    "block_id": "b1",
                    "bbox": [0.1, 0.1, 0.9, 0.2],
                    "type": "heading",
                    "text": "عنوان",
                }
            ],
            "reading_order": ["b1"],
        }
    )
    submitted["annotation_provenance"]["annotator_id"] = "ann-a"
    submitted["annotation_provenance"]["completed_at"] = "2026-08-24T10:00:00Z"
    store.save("doc-p0001", submitted)
    after = store.validate_all()

    assert before["ready"] is False
    assert after["ready"] is True
    assert after["complete"] == 1
