"""Validate the locked ParsIngest 40-page evaluation dataset."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.jsonl import load_jsonl_rows  # noqa: E402
from evaluation.pdf_annotation import (  # noqa: E402
    validate_annotation_row,
    validate_image_hashes,
)
from evaluation.scripts.collect_pdf_router_dataset import (  # noqa: E402
    _load_selection_manifest,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _page_keys(rows: list[dict]) -> set[tuple[str, int]]:
    return {
        (str(row["source_file"]).replace("\\", "/"), int(row["source_page_number"]))
        for row in rows
    }


def validate_dataset() -> dict:
    import fitz

    selection_path = PROJECT_ROOT / "evaluation/datasets/pars_ingest_test_v1.selection.json"
    new_selection_path = (
        PROJECT_ROOT / "evaluation/datasets/pars_ingest_test_v1_new27.selection.json"
    )
    index_path = PROJECT_ROOT / "evaluation/annotation/pars_ingest_test_v1/dataset_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))

    all_jobs = _load_selection_manifest(selection_path)
    new_jobs = _load_selection_manifest(new_selection_path)
    if len(all_jobs) != 14 or sum(len(pages) for _path, pages, _ctx in all_jobs) != 40:
        raise ValueError("Locked selection must contain exactly 14 documents / 40 pages")
    if len(new_jobs) != 5 or sum(len(pages) for _path, pages, _ctx in new_jobs) != 27:
        raise ValueError("Silver selection must contain exactly 5 documents / 27 pages")
    for path, pages, _context in all_jobs:
        if not path.is_file():
            raise FileNotFoundError(path)
        with fitz.open(path) as document:
            invalid = [page for page in pages if not 1 <= page <= len(document)]
            if invalid:
                raise ValueError(f"Out-of-range pages for {path}: {invalid}")

    human_path = PROJECT_ROOT / index["label_tiers"]["human_gold"]["path"]
    labels_path = (
        PROJECT_ROOT / index["label_tiers"]["machine_silver_page_labels"]["path"]
    )
    detailed_path = (
        PROJECT_ROOT / index["label_tiers"]["machine_silver_detailed"]["path"]
    )
    human = load_jsonl_rows(human_path)
    labels = load_jsonl_rows(labels_path)
    detailed = load_jsonl_rows(detailed_path)
    if (len(human), len(labels), len(detailed)) != (13, 27, 12):
        raise ValueError(
            f"Label tier counts changed: human={len(human)}, silver={len(labels)}, "
            f"detailed={len(detailed)}"
        )
    for row in human:
        validate_annotation_row(row, require_complete=True)
    validate_image_hashes(human, human_path.parent)
    for row in detailed:
        validate_annotation_row(row, require_complete=True)
    validate_image_hashes(detailed, detailed_path.parent)

    silver_keys = _page_keys(labels)
    detailed_keys = _page_keys(detailed)
    expected_silver = {
        (
            path.resolve().relative_to(PROJECT_ROOT).as_posix(),
            page,
        )
        for path, pages, _context in new_jobs
        for page in pages
    }
    if silver_keys != expected_silver:
        raise ValueError("Machine-silver rows do not match the locked 27-page selection")
    if not detailed_keys <= silver_keys or len(detailed_keys) != 12:
        raise ValueError("Detailed annotations must be a 12-page subset of machine silver")

    for tier in index["label_tiers"].values():
        path = PROJECT_ROOT / tier["path"]
        if _sha256(path) != tier["sha256"]:
            raise ValueError(f"Dataset index hash mismatch: {path}")

    return {
        "status": "valid",
        "documents": 14,
        "pages": 40,
        "human_gold_pages": 13,
        "machine_silver_pages": 27,
        "detailed_machine_silver_pages": 12,
    }


if __name__ == "__main__":
    print(json.dumps(validate_dataset(), ensure_ascii=False, indent=2))
