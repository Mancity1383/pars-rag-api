"""Create independent, parser-blinded PDF annotation assignments."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.jsonl import load_jsonl_rows, write_jsonl_atomic  # noqa: E402
from evaluation.pdf_annotation import (  # noqa: E402
    validate_annotation_row,
    validate_image_hashes,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _refuse_started_assignment_overwrite(output_dir: Path) -> None:
    for slot in ("a", "b"):
        path = output_dir / f"annotator_{slot}.jsonl"
        if not path.exists():
            continue
        rows = load_jsonl_rows(path)
        started = any(
            (row.get("gold") or {}).get("status") != "unannotated"
            or bool((row.get("annotation_provenance") or {}).get("annotator_id"))
            for row in rows
        )
        if started:
            raise RuntimeError(
                f"Refusing to overwrite started human annotation file: {path}. "
                "Move/archive the existing assignment before regenerating."
            )


def _suggest_attributes(row: dict) -> dict:
    tags = {str(value).casefold() for value in row.get("selection_tags") or []}
    subgroups = (row.get("machine_prefill_not_gold") or {}).get("pilot_subgroups", {})
    if any("mixed" in value for value in tags):
        language = "mixed"
    elif any("persian" in value or "rtl" in value for value in tags):
        language = "persian"
    elif "english" in tags:
        language = "english"
    else:
        language = "unknown"
    acquisition = "scan" if any("scan" in value for value in tags) else "unknown"
    layout = []
    mappings = {
        "multi_column": ("multi-column", "two-column"),
        "table_heavy": ("table-heavy", "table"),
        "form": ("form", "complex-form"),
        "figure_or_chart": ("chart",),
        "mixed_rtl_ltr": ("mixed-strong", "rtl-ltr-switching"),
        "landscape": ("landscape",),
    }
    for flag, tag_fragments in mappings.items():
        if any(fragment in value for value in tags for fragment in tag_fragments):
            layout.append(flag)
    if subgroups.get("rotated"):
        layout.append("rotated_or_skewed")
    return {
        "language": language,
        "acquisition": acquisition,
        "layout": sorted(set(layout)),
        "legibility": "unknown",
        "status": "machine_suggestion_requires_human_confirmation",
    }


def _suggest_native_structure(row: dict) -> dict:
    """Create a source-native draft kept outside both blinded assignments."""
    try:
        import fitz

        source_path = Path(str(row.get("source_file") or ""))
        if not source_path.is_absolute():
            source_path = PROJECT_ROOT / source_path
        with fitz.open(source_path) as document:
            page = document[int(row["source_page_number"]) - 1]
            width = max(1.0, float(page.rect.width))
            height = max(1.0, float(page.rect.height))
            blocks = []
            for index, block in enumerate(
                page.get_text("blocks", sort=True) or [], start=1
            ):
                if len(block) > 6 and int(block[6]) != 0:
                    continue
                text = str(block[4] or "").strip()
                if not text:
                    continue
                blocks.append(
                    {
                        "block_id": f"machine-b{index}",
                        "bbox": [
                            round(max(0.0, float(block[0]) / width), 6),
                            round(max(0.0, float(block[1]) / height), 6),
                            round(min(1.0, float(block[2]) / width), 6),
                            round(min(1.0, float(block[3]) / height), 6),
                        ],
                        "type": "paragraph",
                        "text": text,
                    }
                )
            suggested_tables = []
            try:
                detected_tables = page.find_tables().tables
            except Exception:
                detected_tables = []
            for table_index, table in enumerate(detected_tables, start=1):
                matrix = table.extract() or []
                cells = [
                    {
                        "row": row_index,
                        "column": column_index,
                        "row_span": 1,
                        "column_span": 1,
                        "text": str(value or ""),
                    }
                    for row_index, matrix_row in enumerate(matrix)
                    for column_index, value in enumerate(matrix_row)
                ]
                x0, y0, x1, y1 = table.bbox
                suggested_tables.append(
                    {
                        "table_id": f"machine-t{table_index}",
                        "bbox": [
                            round(float(x0) / width, 6),
                            round(float(y0) / height, 6),
                            round(float(x1) / width, 6),
                            round(float(y1) / height, 6),
                        ],
                        "row_count": int(table.row_count),
                        "column_count": int(table.col_count),
                        "cells": cells,
                    }
                )
            return {
                "text_blocks": blocks,
                "reading_order": [block["block_id"] for block in blocks],
                "tables": suggested_tables,
                "source": "native_pdf_layer_not_gold",
            }
    except Exception as exc:
        return {
            "text_blocks": [],
            "reading_order": [],
            "tables": [],
            "source": "native_pdf_layer_not_gold",
            "error": str(exc),
        }


def _assignment_row(
    source: dict,
    *,
    slot: str,
    output_dir: Path,
    template_dir: Path,
) -> dict:
    row = copy.deepcopy(source)
    row.pop("machine_prefill_not_gold", None)
    original_image = template_dir / row["page_image"]["file"]
    row["page_image"]["file"] = Path(
        os.path.relpath(original_image.resolve(), output_dir.resolve())
    ).as_posix()
    row["assignment"] = {
        "annotator_slot": slot,
        "assignment_id": hashlib.sha256(
            f"{row['annotation_id']}:{slot}".encode("utf-8")
        ).hexdigest()[:20],
        "parser_blinded": True,
        "machine_prefill_visible": False,
    }
    row["annotation_provenance"] = {
        "annotator_slot": slot,
        "annotator_id": "",
        "started_at": "",
        "completed_at": "",
        "annotation_tool": "",
        "annotation_guideline_version": "pdf-gold-v1",
    }
    return row


def prepare_assignments(
    template_path: Path,
    output_dir: Path,
    *,
    seed: int,
) -> dict:
    rows = load_jsonl_rows(template_path)
    if not rows:
        raise ValueError("Annotation template has no rows")
    if len({row.get("annotation_id") for row in rows}) != len(rows):
        raise ValueError("Annotation template contains duplicate annotation IDs")
    for row in rows:
        validate_annotation_row(row)
    validate_image_hashes(rows, template_path.parent)

    output_dir.mkdir(parents=True, exist_ok=True)
    _refuse_started_assignment_overwrite(output_dir)
    assignment_paths = {}
    assignment_rows = {}
    for slot in ("A", "B"):
        slot_rows = [
            _assignment_row(
                row,
                slot=slot,
                output_dir=output_dir,
                template_dir=template_path.parent,
            )
            for row in rows
        ]
        random.Random(f"{seed}:{slot}").shuffle(slot_rows)
        path = output_dir / f"annotator_{slot.casefold()}.jsonl"
        write_jsonl_atomic(path, slot_rows)
        assignment_paths[slot] = path
        assignment_rows[slot] = slot_rows

    machine_drafts = []
    for source in rows:
        draft = copy.deepcopy(source)
        prefill = draft.setdefault("machine_prefill_not_gold", {})
        prefill["suggested_page_attributes"] = _suggest_attributes(draft)
        prefill["suggested_native_structure"] = _suggest_native_structure(draft)
        prefill["draft_status"] = "not_gold_do_not_score"
        machine_drafts.append(draft)
    machine_draft_path = output_dir / "machine_drafts_not_gold.jsonl"
    write_jsonl_atomic(machine_draft_path, machine_drafts)

    adjudication_rows = [
        {
            "annotation_id": row["annotation_id"],
            "source_page_number": row["source_page_number"],
            "page_image": row["page_image"],
            "annotator_a_assignment_id": next(
                item["assignment"]["assignment_id"]
                for item in assignment_rows["A"]
                if item["annotation_id"] == row["annotation_id"]
            ),
            "annotator_b_assignment_id": next(
                item["assignment"]["assignment_id"]
                for item in assignment_rows["B"]
                if item["annotation_id"] == row["annotation_id"]
            ),
            "status": "waiting_for_independent_annotations",
            "reasons": [],
            "adjudicator_id": "",
            "decision_notes": "",
            "resolved_gold": None,
        }
        for row in rows
    ]
    adjudication_path = output_dir / "adjudication_template.jsonl"
    write_jsonl_atomic(adjudication_path, adjudication_rows)

    manifest = {
        "schema_version": 1,
        "guideline_version": "pdf-gold-v1",
        "source_template": str(template_path.resolve()),
        "pages": len(rows),
        "documents": len({row["document_id"] for row in rows}),
        "randomization_seed": seed,
        "independence_contract": (
            "Annotators A and B receive parser-blinded tasks in independently "
            "shuffled order. Machine drafts are stored separately and must not "
            "be opened before both annotations are complete."
        ),
        "files": {
            "annotator_a": {
                "path": assignment_paths["A"].name,
                "sha256": _sha256(assignment_paths["A"]),
            },
            "annotator_b": {
                "path": assignment_paths["B"].name,
                "sha256": _sha256(assignment_paths["B"]),
            },
            "machine_drafts_not_gold": {
                "path": machine_draft_path.name,
                "sha256": _sha256(machine_draft_path),
            },
            "adjudication_template": {
                "path": adjudication_path.name,
                "sha256": _sha256(adjudication_path),
            },
        },
    }
    manifest_path = output_dir / "assignment_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create blinded A/B PDF annotation assignments."
    )
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260824)
    args = parser.parse_args()
    manifest = prepare_assignments(args.template, args.output_dir, seed=args.seed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
