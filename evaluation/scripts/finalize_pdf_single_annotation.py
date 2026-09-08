"""Promote one complete human PDF annotation file to canonical evaluation gold.

This workflow intentionally does not fabricate inter-annotator agreement or
adjudication.  It records that one human annotation was explicitly accepted
for project evaluation, validates every row and image hash, and preserves the
original assignment unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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


def finalize_single_annotation(
    source: Path,
    output: Path,
    *,
    accepted_slot: str = "A",
    accepted_at: str | None = None,
) -> dict[str, Any]:
    rows = load_jsonl_rows(
        source,
        unique_key="annotation_id",
        require_rows=True,
    )
    for row in rows:
        validate_annotation_row(row, require_complete=True)
        slot = str((row.get("assignment") or {}).get("annotator_slot") or "")
        if slot.casefold() != accepted_slot.casefold():
            raise ValueError(
                f"{row['annotation_id']}: expected annotator slot "
                f"{accepted_slot}, found {slot or '<missing>'}"
            )
    validate_image_hashes(rows, source.parent)

    if accepted_at is None and output.is_file():
        existing_rows = load_jsonl_rows(
            output,
            unique_key="annotation_id",
            require_rows=True,
        )
        existing_core = []
        for existing_row in existing_rows:
            core = dict(existing_row)
            core.pop("gold_acceptance", None)
            existing_core.append(core)
        if sorted(existing_core, key=lambda row: row["annotation_id"]) == sorted(
            rows, key=lambda row: row["annotation_id"]
        ):
            existing_times = {
                str((row.get("gold_acceptance") or {}).get("accepted_at") or "")
                for row in existing_rows
            } - {""}
            if len(existing_times) == 1:
                accepted_at = existing_times.pop()
    accepted_at = accepted_at or datetime.now(timezone.utc).isoformat()
    canonical_rows: list[dict[str, Any]] = []
    for source_row in rows:
        row = json.loads(json.dumps(source_row, ensure_ascii=False))
        row["gold_acceptance"] = {
            "policy": "single_human_annotation_user_accepted",
            "accepted_annotator_slot": accepted_slot.upper(),
            "accepted_at": accepted_at,
            "independent_annotations": 1,
            "inter_annotator_agreement_available": False,
            "adjudicated": False,
            "allowed_use": "project_evaluation_and_development",
        }
        canonical_rows.append(row)
    canonical_rows.sort(
        key=lambda row: (
            str(row.get("source_file") or "").casefold(),
            int(row["source_page_number"]),
        )
    )
    write_jsonl_atomic(output, canonical_rows)

    total_characters = sum(
        len(str((row.get("gold") or {}).get("reference_text") or ""))
        for row in canonical_rows
    )
    report = {
        "schema_version": 1,
        "status": "ready_for_single_annotator_evaluation",
        "acceptance_policy": "single_human_annotation_user_accepted",
        "accepted_slot": accepted_slot.upper(),
        "accepted_at": accepted_at,
        "source": {
            "path": str(source.resolve()),
            "sha256": _sha256(source),
        },
        "gold": {
            "path": str(output.resolve()),
            "sha256": _sha256(output),
        },
        "pages": len(canonical_rows),
        "documents": len({row["document_id"] for row in canonical_rows}),
        "reference_characters": total_characters,
        "text_blocks": sum(
            len((row.get("gold") or {}).get("text_blocks") or [])
            for row in canonical_rows
        ),
        "tables": sum(
            len((row.get("gold") or {}).get("tables") or [])
            for row in canonical_rows
        ),
        "figures": sum(
            len((row.get("gold") or {}).get("figures") or [])
            for row in canonical_rows
        ),
        "validation": {
            "complete_schema_rows": len(canonical_rows),
            "image_hashes_verified": len(canonical_rows),
            "failures": 0,
        },
        "limitations": [
            "No inter-annotator agreement estimate is available.",
            "No adjudication was performed because one annotation was explicitly accepted.",
            "The 13-page purposive pilot is suitable for development diagnostics, not statistical paper claims.",
        ],
    }
    return report


def _markdown(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# PDF single-annotator gold readiness",
            "",
            f"Status: **{report['status']}**",
            "",
            f"- Accepted slot: {report['accepted_slot']}",
            f"- Pages: {report['pages']}",
            f"- Documents: {report['documents']}",
            f"- Reference characters: {report['reference_characters']}",
            f"- Text blocks: {report['text_blocks']}",
            f"- Tables: {report['tables']}",
            f"- Figures: {report['figures']}",
            f"- Gold SHA-256: `{report['gold']['sha256']}`",
            "",
            "All rows passed the complete annotation schema and immutable page-image hash checks.",
            "",
            "## Evidence boundary",
            "",
            *[f"- {item}" for item in report["limitations"]],
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report-json", required=True, type=Path)
    parser.add_argument("--report-markdown", required=True, type=Path)
    parser.add_argument("--accepted-slot", default="A")
    parser.add_argument("--accepted-at", default=None)
    args = parser.parse_args()
    report = finalize_single_annotation(
        args.source,
        args.output,
        accepted_slot=args.accepted_slot,
        accepted_at=args.accepted_at,
    )
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.report_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.report_markdown.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
