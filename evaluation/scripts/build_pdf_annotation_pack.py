"""Render selected PDF pages and build a blinded gold-annotation template."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.scripts.collect_pdf_router_dataset import (  # noqa: E402
    _file_id,
    _load_selection_manifest,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_source(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _load_pilot_rows(path: Path | None) -> dict[tuple[str, int], dict]:
    if path is None:
        return {}
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[(str(row["document_id"]), int(row["page_number"]))] = row
    return rows


def _render_page(
    pdftoppm: str,
    pdf_path: Path,
    page_number: int,
    output_stem: Path,
    dpi: int,
) -> Path:
    subprocess.run(
        [
            pdftoppm,
            "-f",
            str(page_number),
            "-l",
            str(page_number),
            "-r",
            str(dpi),
            "-png",
            "-singlefile",
            str(pdf_path),
            str(output_stem),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rendered = output_stem.with_suffix(".png")
    if not rendered.exists():
        raise RuntimeError(f"Poppler did not create expected image: {rendered}")
    return rendered


def _gold_template() -> dict:
    return {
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
    }


def build_pack(
    selection_manifest: Path,
    output_dir: Path,
    *,
    pilot_jsonl: Path | None,
    dpi: int,
) -> list[dict]:
    import fitz

    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        raise RuntimeError("pdftoppm is required to render the annotation pages")

    jobs = _load_selection_manifest(selection_manifest)
    pilot_rows = _load_pilot_rows(pilot_jsonl)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for pdf_path, page_numbers, selection_context in jobs:
        document_id = _file_id(pdf_path)
        with fitz.open(pdf_path) as document:
            for page_number in page_numbers:
                page = document[page_number - 1]
                annotation_id = f"{document_id[:16]}-p{page_number:04d}"
                image_path = _render_page(
                    pdftoppm,
                    pdf_path,
                    page_number,
                    pages_dir / annotation_id,
                    dpi,
                )
                pixmap = fitz.Pixmap(str(image_path))
                native_text = page.get_text("text", sort=True) or ""
                pilot_row = pilot_rows.get((document_id, page_number), {})
                rows.append(
                    {
                        "schema_version": 1,
                        "annotation_id": annotation_id,
                        "document_id": document_id,
                        "source_file": _relative_source(pdf_path),
                        "source_page_number": page_number,
                        "page_image": {
                            "file": image_path.relative_to(output_dir).as_posix(),
                            "sha256": _sha256(image_path),
                            "dpi": dpi,
                            "pixel_width": pixmap.width,
                            "pixel_height": pixmap.height,
                            "page_width_points": round(float(page.rect.width), 3),
                            "page_height_points": round(float(page.rect.height), 3),
                        },
                        "selection_tags": list(selection_context.get("tags") or []),
                        "selection_notes": str(selection_context.get("notes") or ""),
                        "machine_prefill_not_gold": {
                            "native_text": native_text,
                            "native_character_count": len(native_text.strip()),
                            "pilot_subgroups": pilot_row.get("subgroups", {}),
                        },
                        "gold": _gold_template(),
                        "annotation_provenance": {
                            "primary_annotator_id": "",
                            "secondary_annotator_id": "",
                            "adjudicator_id": "",
                            "started_at": "",
                            "completed_at": "",
                            "adjudication_status": "not_started",
                        },
                    }
                )

    output_path = output_dir / "annotation_template.jsonl"
    temporary = output_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output_path)

    manifest = {
        "schema_version": 1,
        "selection_manifest": _relative_source(selection_manifest),
        "pilot_jsonl": _relative_source(pilot_jsonl) if pilot_jsonl else None,
        "pages": len(rows),
        "documents": len({row["document_id"] for row in rows}),
        "render_dpi": dpi,
        "annotation_file": "annotation_template.jsonl",
        "blinding": (
            "Parser identities and outputs are intentionally omitted from the "
            "annotation view. machine_prefill_not_gold is convenience text only."
        ),
    }
    (output_dir / "pack_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a selected PDF pilot and create gold annotation rows."
    )
    parser.add_argument("--selection-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pilot-jsonl", type=Path)
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    if args.dpi < 96 or args.dpi > 400:
        parser.error("--dpi must be between 96 and 400")
    rows = build_pack(
        args.selection_manifest,
        args.output_dir,
        pilot_jsonl=args.pilot_jsonl,
        dpi=args.dpi,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "pages": len(rows),
                "documents": len({row["document_id"] for row in rows}),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
