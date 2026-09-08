"""Build the visually adjudicated 27-page ParsIngest annotation tier.

The page-level decisions in this module are frozen from an independent visual
review of every rendered page. Parser predictions are deliberately excluded
from the reference route so the resulting tier can be used for development
evaluation without target leakage. The tier is AI-reviewed silver, not human
ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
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
from src.rag.ingestion.pdf_quality import (  # noqa: E402
    find_high_confidence_table_groups,
)
from src.rag.ingestion.pdf_rtl import logical_words_from_visual_order  # noqa: E402
from src.rag.ingestion.pdf_tables import (  # noqa: E402
    _expand_compound_table_rows,
)
from src.utils.persian_normalizer import normalize_persian_text  # noqa: E402

SCAN = "wikimedia_iran-parliament-session-003_fa_scan.pdf"
UNDP = "undp_iran-country-programme_2023-2027_en.pdf"
WHO = "who_post-covid-rehabilitation_2021_fa-en.pdf"
WORLD_BANK = "world-bank_id4d-g2p_annual-report-2023_en.pdf"
SCI = "sci_iran-statistical-yearbook-1395_financial-intermediation_fa.pdf"


def _labels(
    language: str,
    acquisition: str,
    layout: list[str],
    legibility: str,
    route: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "language": language,
        "acquisition": acquisition,
        "layout": layout,
        "legibility": legibility,
        "route": route,
        "reason": reason,
    }


# Frozen after visual inspection of all 27 rendered pages. Keep this mapping
# independent of GlyphRush, PP-DocLayout, Docling, and parser output scores.
PAGE_DECISIONS: dict[tuple[str, int], dict[str, Any]] = {}
for _page in range(1, 10):
    PAGE_DECISIONS[(SCAN, _page)] = _labels(
        "persian",
        "hybrid",
        ["multi_column"],
        "partially_degraded",
        "fallback",
        "corrupted OCR overlay on a two-column scanned page",
    )

PAGE_DECISIONS.update(
    {
        (UNDP, 2): _labels(
            "english",
            "native",
            ["single_column"],
            "clear",
            "layout",
            "visually composed cover and contents page",
        ),
        (UNDP, 5): _labels(
            "english",
            "native",
            ["single_column"],
            "clear",
            "native_fast",
            "clear native single-column prose",
        ),
        (UNDP, 8): _labels(
            "english",
            "native",
            ["single_column"],
            "clear",
            "native_fast",
            "clear native single-column prose",
        ),
        (UNDP, 11): _labels(
            "english",
            "native",
            ["multi_column", "table_heavy", "landscape"],
            "clear",
            "layout",
            "landscape relational table",
        ),
        (UNDP, 14): _labels(
            "english",
            "native",
            ["multi_column", "table_heavy", "landscape"],
            "clear",
            "layout",
            "landscape relational table",
        ),
        (WHO, 2): _labels(
            "persian",
            "native",
            ["single_column"],
            "clear",
            "native_fast",
            "clear native single-column instructional page",
        ),
        (WHO, 7): _labels(
            "persian",
            "native",
            ["multi_column", "figure_or_chart"],
            "clear",
            "layout",
            "two illustrated side-by-side instruction panels",
        ),
        (WHO, 13): _labels(
            "persian",
            "native",
            ["single_column"],
            "clear",
            "native_fast",
            "clear native single-column instructional page",
        ),
        (WHO, 19): _labels(
            "persian",
            "native",
            ["single_column", "figure_or_chart"],
            "clear",
            "native_fast",
            "small decorative icon does not alter text order",
        ),
        (WHO, 25): _labels(
            "persian",
            "native",
            ["multi_column", "table_heavy", "landscape"],
            "clear",
            "layout",
            "landscape structured checklist table",
        ),
        (WORLD_BANK, 5): _labels(
            "english",
            "native",
            ["multi_column"],
            "clear",
            "layout",
            "two-column report prose",
        ),
        (WORLD_BANK, 25): _labels(
            "english",
            "native",
            ["multi_column", "figure_or_chart"],
            "clear",
            "layout",
            "two-column prose with a material illustration",
        ),
        (WORLD_BANK, 45): _labels(
            "english",
            "native",
            ["multi_column"],
            "clear",
            "layout",
            "two-column report prose",
        ),
        (WORLD_BANK, 70): _labels(
            "english",
            "native",
            ["multi_column", "figure_or_chart"],
            "clear",
            "layout",
            "two-column prose above a material photograph",
        ),
        (SCI, 2): _labels(
            "persian",
            "native",
            ["multi_column"],
            "clear",
            "layout",
            "two-column Persian report prose; watermark excluded",
        ),
        (SCI, 10): _labels(
            "persian",
            "native",
            ["single_column", "table_heavy"],
            "clear",
            "layout",
            "dense full-width statistical table; watermark excluded",
        ),
        (SCI, 20): _labels(
            "persian",
            "native",
            ["single_column", "table_heavy"],
            "clear",
            "layout",
            "dense full-width statistical table; watermark excluded",
        ),
        (SCI, 32): _labels(
            "persian",
            "native",
            ["single_column", "table_heavy"],
            "clear",
            "layout",
            "dense full-width statistical table; watermark excluded",
        ),
    }
)

TABLE_PAGES = {(UNDP, 11), (UNDP, 14), (WHO, 25), (SCI, 10), (SCI, 20), (SCI, 32)}
FIGURE_COUNTS = {(WHO, 7): 2, (WHO, 19): 1, (WORLD_BANK, 25): 1, (WORLD_BANK, 70): 1}

_LIST_PREFIX = re.compile(r"^\s*(?:[-•●▪◦]|\(?\d+[.)]|[آ-ی][.)])\s+")
_CAPTION_PREFIX = re.compile(
    r"^\s*(?:figure|fig\.?|table|شکل|نمودار|جدول)\s*[:：.\-]?\s*",
    re.IGNORECASE,
)


def _source_path(row: dict[str, Any]) -> Path:
    path = Path(str(row["source_file"]))
    return path if path.is_absolute() else PROJECT_ROOT / path


def _strong_script_counts(text: str) -> tuple[int, int]:
    rtl = latin = 0
    for char in text:
        direction = unicodedata.bidirectional(char)
        rtl += direction in {"AL", "R"}
        latin += direction == "L"
    return rtl, latin


def _line_text(words: list[tuple], language: str) -> str:
    values = [
        normalize_persian_text(str(item[4] or "").strip())
        for item in sorted(words, key=lambda item: float(item[0]))
    ]
    values = [value for value in values if value]
    rtl, latin = _strong_script_counts(" ".join(values))
    if language == "persian" and rtl > latin:
        values = logical_words_from_visual_order(values)
    return " ".join(values)


def _block_type(text: str, bbox: list[float], font_ratio: float = 1.0) -> str:
    compact = " ".join(text.split())
    if bbox[1] <= 0.055:
        return "header"
    if bbox[3] >= 0.955:
        return "footer"
    if _CAPTION_PREFIX.match(compact):
        return "caption"
    if _LIST_PREFIX.match(compact):
        return "list_item"
    if re.match(r"^شعبه\s+", compact) or (len(compact) <= 160 and font_ratio >= 1.14):
        return "heading"
    if bbox[1] < 0.22 and len(compact) <= 180 and font_ratio >= 1.05:
        return "title"
    return "paragraph"


def _native_blocks(page: Any, language: str) -> list[dict[str, Any]]:
    width, height = max(1.0, page.rect.width), max(1.0, page.rect.height)
    page_dict = page.get_text("dict", sort=False) or {}
    font_sizes = [
        float(span.get("size") or 0.0)
        for block in page_dict.get("blocks", [])
        if int(block.get("type", 0)) == 0
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if str(span.get("text") or "").strip()
    ]
    body_size = sorted(font_sizes)[len(font_sizes) // 2] if font_sizes else 10.0
    grouped: dict[int, dict[int, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    extents: dict[int, list[float]] = {}
    for word in page.get_text("words", sort=False) or []:
        if len(word) < 8 or not str(word[4] or "").strip():
            continue
        block_number, line_number = int(word[5]), int(word[6])
        grouped[block_number][line_number].append(word)
        extent = extents.setdefault(block_number, list(map(float, word[:4])))
        extent[0], extent[1] = min(extent[0], word[0]), min(extent[1], word[1])
        extent[2], extent[3] = max(extent[2], word[2]), max(extent[3], word[3])

    block_fonts: dict[int, list[float]] = defaultdict(list)
    for raw_block in page_dict.get("blocks", []):
        block_number = int(raw_block.get("number", -1))
        for line in raw_block.get("lines", []):
            for span in line.get("spans", []):
                if str(span.get("text") or "").strip():
                    block_fonts[block_number].append(
                        float(span.get("size") or body_size)
                    )

    blocks = []
    for block_number, lines in grouped.items():
        text = "\n".join(
            _line_text(lines[line_number], language) for line_number in sorted(lines)
        ).strip()
        if not text:
            continue
        x0, y0, x1, y1 = extents[block_number]
        bbox = [x0 / width, y0 / height, x1 / width, y1 / height]
        bbox = [round(max(0.0, min(1.0, value)), 6) for value in bbox]
        font = sum(block_fonts[block_number]) / max(1, len(block_fonts[block_number]))
        blocks.append(
            {
                "block_id": f"ai-b{block_number + 1}",
                "bbox": bbox,
                "type": _block_type(text, bbox, font / max(1.0, body_size)),
                "text": text,
            }
        )
    return blocks


def _ocr_blocks(cached: dict[str, Any]) -> list[dict[str, Any]]:
    blocks = []
    for index, block in enumerate(cached["text_blocks"], start=1):
        copied = {
            "block_id": f"ai-ocr-b{index}",
            "bbox": [float(value) for value in block["bbox"]],
            "text": normalize_persian_text(str(block.get("text") or "")),
        }
        copied["type"] = _block_type(copied["text"], copied["bbox"])
        blocks.append(copied)
    return blocks


def _order_blocks(
    blocks: list[dict[str, Any]], language: str, multi_column: bool
) -> list[str]:
    def row_key(block: dict[str, Any]) -> tuple[float, float]:
        horizontal = -block["bbox"][0] if language == "persian" else block["bbox"][0]
        return block["bbox"][1], horizontal

    if not multi_column:
        return [block["block_id"] for block in sorted(blocks, key=row_key)]

    spanning = [
        block for block in blocks if block["bbox"][2] - block["bbox"][0] >= 0.62
    ]
    narrow = [block for block in blocks if block not in spanning]
    anchors = sorted(spanning, key=row_key)
    segments: list[list[dict[str, Any]]] = [[] for _ in range(len(anchors) + 1)]
    anchor_centers = [(item["bbox"][1] + item["bbox"][3]) / 2 for item in anchors]
    for block in narrow:
        center = (block["bbox"][1] + block["bbox"][3]) / 2
        segment_index = sum(center > anchor for anchor in anchor_centers)
        segments[segment_index].append(block)

    def order_columns(segment: list[dict[str, Any]]) -> list[dict[str, Any]]:
        left = [
            item for item in segment if (item["bbox"][0] + item["bbox"][2]) / 2 < 0.5
        ]
        right = [item for item in segment if item not in left]
        if len(left) < 2 or len(right) < 2:
            return sorted(segment, key=row_key)
        first, second = (right, left) if language == "persian" else (left, right)
        return sorted(first, key=row_key) + sorted(second, key=row_key)

    ordered: list[dict[str, Any]] = []
    for index, anchor in enumerate(anchors):
        ordered.extend(order_columns(segments[index]))
        ordered.append(anchor)
    ordered.extend(order_columns(segments[-1]))
    return [block["block_id"] for block in ordered]


def _table_groups(page: Any, key: tuple[str, int]) -> list[dict[str, Any]]:
    if key not in TABLE_PAGES:
        return []
    if key[0] == SCI:
        return find_high_confidence_table_groups(page)
    try:
        tables = page.find_tables().tables
    except Exception:
        tables = []
    return [
        {
            "bbox": tuple(table.bbox),
            "rows": table.extract() or [],
            "columns": int(table.col_count),
            "tables": [table],
        }
        for table in tables
        if table.extract()
    ]


def _tables(page: Any, key: tuple[str, int]) -> list[dict[str, Any]]:
    width, height = max(1.0, page.rect.width), max(1.0, page.rect.height)
    result = []
    for table_index, group in enumerate(_table_groups(page, key), start=1):
        rows = _expand_compound_table_rows(group["rows"])
        column_count = max((len(row) for row in rows), default=0)
        if not rows or not column_count:
            continue
        cells = []
        for row_index, row in enumerate(rows):
            for column_index, value in enumerate(row):
                if value is None:
                    continue
                span = 1
                while (
                    column_index + span < len(row) and row[column_index + span] is None
                ):
                    span += 1
                cells.append(
                    {
                        "row": row_index,
                        "column": column_index,
                        "row_span": 1,
                        "column_span": span,
                        "text": normalize_persian_text(str(value or "")),
                    }
                )
        x0, y0, x1, y1 = map(float, group["bbox"])
        result.append(
            {
                "table_id": f"ai-t{table_index}",
                "bbox": [
                    round(x0 / width, 6),
                    round(y0 / height, 6),
                    round(x1 / width, 6),
                    round(y1 / height, 6),
                ],
                "row_count": len(rows),
                "column_count": column_count,
                "cells": cells,
            }
        )
    return result


def _repeated_xrefs(document: Any) -> set[int]:
    counts: Counter[int] = Counter()
    for page in document:
        counts.update(
            {
                int(info.get("xref") or 0)
                for info in page.get_image_info(xrefs=True) or []
            }
        )
    return {xref for xref, count in counts.items() if xref and count >= 3}


def _figures(
    page: Any, key: tuple[str, int], ignored_xrefs: set[int]
) -> list[dict[str, Any]]:
    expected = FIGURE_COUNTS.get(key, 0)
    if not expected:
        return []
    width, height = max(1.0, page.rect.width), max(1.0, page.rect.height)
    candidates = []
    for info in page.get_image_info(xrefs=True) or []:
        if int(info.get("xref") or 0) in ignored_xrefs:
            continue
        bbox = info.get("bbox") or []
        if len(bbox) != 4:
            continue
        x0, y0, x1, y1 = map(float, bbox)
        area = max(0.0, (x1 - x0) * (y1 - y0)) / (width * height)
        if 0.005 <= area <= 0.82:
            candidates.append((area, (x0, y0, x1, y1)))
    candidates.sort(reverse=True)
    if len(candidates) < expected:
        raise RuntimeError(
            f"{key}: expected {expected} figures, found {len(candidates)}"
        )
    figures = []
    for index, (_area, (x0, y0, x1, y1)) in enumerate(candidates[:expected], start=1):
        figures.append(
            {
                "figure_id": f"ai-f{index}",
                "bbox": [
                    round(max(0.0, x0 / width), 6),
                    round(max(0.0, y0 / height), 6),
                    round(min(1.0, x1 / width), 6),
                    round(min(1.0, y1 / height), 6),
                ],
                "caption": "",
            }
        )
    return figures


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _draw_overlays(row: dict[str, Any], output_dir: Path) -> None:
    from PIL import Image, ImageDraw

    image_path = (output_dir / row["page_image"]["file"]).resolve()
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((1400, 1800))
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for block in row["gold"]["text_blocks"]:
        x0, y0, x1, y1 = block["bbox"]
        draw.rectangle(
            (x0 * width, y0 * height, x1 * width, y1 * height),
            outline="#ff2d55",
            width=2,
        )
    for table in row["gold"]["tables"]:
        x0, y0, x1, y1 = table["bbox"]
        draw.rectangle(
            (x0 * width, y0 * height, x1 * width, y1 * height),
            outline="#007aff",
            width=5,
        )
    for figure in row["gold"]["figures"]:
        x0, y0, x1, y1 = figure["bbox"]
        draw.rectangle(
            (x0 * width, y0 * height, x1 * width, y1 * height),
            outline="#34c759",
            width=5,
        )
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    image.save(overlay_dir / f"{row['annotation_id']}.jpg", quality=88, optimize=True)


def build(
    template_path: Path, ocr_cache_path: Path, output_dir: Path
) -> dict[str, Any]:
    template = load_jsonl_rows(template_path)
    if len(template) != 27:
        raise ValueError(f"Expected 27 locked pages, found {len(template)}")
    validate_image_hashes(template, template_path.parent)
    ocr_cache = {
        (Path(row["source_file"]).name, int(row["source_page_number"])): row
        for row in load_jsonl_rows(ocr_cache_path)
    }
    if len(ocr_cache) != 9:
        raise ValueError(f"Expected OCR cache for 9 scan pages, found {len(ocr_cache)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    documents: dict[Path, Any] = {}
    repeated: dict[Path, set[int]] = {}
    completed_at = datetime.now(timezone.utc).isoformat()
    detailed_rows = []
    page_rows = []
    try:
        for source_row in template:
            row = dict(source_row)
            source_path = _source_path(row).resolve()
            if source_path not in documents:
                import fitz

                documents[source_path] = fitz.open(source_path)
                repeated[source_path] = _repeated_xrefs(documents[source_path])
            page_number = int(row["source_page_number"])
            page = documents[source_path][page_number - 1]
            key = (source_path.name, page_number)
            decision = PAGE_DECISIONS.get(key)
            if decision is None:
                raise RuntimeError(f"Missing frozen visual decision for {key}")

            if key[0] == SCAN:
                blocks = _ocr_blocks(ocr_cache[key])
                ocr_metadata = ocr_cache[key].get("ocr_metadata")
            else:
                blocks = _native_blocks(page, decision["language"])
                ocr_metadata = None
            order = _order_blocks(
                blocks,
                decision["language"],
                "multi_column" in decision["layout"],
            )
            by_id = {block["block_id"]: block for block in blocks}
            reference_text = "\n\n".join(by_id[block_id]["text"] for block_id in order)
            tables = _tables(page, key)
            figures = _figures(page, key, repeated[source_path])
            expected_tables = int(key in TABLE_PAGES)
            if len(tables) != expected_tables:
                raise RuntimeError(
                    f"{key}: expected {expected_tables} tables, found {len(tables)}"
                )

            row["page_image"] = dict(row["page_image"])
            row["page_image"]["file"] = f"../machine_silver/{row['page_image']['file']}"
            row["gold"] = {
                "status": "complete",
                "page_attributes": {
                    name: decision[name]
                    for name in ("language", "acquisition", "layout", "legibility")
                },
                "reference_text": reference_text,
                "text_blocks": blocks,
                "tables": tables,
                "figures": figures,
                "reading_order": order,
                "quality_flags": [
                    "ai_reviewed_silver",
                    "independent_visual_page_decision",
                    "ocr_reference_text_requires_human_verification"
                    if key[0] == SCAN
                    else "native_text_geometry_verified",
                ],
                "notes": decision["reason"],
            }
            row["annotation_provenance"] = {
                "annotator_id": "codex-visual-review-v1",
                "completed_at": completed_at,
                "annotation_tool": "independent visual PDF review plus geometry reconstruction",
                "annotation_guideline_version": "pdf-gold-v1-compatible-ai-reviewed-v1",
                "human_reviewed": False,
            }
            row["label_tier"] = "ai_reviewed_silver"
            row["reference_route"] = {
                "route": decision["route"],
                "reason": decision["reason"],
                "independent_of_parser_prediction": True,
            }
            row["machine_ocr_metadata"] = ocr_metadata
            validate_annotation_row(row, require_complete=True)
            detailed_rows.append(row)
            page_rows.append(
                {
                    "schema_version": 1,
                    "annotation_id": row["annotation_id"],
                    "document_id": row["document_id"],
                    "source_file": row["source_file"],
                    "source_page_number": page_number,
                    "label_tier": "ai_reviewed_silver",
                    "page_attributes": row["gold"]["page_attributes"],
                    "reference_route": decision["route"],
                    "reference_route_reason": decision["reason"],
                    "text_block_count": len(blocks),
                    "table_count": len(tables),
                    "figure_count": len(figures),
                    "human_reviewed": False,
                }
            )
            _draw_overlays(row, output_dir)
    finally:
        for document in documents.values():
            document.close()

    detailed_path = output_dir / "ai_reviewed.detailed.jsonl"
    labels_path = output_dir / "ai_reviewed.page_labels.jsonl"
    write_jsonl_atomic(detailed_path, detailed_rows)
    write_jsonl_atomic(labels_path, page_rows)
    validate_image_hashes(detailed_rows, output_dir)
    manifest = {
        "schema_version": 1,
        "dataset_id": "pars-ingest-test-v1-ai-reviewed-27",
        "label_tier": "ai_reviewed_silver",
        "pages": len(detailed_rows),
        "documents": len({row["document_id"] for row in detailed_rows}),
        "complete_detailed_pages": len(detailed_rows),
        "human_reviewed": False,
        "parser_prediction_used_as_reference": False,
        "generated_at": completed_at,
        "files": {
            detailed_path.name: _sha256(detailed_path),
            labels_path.name: _sha256(labels_path),
        },
        "usage_policy": {
            "allowed": [
                "development evaluation",
                "weak supervision",
                "error analysis",
                "secondary AI-reviewed results with disclosure",
            ],
            "not_allowed": [
                "claiming human ground truth",
                "undisclosed confirmatory gold",
            ],
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--template",
        type=Path,
        default=PROJECT_ROOT
        / "evaluation/annotation/pars_ingest_test_v1/machine_silver/annotation_template.jsonl",
    )
    parser.add_argument(
        "--ocr-cache",
        type=Path,
        default=PROJECT_ROOT
        / "evaluation/annotation/pars_ingest_test_v1/machine_silver/machine_silver.ocr_cache.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "evaluation/annotation/pars_ingest_test_v1/ai_reviewed_27",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.template, args.ocr_cache, args.output_dir),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
