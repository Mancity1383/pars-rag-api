"""Build auditable machine-silver page labels and detailed PDF annotations.

The output is intentionally kept separate from human gold.  Route labels come
from the configured cheap-first cascade, while structure is reconstructed from
the PDF text geometry and PyMuPDF table/image detectors.  This is useful for
development and triage, but must not be reported as human ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict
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
from src.rag.ingestion.pdf_ocr import _sort_ocr_lines_reading_order  # noqa: E402
from src.rag.ingestion.pdf_predictive_partitioning import (  # noqa: E402
    _configured_predictor,
)
from src.rag.ingestion.pdf_rtl import (  # noqa: E402
    logical_words_from_visual_order,
)
from src.utils.persian_normalizer import normalize_persian_text  # noqa: E402

_LIST_PREFIX = re.compile(r"^\s*(?:[-•●▪◦]|\(?\d+[.)]|[آ-ی][.)])\s+")
_CAPTION_PREFIX = re.compile(
    r"^\s*(?:figure|fig\.?|table|شکل|نمودار|جدول)\s*[:：.\-]?\s*",
    re.IGNORECASE,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_path(row: dict[str, Any]) -> Path:
    path = Path(str(row["source_file"]))
    return path if path.is_absolute() else PROJECT_ROOT / path


def _relative_project_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _strong_script_counts(text: str) -> tuple[int, int]:
    rtl = 0
    latin = 0
    for char in text:
        direction = unicodedata.bidirectional(char)
        if direction in {"AL", "R"}:
            rtl += 1
        elif direction == "L":
            latin += 1
    return rtl, latin


def _language(text: str, tags: list[str]) -> str:
    rtl, latin = _strong_script_counts(text)
    if rtl >= 12 and latin >= 12 and min(rtl, latin) / max(rtl, latin) >= 0.08:
        return "mixed"
    if rtl >= max(6, latin * 1.5):
        return "persian"
    if latin >= max(6, rtl * 1.5):
        return "english"
    normalized_tags = " ".join(tags).casefold()
    if "persian" in normalized_tags or "rtl" in normalized_tags:
        return "persian"
    if "english" in normalized_tags:
        return "english"
    return "other"


def _line_text(words: list[tuple], language: str) -> str:
    spatial = sorted(words, key=lambda item: float(item[0]))
    values = [normalize_persian_text(str(item[4] or "").strip()) for item in spatial]
    values = [value for value in values if value]
    rtl, latin = _strong_script_counts(" ".join(values))
    if language in {"persian", "mixed"} and rtl > latin:
        values = logical_words_from_visual_order(values)
    return " ".join(values)


def _block_font_statistics(page: Any) -> tuple[dict[int, float], float]:
    sizes: dict[int, list[float]] = defaultdict(list)
    weighted: list[tuple[float, int]] = []
    for raw_block in (page.get_text("dict", sort=False) or {}).get("blocks", []):
        if int(raw_block.get("type", 0)) != 0:
            continue
        block_number = int(raw_block.get("number", len(sizes)))
        for line in raw_block.get("lines", []):
            for span in line.get("spans", []):
                text = str(span.get("text") or "").strip()
                if not text:
                    continue
                size = float(span.get("size") or 0.0)
                sizes[block_number].extend([size] * max(1, min(100, len(text))))
                weighted.append((size, max(1, min(100, len(text)))))
    per_block = {
        block: sum(values) / max(1, len(values)) for block, values in sizes.items()
    }
    total_weight = sum(weight for _size, weight in weighted)
    body = (
        sum(size * weight for size, weight in weighted) / total_weight
        if total_weight
        else 10.0
    )
    return per_block, body


def _block_type(
    text: str,
    bbox: list[float],
    font_size: float,
    body_size: float,
) -> str:
    compact = " ".join(text.split())
    if bbox[1] <= 0.055:
        return "header"
    if bbox[3] >= 0.955:
        return "footer"
    if _CAPTION_PREFIX.match(compact):
        return "caption"
    if _LIST_PREFIX.match(compact):
        return "list_item"
    if len(compact) <= 180 and font_size >= max(11.0, body_size * 1.14):
        return "heading"
    if len(compact) <= 90 and not compact.endswith((".", "؟", "!", ":", ";")):
        if font_size >= body_size * 1.05:
            return "heading"
    return "paragraph"


def _text_blocks(page: Any, language: str) -> list[dict[str, Any]]:
    width = max(1.0, float(page.rect.width))
    height = max(1.0, float(page.rect.height))
    grouped: dict[int, dict[int, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    extents: dict[int, list[float]] = {}
    for word in page.get_text("words", sort=False) or []:
        if len(word) < 8 or not str(word[4] or "").strip():
            continue
        block_number = int(word[5])
        line_number = int(word[6])
        grouped[block_number][line_number].append(word)
        current = extents.setdefault(
            block_number,
            [float(word[0]), float(word[1]), float(word[2]), float(word[3])],
        )
        current[0] = min(current[0], float(word[0]))
        current[1] = min(current[1], float(word[1]))
        current[2] = max(current[2], float(word[2]))
        current[3] = max(current[3], float(word[3]))

    font_sizes, body_size = _block_font_statistics(page)
    blocks = []
    for block_number, lines in grouped.items():
        text = "\n".join(
            _line_text(lines[line_number], language) for line_number in sorted(lines)
        ).strip()
        if not text:
            continue
        x0, y0, x1, y1 = extents[block_number]
        bbox = [
            round(max(0.0, min(1.0, x0 / width)), 6),
            round(max(0.0, min(1.0, y0 / height)), 6),
            round(max(0.0, min(1.0, x1 / width)), 6),
            round(max(0.0, min(1.0, y1 / height)), 6),
        ]
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        blocks.append(
            {
                "block_id": f"silver-b{block_number + 1}",
                "bbox": bbox,
                "type": _block_type(
                    text,
                    bbox,
                    font_sizes.get(block_number, body_size),
                    body_size,
                ),
                "text": text,
            }
        )
    return blocks


def _paddle_ocr_blocks(page: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return line-level Persian OCR blocks in normalized page coordinates."""
    from src.rag.ingestion.paddleocr_local import local_paddleocr

    if not local_paddleocr.available():
        raise RuntimeError("Local PaddleOCR is unavailable for the locked scan pages")
    pixmap = page.get_pixmap(matrix=__import__("fitz").Matrix(2.0, 2.0), alpha=False)
    lines = _sort_ocr_lines_reading_order(
        local_paddleocr.recognize(pixmap.tobytes("png"))
    )
    blocks = []
    accepted_scores = []
    for item in lines:
        text = normalize_persian_text(str(item.get("text") or "").strip())
        raw_bbox = item.get("bbox") or []
        if not text or len(raw_bbox) < 4:
            continue
        if isinstance(raw_bbox[0], (list, tuple)):
            xs = [float(point[0]) for point in raw_bbox if len(point) >= 2]
            ys = [float(point[1]) for point in raw_bbox if len(point) >= 2]
            if not xs or not ys:
                continue
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        else:
            x0, y0, x1, y1 = map(float, raw_bbox[:4])
        bbox = [
            round(max(0.0, min(1.0, x0 / pixmap.width)), 6),
            round(max(0.0, min(1.0, y0 / pixmap.height)), 6),
            round(max(0.0, min(1.0, x1 / pixmap.width)), 6),
            round(max(0.0, min(1.0, y1 / pixmap.height)), 6),
        ]
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        score = float(item.get("score") or 0.0)
        accepted_scores.append(score)
        blocks.append(
            {
                "block_id": f"silver-ocr-b{len(blocks) + 1}",
                "bbox": bbox,
                "type": _block_type(text, bbox, 10.0, 10.0),
                "text": text,
            }
        )
    if not blocks:
        raise RuntimeError(f"PaddleOCR returned no usable blocks for page {page.number + 1}")
    return blocks, {
        "engine": "arabic_PP-OCRv5_mobile_rec",
        "detector": "PP-OCRv5_mobile_det",
        "line_count": len(blocks),
        "mean_confidence": round(
            sum(accepted_scores) / max(1, len(accepted_scores)), 6
        ),
    }


def _reading_order(blocks: list[dict[str, Any]], language: str, columns: bool) -> list[str]:
    if not columns:
        return [
            block["block_id"]
            for block in sorted(blocks, key=lambda item: (item["bbox"][1], item["bbox"][0]))
        ]

    spanning = [block for block in blocks if block["bbox"][2] - block["bbox"][0] >= 0.62]
    columnar = [block for block in blocks if block not in spanning]
    midpoint = 0.5
    left = [block for block in columnar if (block["bbox"][0] + block["bbox"][2]) / 2 < midpoint]
    right = [block for block in columnar if block not in left]
    top = [block for block in spanning if block["bbox"][1] < 0.18]
    bottom = [block for block in spanning if block not in top]
    first, second = (right, left) if language in {"persian", "mixed"} else (left, right)
    ordered = (
        sorted(top, key=lambda item: item["bbox"][1])
        + sorted(first, key=lambda item: item["bbox"][1])
        + sorted(second, key=lambda item: item["bbox"][1])
        + sorted(bottom, key=lambda item: item["bbox"][1])
    )
    return [block["block_id"] for block in ordered]


def _tables(page: Any) -> list[dict[str, Any]]:
    width = max(1.0, float(page.rect.width))
    height = max(1.0, float(page.rect.height))
    try:
        candidates = page.find_tables().tables
    except Exception:
        candidates = []
    result = []
    for table_index, table in enumerate(candidates, start=1):
        matrix = table.extract() or []
        if not matrix or not max((len(row) for row in matrix), default=0):
            continue
        row_count = max(int(table.row_count), len(matrix))
        column_count = max(int(table.col_count), max(len(row) for row in matrix))
        cells = []
        for row_index, row in enumerate(matrix):
            for column_index, value in enumerate(row):
                cells.append(
                    {
                        "row": row_index,
                        "column": column_index,
                        "row_span": 1,
                        "column_span": 1,
                        "text": normalize_persian_text(str(value or "")),
                    }
                )
        x0, y0, x1, y1 = map(float, table.bbox)
        result.append(
            {
                "table_id": f"silver-t{table_index}",
                "bbox": [
                    round(max(0.0, x0 / width), 6),
                    round(max(0.0, y0 / height), 6),
                    round(min(1.0, x1 / width), 6),
                    round(min(1.0, y1 / height), 6),
                ],
                "row_count": row_count,
                "column_count": column_count,
                "cells": cells,
            }
        )
    return result


def _figures(page: Any, *, acquisition: str) -> list[dict[str, Any]]:
    width = max(1.0, float(page.rect.width))
    height = max(1.0, float(page.rect.height))
    result = []
    seen: set[tuple[float, float, float, float]] = set()
    for info in page.get_image_info(xrefs=True) or []:
        raw_bbox = info.get("bbox")
        if not raw_bbox or len(raw_bbox) != 4:
            continue
        x0, y0, x1, y1 = map(float, raw_bbox)
        area = max(0.0, (x1 - x0) * (y1 - y0)) / (width * height)
        if area < 0.01 or area > 0.82 or acquisition in {"scan", "hybrid"} and area > 0.65:
            continue
        bbox = (
            round(max(0.0, x0 / width), 6),
            round(max(0.0, y0 / height), 6),
            round(min(1.0, x1 / width), 6),
            round(min(1.0, y1 / height), 6),
        )
        if bbox in seen or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        seen.add(bbox)
        result.append(
            {
                "figure_id": f"silver-f{len(result) + 1}",
                "bbox": list(bbox),
                "caption": "",
            }
        )
    return result


def _acquisition(page: Any, text_chars: int, tags: list[str]) -> str:
    normalized_tags = " ".join(tags).casefold()
    page_area = max(1.0, float(page.rect.width * page.rect.height))
    image_coverage = 0.0
    for info in page.get_image_info() or []:
        bbox = info.get("bbox")
        if bbox and len(bbox) == 4:
            x0, y0, x1, y1 = map(float, bbox)
            image_coverage += max(0.0, (x1 - x0) * (y1 - y0)) / page_area
    if "scan" in normalized_tags or image_coverage >= 0.8:
        return "hybrid" if text_chars >= 30 else "scan"
    return "native"


def _layout_flags(
    route_page: dict[str, Any],
    tables: list[dict[str, Any]],
    figures: list[dict[str, Any]],
    language: str,
    page: Any,
) -> list[str]:
    flags = []
    if route_page.get("has_columns"):
        flags.append("multi_column")
    else:
        flags.append("single_column")
    if tables:
        flags.append("table_heavy")
    if figures:
        flags.append("figure_or_chart")
    if language == "mixed":
        flags.append("mixed_rtl_ltr")
    if int(page.rotation or 0) % 360:
        flags.append("rotated_or_skewed")
    if float(page.rect.width) > float(page.rect.height):
        flags.append("landscape")
    return flags


def _route_predictions(
    rows: list[dict[str, Any]],
    *,
    cache_path: Path | None = None,
) -> dict[tuple[str, int], dict[str, Any]]:
    expected_keys = {
        (str(row["source_file"]), int(row["source_page_number"])) for row in rows
    }
    if cache_path and cache_path.is_file():
        cached = {
            (str(row["source_file"]), int(row["source_page_number"])): {
                key: value
                for key, value in row.items()
                if key not in {"source_file", "source_page_number"}
            }
            for row in load_jsonl_rows(cache_path)
        }
        if set(cached) == expected_keys:
            return cached

    selected: dict[str, set[int]] = defaultdict(set)
    source_paths: dict[str, Path] = {}
    for row in rows:
        source = str(row["source_file"])
        selected[source].add(int(row["source_page_number"]))
        source_paths[source] = _source_path(row)

    predictor = _configured_predictor()
    result: dict[tuple[str, int], dict[str, Any]] = {}
    for source, pages in selected.items():
        prediction = predictor.predict(source_paths[source])
        for page in prediction.pages:
            if page.page_number in pages:
                payload = page.to_dict()
                payload["predictor_backend"] = prediction.backend
                payload["document_elapsed_ms"] = round(prediction.elapsed_ms, 3)
                result[(source, page.page_number)] = payload
    return result


def build(template_path: Path, full_selection: Path, output_dir: Path) -> dict[str, Any]:
    rows = load_jsonl_rows(template_path)
    if len(rows) != 27:
        raise ValueError(f"Expected the locked 27-page extension, found {len(rows)}")
    validate_image_hashes(rows, template_path.parent)

    full_manifest = json.loads(full_selection.read_text(encoding="utf-8"))
    detailed = {
        (source, int(page))
        for source, pages in full_manifest["detailed_machine_silver_pages"].items()
        for page in pages
    }
    routes_path = output_dir / "machine_silver.route_predictions.jsonl"
    predictions = _route_predictions(rows, cache_path=routes_path)
    ocr_cache_path = output_dir / "machine_silver.ocr_cache.jsonl"
    ocr_cache = {}
    if ocr_cache_path.is_file():
        ocr_cache = {
            (str(item["source_file"]), int(item["source_page_number"])): item
            for item in load_jsonl_rows(ocr_cache_path)
        }
    completed_at = datetime.now(timezone.utc).isoformat()
    page_labels = []
    detailed_rows = []

    import fitz

    documents: dict[Path, Any] = {}
    try:
        for row in rows:
            source = str(row["source_file"])
            page_number = int(row["source_page_number"])
            source_path = _source_path(row).resolve()
            document = documents.setdefault(source_path, fitz.open(source_path))
            page = document[page_number - 1]
            route_page = predictions[(source, page_number)]
            tags = [str(value) for value in row.get("selection_tags") or []]

            raw_text = page.get_text("text", sort=False) or ""
            scan_selected = "scan" in " ".join(tags).casefold()
            ocr_metadata = None
            if scan_selected:
                cache_key = (source, page_number)
                cached = ocr_cache.get(cache_key)
                if cached:
                    blocks = cached["text_blocks"]
                    ocr_metadata = cached["ocr_metadata"]
                else:
                    blocks, ocr_metadata = _paddle_ocr_blocks(page)
                    ocr_cache[cache_key] = {
                        "source_file": source,
                        "source_page_number": page_number,
                        "text_blocks": blocks,
                        "ocr_metadata": ocr_metadata,
                    }
                ocr_text = "\n".join(block["text"] for block in blocks)
                language = _language(ocr_text, tags)
                ordered_ids = [block["block_id"] for block in blocks]
            else:
                language = _language(raw_text, tags)
                blocks = _text_blocks(page, language)
                ordered_ids = _reading_order(
                    blocks,
                    language,
                    bool(route_page.get("has_columns")),
                )
            blocks_by_id = {block["block_id"]: block for block in blocks}
            reference_text = "\n\n".join(
                blocks_by_id[block_id]["text"] for block_id in ordered_ids
            )
            acquisition = _acquisition(page, len(reference_text.strip()), tags)
            tables = _tables(page)
            figures = _figures(page, acquisition=acquisition)
            layout = _layout_flags(
                route_page,
                tables,
                figures,
                language,
                page,
            )
            legibility = (
                "partially_degraded"
                if acquisition in {"scan", "hybrid"}
                else "clear"
            )
            agreement_signals = ["glyphrush", "pymupdf_geometry"]
            if route_page.get("decision_stage") == "visual":
                agreement_signals.append(
                    str(route_page.get("visual_backend") or "visual_layout_model")
                )

            page_labels.append(
                {
                    "schema_version": 1,
                    "annotation_id": row["annotation_id"],
                    "document_id": row["document_id"],
                    "source_file": source,
                    "source_page_number": page_number,
                    "label_tier": "machine_silver",
                    "page_attributes": {
                        "language": language,
                        "acquisition": acquisition,
                        "layout": layout,
                        "legibility": legibility,
                    },
                    "recommended_route": route_page["route"],
                    "route_confidence": route_page["confidence"],
                    "route_evidence": route_page,
                    "agreement_signals": agreement_signals,
                    "structure_source": (
                        "paddleocr_visual_lines" if ocr_metadata else "pdf_text_geometry"
                    ),
                    "ocr_metadata": ocr_metadata,
                    "text_character_count": len(reference_text),
                    "text_block_count": len(blocks),
                    "table_count": len(tables),
                    "figure_count": len(figures),
                    "detailed_annotation": (source, page_number) in detailed,
                    "requires_human_confirmation_for_paper_gold": True,
                }
            )

            if (source, page_number) not in detailed:
                continue
            detailed_row = dict(row)
            detailed_row["gold"] = {
                "status": "complete",
                "page_attributes": {
                    "language": language,
                    "acquisition": acquisition,
                    "layout": layout,
                    "legibility": legibility,
                },
                "reference_text": reference_text,
                "text_blocks": blocks,
                "tables": tables,
                "figures": figures,
                "reading_order": ordered_ids,
                    "quality_flags": [
                        "machine_generated_silver",
                        f"recommended_route:{route_page['route']}",
                    ],
                "notes": (
                    "Machine-silver structure generated from the configured "
                    "cascade plus PDF geometry; not human gold."
                ),
            }
            detailed_row["annotation_provenance"] = {
                "annotator_id": "machine-consensus-v1",
                "completed_at": completed_at,
                "annotation_tool": "ParsIngest machine-silver builder",
                "annotation_guideline_version": "pdf-gold-v1-compatible-silver",
                "human_reviewed": False,
            }
            detailed_row["label_tier"] = "machine_silver"
            detailed_row["route_evidence"] = route_page
            detailed_row["machine_ocr_metadata"] = ocr_metadata
            validate_annotation_row(detailed_row, require_complete=True)
            detailed_rows.append(detailed_row)
    finally:
        for document in documents.values():
            document.close()

    if len(page_labels) != 27 or len(detailed_rows) != 12:
        raise RuntimeError(
            f"Locked counts violated: labels={len(page_labels)}, detailed={len(detailed_rows)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl_atomic(
        ocr_cache_path,
        [ocr_cache[key] for key in sorted(ocr_cache)],
    )
    labels_path = output_dir / "machine_silver.page_labels.jsonl"
    detailed_path = output_dir / "machine_silver.detailed.jsonl"
    write_jsonl_atomic(labels_path, page_labels)
    write_jsonl_atomic(detailed_path, detailed_rows)
    write_jsonl_atomic(
        routes_path,
        [
            {
                "source_file": source,
                "source_page_number": page,
                **payload,
            }
            for (source, page), payload in sorted(predictions.items())
        ],
    )
    validate_image_hashes(detailed_rows, template_path.parent)

    human_gold = (
        PROJECT_ROOT
        / "evaluation/annotation/pdf_parser_pilot_v1/gold/annotator_a.gold.jsonl"
    )
    index = {
        "schema_version": 1,
        "dataset_id": "pars-ingest-test-v1",
        "locked_selection": _relative_project_path(full_selection),
        "total_pages": 40,
        "total_documents": 14,
        "label_tiers": {
            "human_gold": {
                "pages": 13,
                "documents": 9,
                "path": _relative_project_path(human_gold),
                "sha256": _sha256(human_gold),
            },
            "machine_silver_page_labels": {
                "pages": 27,
                "documents": 5,
                "path": _relative_project_path(labels_path),
                "sha256": _sha256(labels_path),
            },
            "machine_silver_detailed": {
                "pages": 12,
                "documents": 5,
                "path": _relative_project_path(detailed_path),
                "sha256": _sha256(detailed_path),
            },
        },
        "evaluation_policy": {
            "confirmatory_human_gold": "Use only the 13 human-gold pages for claims requiring human ground truth.",
            "development_silver": "Use the 27 machine-silver labels for routing development, error discovery, and weak-label experiments.",
            "no_leakage_rule": "Do not alter the locked pages after observing confirmatory metrics.",
        },
        "generated_at": completed_at,
    }
    index_path = output_dir.parent / "dataset_index.json"
    index_path.write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    index = build(args.template, args.selection, args.output_dir)
    print(json.dumps(index, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
