"""Collect page features and parser outcomes for router training.

Automatic quality scores are explicitly marked as proxy labels.  They are
useful for cold-start experiments, but paper results should replace/add
``gold_utility`` using reference text/structure or blinded human preference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.ingestion.docling_partitioning import partition_pdf_docling  # noqa: E402
from src.rag.ingestion.page_router import (  # noqa: E402
    ADAPTIVE_PARSER,
    DOCLING_PARSER,
    extract_page_features,
    page_utility,
)
from src.rag.ingestion.pdf_ensemble import _detect_page_language  # noqa: E402
from src.rag.ingestion.pdf_partitioning import (  # noqa: E402
    _ocr_page,
    partition_pdf_adaptive,
    resolve_ocr_languages,
)
from src.rag.ingestion.pdf_quality import (  # noqa: E402
    elements_by_page,
    evaluate_page_elements,
    evaluate_structure_coverage,
    inspect_pdf_structure,
)
from src.rag.ingestion.pymupdf4llm_partitioning import (  # noqa: E402
    partition_pdf_pymupdf4llm,
)
from src.rag.ingestion.pymupdf_native_partitioning import (  # noqa: E402
    partition_pdf_pymupdf_native,
)

PRIMARY_PARSER = "pymupdf4llm-layout"
NATIVE_PARSER = "pymupdf-native"
TESSERACT_PARSER = "tesseract"


def _file_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _page_outcome(
    page_number: int,
    elements: list,
    expected: dict,
    latency_ms: float,
    *,
    timing_phase: str,
    latency_scope: str,
) -> dict:
    quality = evaluate_page_elements(elements)
    structure = evaluate_structure_coverage(
        elements,
        {page_number: expected},
    )
    return {
        "utility": page_utility(quality["score"], structure["score"]),
        "text_quality": quality["score"],
        "structure_quality": structure["score"],
        "characters": quality["characters"],
        "tables": quality["tables"],
        "images": quality["images"],
        "element_count": quality["element_count"],
        "latency_ms": round(float(latency_ms), 3),
        "timing_phase": timing_phase,
        "latency_scope": latency_scope,
        "proxy_label": True,
    }


def _run_candidate(
    page_numbers: list[int],
    parser: Callable[[list[int]], list],
    *,
    per_page_timing: bool,
    warmed: bool,
) -> tuple[dict[int, list], dict[int, float], dict[int, str], str | None]:
    if not per_page_timing:
        started = time.perf_counter()
        try:
            elements = parser(page_numbers)
        except Exception as exc:
            return {}, {}, {}, str(exc)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        per_page_ms = elapsed_ms / max(1, len(page_numbers))
        return (
            elements_by_page(elements),
            {page: per_page_ms for page in page_numbers},
            {
                page: "warm_batch_average" if warmed else "cold_batch_average"
                for page in page_numbers
            },
            None,
        )

    pages = {}
    latencies = {}
    phases = {}
    parser_is_warm = warmed
    for page_number in page_numbers:
        started = time.perf_counter()
        try:
            elements = parser([page_number])
        except Exception as exc:
            return pages, latencies, phases, f"page {page_number}: {exc}"
        latencies[page_number] = (time.perf_counter() - started) * 1000.0
        phases[page_number] = (
            "warm_in_process" if parser_is_warm else "cold_start_in_process"
        )
        parser_is_warm = True
        pages[page_number] = elements_by_page(elements).get(page_number, [])
    return pages, latencies, phases, None


def collect_pdf(
    pdf_path: Path,
    *,
    languages: list[str],
    candidate_parsers: tuple[str, ...],
    per_page_timing: bool,
    page_numbers: list[int] | None = None,
    runtime_warmed: set[str] | None = None,
) -> tuple[list[dict], dict[str, str]]:
    import fitz

    with fitz.open(pdf_path) as document:
        total_pages = len(document)
    page_numbers = sorted(
        {
            int(page)
            for page in (page_numbers or range(1, total_pages + 1))
            if 1 <= int(page) <= total_pages
        }
    )
    if not page_numbers:
        raise ValueError(f"No valid pages selected for {pdf_path}")
    runtime_warmed = runtime_warmed if runtime_warmed is not None else set()
    preflight_started = time.perf_counter()
    expected = inspect_pdf_structure(str(pdf_path), page_numbers=page_numbers)
    preflight_elapsed_ms = (time.perf_counter() - preflight_started) * 1000.0

    primary_started = time.perf_counter()
    primary_was_warm = PRIMARY_PARSER in runtime_warmed
    primary_elements = partition_pdf_pymupdf4llm(
        str(pdf_path),
        languages,
        require_layout=True,
        page_numbers=page_numbers,
    )
    primary_elapsed_ms = (time.perf_counter() - primary_started) * 1000.0
    runtime_warmed.add(PRIMARY_PARSER)
    primary_pages = elements_by_page(primary_elements)
    features = extract_page_features(
        pdf_path,
        primary_pages,
        expected,
        ignored_pages=set(range(1, total_pages + 1)) - set(page_numbers),
    )

    candidate_pages: dict[str, dict[int, list]] = {}
    candidate_latencies: dict[str, dict[int, float]] = {}
    candidate_phases: dict[str, dict[int, str]] = {}
    errors: dict[str, str] = {}
    for parser_name in candidate_parsers:
        if parser_name == ADAPTIVE_PARSER:
            run = lambda pages: partition_pdf_adaptive(  # noqa: E731
                str(pdf_path),
                languages,
                page_numbers=pages,
            )
        elif parser_name == DOCLING_PARSER:
            run = lambda pages: partition_pdf_docling(  # noqa: E731
                str(pdf_path),
                languages,
                page_numbers=pages,
            )
        elif parser_name == TESSERACT_PARSER:

            def run(pages):
                elements = []
                with fitz.open(pdf_path) as document:
                    for page_number in pages:
                        elements.extend(_ocr_page(document[page_number - 1], languages))
                return elements

        elif parser_name == NATIVE_PARSER:
            run = lambda pages: partition_pdf_pymupdf_native(  # noqa: E731
                str(pdf_path),
                page_numbers=pages,
            )

        else:
            errors[parser_name] = "unsupported parser"
            continue
        pages, latencies, phases, error = _run_candidate(
            page_numbers,
            run,
            per_page_timing=per_page_timing,
            warmed=parser_name in runtime_warmed,
        )
        candidate_pages[parser_name] = pages
        candidate_latencies[parser_name] = latencies
        candidate_phases[parser_name] = phases
        if pages:
            runtime_warmed.add(parser_name)
        if error:
            errors[parser_name] = error

    document_id = _file_id(pdf_path)
    rows = []
    primary_page_latency = primary_elapsed_ms / max(1, len(page_numbers))
    for page_number in page_numbers:
        page_features = features[page_number]
        primary_page = primary_pages.get(page_number, [])
        outcomes = {
            PRIMARY_PARSER: _page_outcome(
                page_number,
                primary_page,
                expected.get(page_number, {}),
                primary_page_latency,
                timing_phase=(
                    "warm_batch_average"
                    if primary_was_warm
                    else "cold_batch_average"
                ),
                latency_scope="selected_page_batch_average",
            )
        }
        for parser_name in candidate_parsers:
            if page_number not in candidate_pages.get(parser_name, {}):
                continue
            outcomes[parser_name] = _page_outcome(
                page_number,
                candidate_pages[parser_name][page_number],
                expected.get(page_number, {}),
                candidate_latencies[parser_name][page_number],
                timing_phase=candidate_phases[parser_name][page_number],
                latency_scope=(
                    "single_page_call"
                    if per_page_timing
                    else "selected_page_batch_average"
                ),
            )
        text = "\n".join(
            getattr(element, "text", "") or "" for element in primary_page
        )
        rows.append(
            {
                "document_id": document_id,
                "source_file": str(pdf_path),
                "page_number": page_number,
                "features": page_features,
                "outcomes": outcomes,
                "subgroups": {
                    "language": _detect_page_language(text),
                    "scanned": page_features["scanned_page_score"] >= 0.5,
                    "table_heavy": page_features["expected_tables"] > 0,
                    "image_heavy": page_features["expected_images"] > 0,
                    "multi_column": page_features["multi_column_score"] >= 0.25,
                    "rotated": page_features["page_rotation_quadrants"] != 0,
                },
                "label_status": "automatic_proxy_requires_gold_review",
                "timing_mode": "per_page" if per_page_timing else "batch_average",
                "ingestion_overhead": {
                    "structure_inspection_latency_ms": round(preflight_elapsed_ms, 3),
                    "selected_pages_in_document_run": len(page_numbers),
                },
            }
        )
    return rows, errors


def _pdfs(paths: list[Path]) -> list[Path]:
    result = []
    for path in paths:
        if path.is_dir():
            result.extend(sorted(path.rglob("*.pdf")))
        elif path.suffix.casefold() == ".pdf":
            result.append(path)
    return result


def _load_selection_manifest(path: Path) -> list[tuple[Path, list[int], dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    documents = payload.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Selection manifest must contain a non-empty documents list")

    jobs = []
    seen = set()
    for index, document in enumerate(documents, start=1):
        if not isinstance(document, dict):
            raise ValueError(f"Selection manifest document {index} must be an object")
        raw_file = str(document.get("file") or "").strip()
        raw_pages = document.get("pages")
        if not raw_file or not isinstance(raw_pages, list):
            raise ValueError(f"Selection manifest document {index} needs file and pages")
        pdf_path = Path(raw_file)
        if not pdf_path.is_absolute():
            pdf_path = PROJECT_ROOT / pdf_path
        pdf_path = pdf_path.resolve()
        pages = sorted({int(page) for page in raw_pages if int(page) >= 1})
        if not pages:
            raise ValueError(f"Selection manifest document {index} has no valid pages")
        key = str(pdf_path).casefold()
        if key in seen:
            raise ValueError(f"Selection manifest repeats PDF: {pdf_path}")
        seen.add(key)
        selection_context = {
            "tags": [str(value) for value in document.get("strata", [])],
            "notes": str(document.get("notes") or "").strip(),
        }
        jobs.append((pdf_path, pages, selection_context))
    return jobs


def _load_existing_rows(path: Path) -> dict[tuple[str, int], dict]:
    rows = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row.get("document_id") or ""), int(row["page_number"]))
            if not key[0]:
                raise ValueError(f"Existing output row {line_number} has no document_id")
            rows[key] = row
    return rows


def _write_rows_atomic(path: Path, rows: dict[tuple[str, int], dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    ordered = sorted(
        rows.values(),
        key=lambda row: (str(row.get("source_file") or ""), int(row["page_number"])),
    )
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in ordered:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _merge_forced_candidate_outcomes(
    existing: dict,
    rerun: dict,
    candidate_parsers: tuple[str, ...],
) -> dict:
    """Replace only requested candidate outcomes in a checkpointed page row."""
    merged = dict(existing)
    merged_outcomes = dict(existing.get("outcomes", {}))
    for parser_name in candidate_parsers:
        outcome = rerun.get("outcomes", {}).get(parser_name)
        if outcome is not None:
            merged_outcomes[parser_name] = outcome
    merged["outcomes"] = merged_outcomes
    history = list(existing.get("rerun_history", []))
    history.append(
        {
            "candidate_parsers": list(candidate_parsers),
            "timing_mode": rerun.get("timing_mode"),
            "ingestion_overhead": rerun.get("ingestion_overhead", {}),
        }
    )
    merged["rerun_history"] = history
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect parser outcomes and cheap page features as JSONL."
    )
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--selection-manifest",
        type=Path,
        help="JSON manifest with per-document one-based page selections.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Checkpoint after every document and skip complete parser/page rows.",
    )
    parser.add_argument(
        "--force-selected",
        action="store_true",
        help=(
            "Rerun selected candidate parsers even when checkpointed, replacing "
            "only those outcomes and preserving all other parser results."
        ),
    )
    parser.add_argument("--languages", default="fas,eng")
    parser.add_argument(
        "--parsers",
        default="adaptive,docling",
        help=(
            "Comma-separated candidate parsers: "
            "pymupdf-native,adaptive,docling,tesseract"
        ),
    )
    parser.add_argument(
        "--per-page-timing",
        action="store_true",
        help="Slower, but measures candidate latency for each page independently.",
    )
    args = parser.parse_args()
    languages = resolve_ocr_languages(args.languages.split(","))
    candidate_parsers = tuple(
        value.strip() for value in args.parsers.split(",") if value.strip()
    )
    if args.selection_manifest and args.paths:
        parser.error("Use either paths or --selection-manifest, not both")
    if not args.selection_manifest and not args.paths:
        parser.error("Provide PDF paths or --selection-manifest")
    jobs = (
        _load_selection_manifest(args.selection_manifest)
        if args.selection_manifest
        else [(path, None, {}) for path in _pdfs(args.paths)]
    )
    all_rows = _load_existing_rows(args.output) if args.resume else {}
    required_outcomes = {PRIMARY_PARSER, *candidate_parsers}
    failures = []
    skipped_pages = 0
    rows_written = 0
    runtime_warmed: set[str] = set()
    for pdf_path, selected_pages, selection_context in jobs:
        try:
            document_id = _file_id(pdf_path)
            if selected_pages is None:
                import fitz

                with fitz.open(pdf_path) as document:
                    selected_pages = list(range(1, len(document) + 1))
            pending_pages = []
            metadata_changed = False
            for page_number in selected_pages:
                existing = all_rows.get((document_id, page_number))
                if existing is not None and selection_context:
                    desired_tags = list(selection_context.get("tags") or [])
                    if existing.get("selection_tags") != desired_tags:
                        existing["selection_tags"] = desired_tags
                        metadata_changed = True
                if (
                    existing
                    and not args.force_selected
                    and required_outcomes.issubset(existing.get("outcomes", {}))
                ):
                    skipped_pages += 1
                else:
                    pending_pages.append(page_number)
            if not pending_pages:
                if metadata_changed:
                    _write_rows_atomic(args.output, all_rows)
                continue
            rows, errors = collect_pdf(
                pdf_path,
                languages=languages,
                candidate_parsers=candidate_parsers,
                per_page_timing=args.per_page_timing,
                page_numbers=pending_pages,
                runtime_warmed=runtime_warmed,
            )
            for row in rows:
                if selection_context:
                    row["selection_tags"] = list(selection_context.get("tags") or [])
                key = (row["document_id"], int(row["page_number"]))
                existing = all_rows.get(key)
                if args.force_selected and existing is not None:
                    row = _merge_forced_candidate_outcomes(
                        existing,
                        row,
                        candidate_parsers,
                    )
                all_rows[key] = row
                rows_written += 1
            _write_rows_atomic(args.output, all_rows)
            if errors:
                failures.append({"file": str(pdf_path), "parser_errors": errors})
        except Exception as exc:
            failures.append({"file": str(pdf_path), "error": str(exc)})
    if not args.output.exists():
        _write_rows_atomic(args.output, all_rows)
    summary = {
        "output": str(args.output),
        "documents": len({row["document_id"] for row in all_rows.values()}),
        "pages": len(all_rows),
        "rows_written": rows_written,
        "skipped_complete_pages": skipped_pages,
        "candidate_parsers": list(candidate_parsers),
        "timing_mode": "per_page" if args.per_page_timing else "batch_average",
        "timing_protocol": "first successful in-process call is cold; later calls are warm",
        "force_selected": args.force_selected,
        "failures": failures,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
