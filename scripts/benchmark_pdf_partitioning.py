import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.config.index import appConfig  # noqa: E402
from src.rag.ingestion.pdf_partitioning import _find_toc_pages  # noqa: E402
from src.rag.ingestion.pdf_quality import (  # noqa: E402
    evaluate_partition,
    evaluate_structure_coverage,
    inspect_pdf_structure,
)
from src.rag.ingestion.utils import analyze_elements, partition_document  # noqa: E402


def _pdf_page_count(pdf_path):
    import fitz

    with fitz.open(pdf_path) as document:
        return len(document)


def benchmark(pdf_path):
    import fitz

    total_pages = _pdf_page_count(pdf_path)
    with fitz.open(pdf_path) as document:
        navigation_pages = _find_toc_pages(document)
    expected_structure = {
        page_number: expected
        for page_number, expected in inspect_pdf_structure(str(pdf_path)).items()
        if page_number not in navigation_pages
    }
    started = time.perf_counter()
    elements = partition_document(str(pdf_path), "pdf")
    elapsed = time.perf_counter() - started
    quality = evaluate_partition(
        elements,
        total_pages=total_pages,
        minimum_page_quality=appConfig["pdf_page_min_quality"],
        ignored_pages=navigation_pages,
    )
    structure = evaluate_structure_coverage(
        elements,
        expected_structure,
    )
    return {
        "file": str(pdf_path),
        "seconds": round(elapsed, 3),
        "navigation_pages": sorted(navigation_pages),
        "elements": analyze_elements(elements),
        "quality": quality,
        "structure": structure,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark PDF extraction quality without writing to the database."
    )
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    pdfs = []
    for path in args.paths:
        if path.is_dir():
            pdfs.extend(sorted(path.rglob("*.pdf")))
        elif path.suffix.lower() == ".pdf":
            pdfs.append(path)

    results = []
    for pdf_path in pdfs:
        try:
            results.append(benchmark(pdf_path))
        except Exception as exc:
            results.append(
                {
                    "file": str(pdf_path),
                    "error": str(exc),
                }
            )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
