"""Smoke-test the isolated DeepDoc layout backend on an image or PDF page."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _input_bytes(path: Path, page_number: int) -> bytes:
    if path.suffix.lower() != ".pdf":
        return path.read_bytes()

    import fitz

    with fitz.open(path) as document:
        if page_number < 1 or page_number > len(document):
            raise ValueError(
                f"Page {page_number} is outside PDF range 1..{len(document)}"
            )
        pixmap = document[page_number - 1].get_pixmap(
            matrix=fitz.Matrix(2, 2),
            alpha=False,
        )
        return pixmap.tobytes("png")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--page", type=int, default=1)
    args = parser.parse_args()

    from src.config.index import appConfig
    from src.rag.ingestion.deepdoc_vision import deepdoc_vision

    if not deepdoc_vision.available():
        print(
            json.dumps(
                {
                    "available": False,
                    "model_dir": appConfig["deepdoc_vision_model_dir"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2

    regions = deepdoc_vision.analyze(_input_bytes(args.path, args.page))
    print(
        json.dumps(
            {
                "available": True,
                "device": "cpu",
                "page": args.page,
                "regions": regions,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
