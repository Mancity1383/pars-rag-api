"""Persistent visual-layout worker used by the PDF routing cascade.

The worker is deliberately isolated from the API environment because Paddle
and DocLayout-YOLO commonly need dependency versions that conflict with the
main ingestion runtime.  The stdout protocol uses explicit prefixes; all
library diagnostics are redirected to stderr and safely ignored by the client.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

READY_PREFIX = "PARSING_READY\t"
RESULT_PREFIX = "PARSING_RESULT\t"


def _find_pdftoppm() -> str:
    executable = shutil.which("pdftoppm")
    if not executable:
        raise RuntimeError("pdftoppm is required to render uncertain PDF pages")
    return executable


def _render_pages(
    filename: str, page_numbers: list[int], output_dir: Path, scale: int
) -> list[tuple[int, Path, int, int]]:
    pdftoppm = _find_pdftoppm()
    rendered: list[tuple[int, Path, int, int]] = []
    for page_number in page_numbers:
        prefix = output_dir / f"page-{page_number:06d}"
        completed = subprocess.run(
            [
                pdftoppm,
                "-f",
                str(page_number),
                "-l",
                str(page_number),
                "-singlefile",
                "-scale-to",
                str(scale),
                "-png",
                filename,
                str(prefix),
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
        )
        image_path = prefix.with_suffix(".png")
        if completed.returncode != 0 or not image_path.is_file():
            raise RuntimeError(
                f"pdftoppm failed for page {page_number}: "
                f"{(completed.stderr or completed.stdout)[-500:]}"
            )
        with Image.open(image_path) as image:
            width, height = image.size
        rendered.append((page_number, image_path, width, height))
    return rendered


def _load_pp_doclayout(args: argparse.Namespace) -> Any:
    with contextlib.redirect_stdout(sys.stderr):
        from paddleocr import LayoutDetection

        return LayoutDetection(
            model_name=args.model_name,
            model_dir=args.model_dir,
            device=args.device,
            threshold=args.threshold,
            # Paddle 3.3 on Windows currently fails for this model through the
            # oneDNN PIR path. Disabling MKLDNN is slower but deterministic.
            enable_mkldnn=False,
        )


def _predict_pp_doclayout(
    model: Any, rendered: list[tuple[int, Path, int, int]]
) -> list[dict[str, Any]]:
    paths = [str(item[1]) for item in rendered]
    with contextlib.redirect_stdout(sys.stderr):
        raw_results = model.predict(paths, batch_size=min(8, len(paths)))
    pages: list[dict[str, Any]] = []
    for (page_number, _path, width, height), raw in zip(
        rendered, raw_results, strict=True
    ):
        payload = raw.json if hasattr(raw, "json") else raw
        result = payload.get("res", payload)
        pages.append(
            {
                "page_number": page_number,
                "width": width,
                "height": height,
                "boxes": result.get("boxes") or [],
            }
        )
    return pages


def _load_doclayout_yolo(args: argparse.Namespace) -> Any:
    if not args.model_dir:
        raise RuntimeError("DocLayout-YOLO requires --model-dir pointing to a .pt file")
    with contextlib.redirect_stdout(sys.stderr):
        from doclayout_yolo import YOLOv10

        return YOLOv10(args.model_dir)


def _predict_doclayout_yolo(
    model: Any, rendered: list[tuple[int, Path, int, int]], args: argparse.Namespace
) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    for page_number, path, width, height in rendered:
        with contextlib.redirect_stdout(sys.stderr):
            detections = model.predict(
                str(path),
                imgsz=1024,
                conf=args.threshold,
                device=args.device,
                verbose=False,
            )
        boxes: list[dict[str, Any]] = []
        for detection in detections:
            names = getattr(detection, "names", {})
            for box in getattr(detection, "boxes", ()):
                class_id = int(box.cls[0].item())
                boxes.append(
                    {
                        "cls_id": class_id,
                        "label": str(names.get(class_id, class_id)),
                        "score": float(box.conf[0].item()),
                        "coordinate": [float(value) for value in box.xyxy[0].tolist()],
                    }
                )
        pages.append(
            {
                "page_number": page_number,
                "width": width,
                "height": height,
                "boxes": boxes,
            }
        )
    return pages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["pp-doclayout-s", "doclayout-yolo"])
    parser.add_argument("--model-name", default="PP-DocLayout-S")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--render-scale", type=int, default=1280)
    args = parser.parse_args()

    if args.backend == "pp-doclayout-s":
        model = _load_pp_doclayout(args)
    else:
        model = _load_doclayout_yolo(args)
    print(
        READY_PREFIX
        + json.dumps(
            {"status": "ready", "backend": args.backend}, ensure_ascii=False
        ),
        flush=True,
    )

    for line in sys.stdin:
        if not line.strip():
            continue
        request: dict[str, Any] = {}
        try:
            request = json.loads(line)
            request_id = str(request["request_id"])
            filename = str(Path(request["filename"]).resolve())
            pages = sorted({int(value) for value in request["page_numbers"]})
            with tempfile.TemporaryDirectory(prefix="pars-ingest-layout-") as temp:
                rendered = _render_pages(
                    filename, pages, Path(temp), args.render_scale
                )
                if args.backend == "pp-doclayout-s":
                    predictions = _predict_pp_doclayout(model, rendered)
                else:
                    predictions = _predict_doclayout_yolo(model, rendered, args)
            response = {"request_id": request_id, "pages": predictions}
        except Exception as exc:  # noqa: BLE001 - worker protocol boundary
            response = {
                "request_id": str(request.get("request_id") or "unknown"),
                "error": f"{type(exc).__name__}: {exc}",
            }
        print(RESULT_PREFIX + json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    # Keep model caches inside a configurable writable path when supplied.
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    main()
