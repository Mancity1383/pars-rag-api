"""JSON-lines worker executed by the isolated PaddleOCR environment."""

from __future__ import annotations

import base64
import io
import json
import math
import sys
import time
import traceback
from typing import Any

_PIPELINE = None
_PIPELINE_KEY = None
_RUNTIME: dict[str, Any] = {}


def _normalize_device_name(raw_device: str) -> str:
    device = str(raw_device or "auto").strip().lower()
    if device.startswith("cuda"):
        return device.replace("cuda", "gpu", 1)
    return device


def _gpu_count(paddle_module) -> int:
    try:
        return int(paddle_module.device.cuda.device_count())
    except Exception:
        return 0


def _resolve_device(settings: dict[str, Any], paddle_module) -> tuple[str, str | None]:
    requested = _normalize_device_name(settings.get("device", "auto"))
    require_gpu = bool(settings.get("require_gpu", False))
    cuda_build = bool(paddle_module.is_compiled_with_cuda())
    gpu_count = _gpu_count(paddle_module) if cuda_build else 0

    if requested == "auto":
        return ("gpu:0", None) if gpu_count else ("cpu", "CUDA runtime unavailable")
    if requested == "cpu":
        return "cpu", None
    if not requested.startswith("gpu"):
        raise ValueError(f"Unsupported PaddleOCR device: {requested}")

    index = int(requested.split(":", 1)[1]) if ":" in requested else 0
    if cuda_build and index < gpu_count:
        return f"gpu:{index}", None
    reason = (
        "installed PaddlePaddle build has no CUDA support"
        if not cuda_build
        else f"GPU index {index} is unavailable (detected {gpu_count})"
    )
    if require_gpu:
        raise RuntimeError(reason)
    return "cpu", reason


def _pipeline_key(settings: dict[str, Any], device: str) -> tuple[Any, ...]:
    return (
        settings.get("det_model_name"),
        settings.get("rec_model_name"),
        settings.get("ocr_version"),
        settings.get("language"),
        settings.get("det_model_dir"),
        settings.get("rec_model_dir"),
        settings.get("threads"),
        settings.get("recognition_batch_size"),
        settings.get("use_doc_orientation"),
        settings.get("use_doc_unwarping"),
        settings.get("use_textline_orientation"),
        device,
    )


def _build_pipeline(settings: dict[str, Any], device: str):
    from paddleocr import PaddleOCR

    kwargs: dict[str, Any] = {
        "text_detection_model_name": settings["det_model_name"],
        "text_recognition_model_name": settings["rec_model_name"],
        "ocr_version": settings.get("ocr_version") or "PP-OCRv5",
        "lang": settings.get("language") or "fa",
        "device": device,
        "cpu_threads": int(settings.get("threads", 2)),
        "text_recognition_batch_size": int(settings.get("recognition_batch_size", 8)),
        "enable_mkldnn": False,
        "use_doc_orientation_classify": bool(
            settings.get("use_doc_orientation", False)
        ),
        "use_doc_unwarping": bool(settings.get("use_doc_unwarping", False)),
        "use_textline_orientation": bool(
            settings.get("use_textline_orientation", False)
        ),
    }
    if settings.get("det_model_dir"):
        kwargs["text_detection_model_dir"] = settings["det_model_dir"]
    if settings.get("rec_model_dir"):
        kwargs["text_recognition_model_dir"] = settings["rec_model_dir"]
    return PaddleOCR(**kwargs)


def _get_pipeline(settings: dict[str, Any]):
    global _PIPELINE, _PIPELINE_KEY, _RUNTIME

    import paddle
    import paddleocr

    requested = _normalize_device_name(settings.get("device", "auto"))
    device, fallback_reason = _resolve_device(settings, paddle)
    key = _pipeline_key(settings, device)
    if _PIPELINE is not None and _PIPELINE_KEY == key:
        return _PIPELINE, _RUNTIME

    try:
        pipeline = _build_pipeline(settings, device)
    except Exception as gpu_error:
        if device == "cpu" or settings.get("require_gpu", False):
            raise
        fallback_reason = (
            f"GPU initialization failed: {type(gpu_error).__name__}: {gpu_error}"
        )
        device = "cpu"
        key = _pipeline_key(settings, device)
        pipeline = _build_pipeline(settings, device)

    _PIPELINE = pipeline
    _PIPELINE_KEY = key
    _RUNTIME = {
        "requested_device": requested,
        "actual_device": device,
        "fallback_reason": fallback_reason,
        "cuda_build": bool(paddle.is_compiled_with_cuda()),
        "gpu_count": _gpu_count(paddle),
        "paddle_version": getattr(paddle, "__version__", "unknown"),
        "paddleocr_version": getattr(paddleocr, "__version__", "unknown"),
        "det_model": settings.get("det_model_name"),
        "rec_model": settings.get("rec_model_name"),
        "ocr_version": settings.get("ocr_version"),
    }
    return _PIPELINE, _RUNTIME


def _as_payload(result_item: Any) -> dict[str, Any]:
    if isinstance(result_item, dict):
        raw = result_item
    else:
        raw = getattr(result_item, "json", {})
        if callable(raw):
            raw = raw()
        if isinstance(raw, str):
            raw = json.loads(raw)
    if not isinstance(raw, dict):
        return {}
    payload = raw.get("res", raw)
    return payload if isinstance(payload, dict) else {}


def _normalise_box(box: Any) -> Any:
    if hasattr(box, "tolist"):
        box = box.tolist()
    return box


def _safe_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, score)) if math.isfinite(score) else 0.0


def _extract_predict_lines(results: list[Any]) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for result_item in results:
        payload = _as_payload(result_item)
        texts = payload.get("rec_texts")
        if texts is None:
            texts = []
        scores = payload.get("rec_scores")
        if scores is None:
            scores = []
        boxes = payload.get("rec_boxes")
        if boxes is None or len(boxes) == 0:
            boxes = payload.get("dt_polys")
        if boxes is None:
            boxes = []
        for index, text in enumerate(texts):
            lines.append(
                {
                    "text": str(text or ""),
                    "score": _safe_score(scores[index] if index < len(scores) else 0.0),
                    "bbox": _normalise_box(
                        boxes[index] if index < len(boxes) else None
                    ),
                }
            )
    return lines


def _extract_legacy_lines(raw_result: Any) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    pages = raw_result if isinstance(raw_result, list) else []
    for page in pages:
        if not isinstance(page, list):
            continue
        for item in page:
            if not item or len(item) < 2:
                continue
            text_info = item[1]
            text = text_info[0] if isinstance(text_info, (tuple, list)) else ""
            score = (
                text_info[1]
                if isinstance(text_info, (tuple, list)) and len(text_info) > 1
                else 0.0
            )
            lines.append(
                {
                    "text": str(text or ""),
                    "score": _safe_score(score),
                    "bbox": _normalise_box(item[0]),
                }
            )
    return lines


def _recognize(request: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    started = time.perf_counter()
    pipeline, runtime = _get_pipeline(request["settings"])
    encoded = request.get("image_base64", "")
    image_bytes = base64.b64decode(encoded, validate=True)
    with Image.open(io.BytesIO(image_bytes)) as source:
        image = source.convert("RGB")
    image_array = np.asarray(image)

    if hasattr(pipeline, "predict"):
        lines = _extract_predict_lines(list(pipeline.predict(image_array)))
    elif hasattr(pipeline, "ocr"):
        lines = _extract_legacy_lines(pipeline.ocr(image_array, cls=False))
    else:
        raise RuntimeError("PaddleOCR pipeline exposes neither predict nor ocr")
    return {
        "lines": lines,
        "runtime": runtime,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def _handle(request: dict[str, Any]) -> dict[str, Any]:
    operation = request.get("operation", "recognize")
    if operation == "health":
        _, runtime = _get_pipeline(request["settings"])
        return {"runtime": runtime}
    if operation == "recognize":
        return _recognize(request)
    raise ValueError(f"Unknown operation: {operation}")


def main() -> None:
    protocol_stdout = sys.stdout
    sys.stdout = sys.stderr
    for raw_line in sys.stdin:
        request_id = None
        try:
            request = json.loads(raw_line)
            request_id = request.get("id")
            response = _handle(request)
            response.update({"id": request_id, "ok": True})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response = {
                "id": request_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        protocol_stdout.write(
            json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        protocol_stdout.flush()


if __name__ == "__main__":
    main()
