"""Small, isolated ONNX worker for RAGFlow DeepDoc layout models.

This is a clean adapter around the Apache-2.0 DeepDoc model contract.  It does
not import RAGFlow and intentionally does not include its OCR recognizer: the
project's EasyOCR/Tesseract path has materially better Persian coverage.
"""

from __future__ import annotations

import io
import os
from typing import Any

import numpy as np
from PIL import Image

_SESSIONS: dict[tuple[str, int], Any] = {}

LAYOUT_LABELS = [
    "title",
    "text",
    "reference",
    "figure",
    "figure_caption",
    "table",
    "table_caption",
    "table_caption",
    "equation",
    "figure_caption",
]


def _load_session(model_path: str, threads: int):
    key = (os.path.abspath(model_path), threads)
    if key in _SESSIONS:
        return _SESSIONS[key]

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    _SESSIONS[key] = session
    return session


def _iou_filter(
    boxes: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> list[int]:
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        left = np.maximum(boxes[current, 0], boxes[rest, 0])
        top = np.maximum(boxes[current, 1], boxes[rest, 1])
        right = np.minimum(boxes[current, 2], boxes[rest, 2])
        bottom = np.minimum(boxes[current, 3], boxes[rest, 3])
        intersection = np.maximum(0, right - left) * np.maximum(0, bottom - top)
        current_area = max(
            1e-6,
            (boxes[current, 2] - boxes[current, 0])
            * (boxes[current, 3] - boxes[current, 1]),
        )
        rest_area = np.maximum(
            1e-6,
            (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]),
        )
        iou = intersection / np.maximum(1e-6, current_area + rest_area - intersection)
        order = rest[iou < threshold]
    return keep


def _preprocess(image_bytes: bytes, input_height: int, input_width: int):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    original_width, original_height = image.size
    resized = image.resize((input_width, input_height), Image.Resampling.BILINEAR)
    tensor = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    return tensor, original_width, original_height


def _postprocess_yolo(
    raw_output: np.ndarray,
    labels: list[str],
    width_scale: float,
    height_scale: float,
    threshold: float,
) -> list[dict[str, Any]]:
    prediction = np.squeeze(raw_output)
    if prediction.ndim == 1 and prediction.size == 6:
        prediction = prediction.reshape(1, 6)
    elif prediction.ndim != 2:
        raise ValueError(f"Unexpected DeepDoc output shape: {raw_output.shape}")
    # Current YOLOv10 export performs end-to-end NMS and returns
    # [x0, y0, x1, y1, confidence, class_id].
    if prediction.shape[1] == 6:
        prediction = prediction[prediction[:, 4] >= threshold]
        if not len(prediction):
            return []
        class_ids = prediction[:, 5].astype(np.int64)
        valid_classes = (class_ids >= 0) & (class_ids < len(labels))
        prediction = prediction[valid_classes]
        class_ids = class_ids[valid_classes]
        scores = prediction[:, 4]
        boxes = prediction[:, :4].astype(np.float32, copy=True)
        boxes[:, [0, 2]] *= width_scale
        boxes[:, [1, 3]] *= height_scale
    else:
        # Older exports expose [cx, cy, width, height, class scores].
        expected_features = 4 + len(labels)
        if prediction.shape[0] == expected_features:
            prediction = prediction.T
        elif prediction.shape[1] != expected_features:
            raise ValueError(f"Unexpected DeepDoc output shape: {raw_output.shape}")

        class_scores = prediction[:, 4 : 4 + len(labels)]
        scores = np.max(class_scores, axis=1)
        selected = scores >= threshold
        if not np.any(selected):
            return []

        prediction = prediction[selected]
        scores = scores[selected]
        class_ids = np.argmax(class_scores[selected], axis=1)
        xywh = prediction[:, :4]
        boxes = np.empty_like(xywh)
        boxes[:, 0] = (xywh[:, 0] - xywh[:, 2] / 2) * width_scale
        boxes[:, 1] = (xywh[:, 1] - xywh[:, 3] / 2) * height_scale
        boxes[:, 2] = (xywh[:, 0] + xywh[:, 2] / 2) * width_scale
        boxes[:, 3] = (xywh[:, 1] + xywh[:, 3] / 2) * height_scale

    keep: list[int] = []
    for class_id in np.unique(class_ids):
        indices = np.flatnonzero(class_ids == class_id)
        local = _iou_filter(boxes[indices], scores[indices], threshold=0.2)
        keep.extend(int(indices[index]) for index in local)

    results = []
    for index in keep:
        class_id = int(class_ids[index])
        results.append(
            {
                "type": labels[class_id],
                "score": float(scores[index]),
                "bbox": [float(value) for value in boxes[index]],
            }
        )
    return results


def infer_in_worker(
    image_bytes: bytes,
    settings: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run one DeepDoc layout/TSR inference entirely outside the API process."""
    labels = LAYOUT_LABELS
    session = _load_session(settings["model_path"], settings["threads"])
    input_node = session.get_inputs()[0]
    shape = input_node.shape
    input_height = int(shape[2]) if isinstance(shape[2], int) else 640
    input_width = int(shape[3]) if isinstance(shape[3], int) else 640
    tensor, width, height = _preprocess(image_bytes, input_height, input_width)
    output = session.run(None, {input_node.name: tensor})[0]
    return _postprocess_yolo(
        output,
        labels,
        width_scale=width / input_width,
        height_scale=height / input_height,
        threshold=settings["threshold"],
    )
