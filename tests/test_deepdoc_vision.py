import numpy as np
import pytest
from unstructured.documents.elements import ElementMetadata, Image

pytestmark = pytest.mark.unit


def _image(text, encoded, bbox):
    metadata = ElementMetadata(
        page_number=1,
        image_base64=encoded,
        image_mime_type="image/jpeg",
    )
    metadata.bbox = bbox
    return Image(text=text, metadata=metadata)


def test_deepdoc_yolo_postprocess_maps_and_suppresses_duplicates():
    from src.rag.ingestion.deepdoc_vision_worker import (
        LAYOUT_LABELS,
        _postprocess_yolo,
    )

    features = 4 + len(LAYOUT_LABELS)
    output = np.zeros((1, features, 20), dtype=np.float32)
    # Two heavily overlapping "figure" detections. NMS must keep the stronger.
    output[0, 0:4, 0] = [320, 240, 200, 100]
    output[0, 4 + 3, 0] = 0.91
    output[0, 0:4, 1] = [322, 241, 198, 98]
    output[0, 4 + 3, 1] = 0.72

    regions = _postprocess_yolo(
        output,
        LAYOUT_LABELS,
        width_scale=2.0,
        height_scale=2.0,
        threshold=0.35,
    )

    assert len(regions) == 1
    assert regions[0]["type"] == "figure"
    assert regions[0]["score"] > 0.9
    assert regions[0]["bbox"] == [440.0, 380.0, 840.0, 580.0]


def test_deepdoc_end_to_end_output_maps_and_suppresses_duplicates():
    from src.rag.ingestion.deepdoc_vision_worker import (
        LAYOUT_LABELS,
        _postprocess_yolo,
    )

    output = np.zeros((1, 300, 6), dtype=np.float32)
    output[0, 0] = [100, 200, 500, 600, 0.91, 3]
    output[0, 1] = [102, 202, 498, 598, 0.71, 3]

    regions = _postprocess_yolo(
        output,
        LAYOUT_LABELS,
        width_scale=0.5,
        height_scale=0.25,
        threshold=0.35,
    )

    assert regions == [
        {
            "type": "figure",
            "score": pytest.approx(0.91),
            "bbox": [50.0, 50.0, 250.0, 150.0],
        }
    ]


def test_deepdoc_image_preference_removes_internal_crops():
    from src.rag.ingestion.pdf_partitioning import _deduplicate_page_images

    coherent = _image("complete diagram", "Y29oZXJlbnQ=", (10, 10, 500, 500))
    internal_crop = _image("internal crop", "Y3JvcA==", (100, 100, 200, 200))
    separate_photo = _image("separate photo", "cGhvdG8=", (510, 10, 590, 100))

    selected = _deduplicate_page_images(
        [coherent],
        [internal_crop, separate_photo],
    )

    assert [element.text for element in selected] == [
        "complete diagram",
        "separate photo",
    ]


def test_missing_deepdoc_model_is_a_safe_noop(monkeypatch, tmp_path):
    from src.config.index import appConfig
    from src.rag.ingestion.deepdoc_vision import DeepDocVision

    monkeypatch.setitem(appConfig, "deepdoc_vision_enabled", True)
    monkeypatch.setitem(appConfig, "deepdoc_vision_model_dir", str(tmp_path))
    backend = DeepDocVision()

    assert not backend.available()
    assert backend.analyze(b"not-an-image") == []
    assert backend._executor is None
    backend.close()
