"""Optional RAGFlow-compatible PaddleOCR service backend.

Inspired by the Apache-2.0 DeepDoc PaddleOCR parser. The backend is strictly
opt-in, bounded by one deadline, and returns canonical Unstructured elements so
it can participate in the existing PDF quality-gated fallback chain.
"""

import json
import os
import time
from pathlib import Path

import requests
from unstructured.documents.elements import (
    ElementMetadata,
    NarrativeText,
    Table,
    Title,
)

from src.config.index import appConfig
from src.config.logging import get_logger
from src.utils.persian_normalizer import normalize_persian_text

logger = get_logger(__name__)

_TITLE_LABELS = {"title", "doc_title", "paragraph_title", "header"}
_TABLE_LABELS = {"table", "table_body", "table_caption"}


def _deadline_timeout(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("PaddleOCR request deadline exceeded")
    return max(1.0, remaining)


def _submit_and_wait(filename: str) -> dict:
    base_url = appConfig["paddleocr_base_url"]
    if not base_url:
        raise RuntimeError(
            "PADDLEOCR_BASE_URL is not configured; skipping optional backend"
        )
    deadline = time.monotonic() + appConfig["paddleocr_timeout_seconds"]
    headers = {"Client-Platform": "six-figure-rag-api"}
    if appConfig["paddleocr_access_token"]:
        headers["Authorization"] = f"Bearer {appConfig['paddleocr_access_token']}"
    jobs_url = f"{base_url}/api/v2/ocr/jobs"
    optional_payload = {
        "useDocOrientationClassify": True,
        "useDocUnwarping": True,
        "useTextlineOrientation": True,
        "useChartRecognition": True,
        "useTableRecognition": True,
        "formatBlockContent": True,
    }
    with open(filename, "rb") as stream:
        response = requests.post(
            jobs_url,
            data={
                "model": appConfig["paddleocr_model"],
                "optionalPayload": json.dumps(optional_payload),
            },
            files={"file": (Path(filename).name, stream, "application/pdf")},
            headers=headers,
            timeout=_deadline_timeout(deadline),
        )
    response.raise_for_status()
    payload = response.json()
    job_id = payload.get("data", {}).get("jobId") or payload.get("jobId")
    if not job_id:
        raise RuntimeError("PaddleOCR response did not contain a job ID")

    poll_url = f"{jobs_url}/{job_id}"
    interval = 2.0
    while True:
        poll = requests.get(
            poll_url,
            headers=headers,
            timeout=_deadline_timeout(deadline),
        )
        poll.raise_for_status()
        state_payload = poll.json()
        state_data = state_payload.get("data", {})
        state = state_data.get("state") or state_payload.get("state")
        if state == "done":
            break
        if state == "failed":
            raise RuntimeError(
                f"PaddleOCR job failed: {state_data.get('errorMsg', 'unknown')}"
            )
        time.sleep(min(interval, _deadline_timeout(deadline)))
        interval = min(12.0, interval * 1.5)

    result_url = state_data.get("resultJsonUrl") or (
        state_data.get("resultUrl") or {}
    ).get("jsonUrl")
    if not result_url:
        raise RuntimeError("PaddleOCR response did not contain a result URL")
    result = requests.get(
        result_url,
        timeout=_deadline_timeout(deadline),
    )
    result.raise_for_status()
    combined = {"layoutParsingResults": [], "ocrResults": []}
    for raw_line in result.text.splitlines():
        if not raw_line.strip():
            continue
        item = json.loads(raw_line)
        body = item.get("result", item)
        combined["layoutParsingResults"].extend(body.get("layoutParsingResults", []))
        combined["ocrResults"].extend(body.get("ocrResults", []))
    return combined


def _response_to_elements(payload: dict, filename: str) -> list:
    elements = []
    base_name = os.path.basename(filename)
    layout_pages = payload.get("layoutParsingResults") or []
    for page_index, page in enumerate(layout_pages, start=1):
        result = page.get("prunedResult", page)
        blocks = result.get("parsing_res_list") or []
        for block in blocks:
            text = normalize_persian_text(block.get("block_content") or "")
            if not text:
                continue
            # Do not keep markdown image links without their binary payload.
            if text.startswith("![") and "](" in text:
                continue
            label = str(block.get("block_label") or "").lower()
            metadata = ElementMetadata(
                filename=base_name,
                page_number=page_index,
            )
            if label in _TABLE_LABELS:
                table_metadata = ElementMetadata(
                    filename=base_name,
                    page_number=page_index,
                )
                table_metadata.table_extraction_method = "paddleocr-service"
                elements.append(
                    Table(
                        text=text,
                        metadata=table_metadata,
                    )
                )
            elif label in _TITLE_LABELS:
                elements.append(Title(text=text, metadata=metadata))
            else:
                elements.append(NarrativeText(text=text, metadata=metadata))

    if elements:
        return elements
    for page_index, page in enumerate(
        payload.get("ocrResults") or [],
        start=1,
    ):
        result = page.get("prunedResult", page)
        for raw_text in result.get("rec_texts") or []:
            normalized_text = normalize_persian_text(raw_text or "")
            if normalized_text:
                elements.append(
                    NarrativeText(
                        text=normalized_text,
                        metadata=ElementMetadata(
                            filename=base_name,
                            page_number=page_index,
                        ),
                    )
                )
    return elements


def partition_pdf_paddleocr(filename: str) -> list:
    from src.rag.ingestion.element_context import normalize_elements_context

    if appConfig["paddleocr_local_enabled"]:
        import fitz

        from src.rag.ingestion.pdf_partitioning import _paddle_ocr_page

        elements = []
        with fitz.open(filename) as document:
            for page in document:
                elements.extend(_paddle_ocr_page(page))
        if not elements:
            raise RuntimeError("Local PaddleOCR returned no usable elements")
        for el in elements:
            if hasattr(el, "metadata"):
                el.metadata.filename = os.path.basename(filename)
        elements = normalize_elements_context(elements, filename)
        logger.info(
            "paddleocr_local_partition_completed",
            filename=filename,
            element_count=len(elements),
        )
        return elements

    logger.info(
        "paddleocr_partition_started",
        filename=filename,
        model=appConfig["paddleocr_model"],
    )
    payload = _submit_and_wait(filename)
    elements = _response_to_elements(payload, filename)
    if not elements:
        raise RuntimeError("PaddleOCR returned no usable elements")
    elements = normalize_elements_context(elements, filename)
    logger.info(
        "paddleocr_partition_completed",
        filename=filename,
        element_count=len(elements),
    )
    return elements
