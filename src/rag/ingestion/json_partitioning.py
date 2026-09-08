"""JSON partitioning utilities."""

import json
import os
import re

from unstructured.documents.elements import (
    ElementMetadata,
    NarrativeText,
    Text,
)

from src.config.logging import get_logger
from src.rag.ingestion.text_partitioning import partition_plain_text_file
from src.utils.persian_normalizer import normalize_persian_text

try:
    from unstructured.partition.json import partition_json
except ImportError:
    partition_json = None

logger = get_logger(__name__)


def _flatten_json_value(value, prefix=""):
    """Convert arbitrary nested JSON into stable, searchable key-path lines."""
    lines = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            lines.extend(_flatten_json_value(child, child_prefix))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            child_prefix = f"{prefix}[{index}]" if prefix else f"[{index}]"
            lines.extend(_flatten_json_value(child, child_prefix))
    elif value is not None:
        rendered = (
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        )
        lines.append(f"{prefix}: {rendered}" if prefix else str(rendered))
    return lines


def _json_record_to_text(value):
    return normalize_persian_text("\n".join(_flatten_json_value(value)))


def partition_json_file(filename: str):
    """
    Partition JSON document based on file contents.
    Supports unstructured-schema exported JSON files, Q&A datasets, and arbitrary JSON objects/arrays.
    """
    try:
        with open(filename, encoding="utf-8-sig") as f:
            raw_content = f.read()
    except UnicodeDecodeError:
        from charset_normalizer import from_path

        detected = from_path(filename).best()
        if detected is None:
            raise ValueError(
                f"Could not determine JSON encoding for {filename}"
            ) from None
        raw_content = str(detected)
        logger.warning(
            "json_non_utf8_encoding_detected",
            filename=filename,
            encoding=detected.encoding,
        )

    # Attempt to load JSON, with regex cleanup for trailing commas if standard load fails
    try:
        data = json.loads(raw_content)
    except Exception:
        try:
            cleaned = re.sub(r",\s*([\]}])", r"\1", raw_content)
            data = json.loads(cleaned)
        except Exception:
            # Preserve invalid JSON as searchable text without depending on
            # Unstructured's optional spaCy sentence model.
            return partition_plain_text_file(filename)

    # Check if this is an unstructured-native exported JSON file (list of dicts with 'type' and 'element_id'/'text')
    is_unstructured_export = False
    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
        if "type" in data[0] and ("element_id" in data[0] or "text" in data[0]):
            is_unstructured_export = True

    if is_unstructured_export and partition_json is not None:
        try:
            elements = partition_json(filename=filename)
            if elements:
                return elements
        except Exception:
            pass

    # Fast structured parsing for custom JSON datasets / arrays / objects
    elements = []
    base_name = os.path.basename(filename)

    if isinstance(data, list):
        for idx, item in enumerate(data):
            text_content = _json_record_to_text(item)
            if text_content:
                element_type = NarrativeText if isinstance(item, dict) else Text
                elements.append(
                    element_type(
                        text=text_content,
                        metadata=ElementMetadata(
                            filename=base_name,
                            page_number=idx + 1,
                        ),
                    )
                )
    elif isinstance(data, dict):
        text_content = _json_record_to_text(data)
        if text_content:
            elements.append(
                Text(
                    text=text_content,
                    metadata=ElementMetadata(filename=base_name, page_number=1),
                )
            )
    else:
        text_content = _json_record_to_text(data)
        if text_content:
            elements.append(
                Text(
                    text=text_content,
                    metadata=ElementMetadata(filename=base_name, page_number=1),
                )
            )

    return elements
