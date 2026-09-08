"""Provider-agnostic parsing for structured Text-to-SQL planner responses."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from src.rag.retrieval.text_to_sql.models import TextToSQLPlan

_PLAN_IDENTITY_KEYS = frozenset({"applicability", "intent"})


def _json_objects(text: str) -> list[dict[str, Any]]:
    """Return JSON objects embedded in prose or Markdown, in appearance order."""
    decoder = json.JSONDecoder()
    objects: list[dict[str, Any]] = []
    position = 0
    while position < len(text):
        start = text.find("{", position)
        if start < 0:
            break
        try:
            payload, consumed = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            position = start + 1
            continue
        if isinstance(payload, dict):
            objects.append(payload)
        position = start + max(consumed, 1)
    return objects


def _validate_complete_plan_payload(payload: Any) -> TextToSQLPlan:
    """Reject nested fragments that happen to be valid standalone JSON objects."""

    if not isinstance(payload, dict) or not _PLAN_IDENTITY_KEYS.issubset(payload):
        raise ValueError(
            "Planner JSON is not a complete TextToSQLPlan object "
            "(missing applicability and/or intent)"
        )
    return TextToSQLPlan.model_validate(payload)


def _parse_plan_text(text: str) -> TextToSQLPlan:
    stripped = text.strip().lstrip("\ufeff")
    if not stripped:
        raise ValueError("Planner response is empty")
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        candidates = _json_objects(stripped)
        valid: list[TextToSQLPlan] = []
        for candidate in candidates:
            try:
                valid.append(_validate_complete_plan_payload(candidate))
            except (ValueError, ValidationError):
                continue
        if not valid:
            raise ValueError(
                "Planner response does not contain one complete valid TextToSQLPlan; "
                "the outer JSON may be truncated"
            )
        if len(valid) != 1:
            raise ValueError("Planner response contains multiple complete query plans")
        return valid[0]
    return _validate_complete_plan_payload(payload)


def parse_text_to_sql_plan(response: Any) -> TextToSQLPlan:
    """Normalize LangChain/provider content shapes and validate a semantic plan."""
    if isinstance(response, TextToSQLPlan):
        return response
    if hasattr(response, "content"):
        response = response.content

    if isinstance(response, dict):
        if isinstance(response.get("json"), dict):
            return _validate_complete_plan_payload(response["json"])
        if isinstance(response.get("text"), str):
            return parse_text_to_sql_plan(response["text"])
        if isinstance(response.get("content"), (str, list, dict)):
            return parse_text_to_sql_plan(response["content"])
        return _validate_complete_plan_payload(response)

    if isinstance(response, list):
        text_parts: list[str] = []
        for block in response:
            if isinstance(block, TextToSQLPlan):
                return block
            if isinstance(block, str):
                text_parts.append(block)
                continue
            if not isinstance(block, dict):
                continue
            if isinstance(block.get("json"), dict):
                return _validate_complete_plan_payload(block["json"])
            block_text = block.get("text") or block.get("content")
            if isinstance(block_text, str):
                text_parts.append(block_text)
        if text_parts:
            return parse_text_to_sql_plan("\n".join(text_parts))

    if isinstance(response, (str, bytes, bytearray)):
        text = (
            response if isinstance(response, str) else bytes(response).decode("utf-8")
        )
        return _parse_plan_text(text)

    raise ValueError(
        f"Cannot parse TextToSQLPlan from {type(response).__name__}: {response!r}"
    )
