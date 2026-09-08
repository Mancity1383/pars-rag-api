"""Public API serialization that hides local persistence implementation fields."""

from typing import Any

_INTERNAL_FIELDS = {"clerk_id", "s3_key", "agent_type", "edited_by"}


def public_value(value: Any) -> Any:
    """Recursively remove legacy owner/storage fields from API payloads."""

    if isinstance(value, dict):
        return {
            key: public_value(item)
            for key, item in value.items()
            if key not in _INTERNAL_FIELDS
        }
    if isinstance(value, list):
        return [public_value(item) for item in value]
    if isinstance(value, tuple):
        return [public_value(item) for item in value]
    return value


def public_record(record: dict[str, Any]) -> dict[str, Any]:
    return public_value(record)


def public_records(records: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    return public_value(records or [])
