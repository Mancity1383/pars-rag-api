"""Shared JSONL I/O for evaluation datasets and annotation artifacts."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def load_jsonl_rows(
    path: Path,
    *,
    unique_key: str | None = None,
    require_rows: bool = False,
) -> list[dict[str, Any]]:
    """Load JSON objects while retaining precise file/line diagnostics."""

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            if unique_key is not None:
                value = str(row.get(unique_key) or "")
                if not value or value in seen:
                    raise ValueError(
                        f"Missing/duplicate {unique_key} at {path}:{line_number}"
                    )
                seen.add(value)
            rows.append(row)
    if require_rows and not rows:
        raise ValueError(f"JSONL input is empty: {path}")
    return rows


def write_jsonl_atomic(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write JSONL through a sibling temporary file and atomically replace it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)
