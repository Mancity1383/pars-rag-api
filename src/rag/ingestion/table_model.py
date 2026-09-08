"""Data model shared by table parsing and canonicalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

CANONICAL_TABLE_VERSION = "1.0"
MISSING_CELL_MARKER = "[MISSING]"


@dataclass
class CanonicalTable:
    text: str
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    title: str = ""
    group_headers: list[str] = field(default_factory=list)
    source_format: str = "unknown"

    def profile(self) -> dict[str, Any]:
        return {
            "row_count": len(self.rows),
            "column_count": len(self.headers),
            "headers": self.headers,
            "group_headers": self.group_headers,
            "source_format": self.source_format,
            "canonical_version": CANONICAL_TABLE_VERSION,
        }
