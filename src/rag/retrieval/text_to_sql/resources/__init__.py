"""Resource loader for declarative Text-to-SQL cues and relational synsets."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_RESOURCES_DIR = Path(__file__).parent


@lru_cache(maxsize=1)
def load_relational_synsets() -> list[tuple[str, tuple[str, ...]]]:
    """Load built-in relational seed synsets from JSON resource file."""
    path = _RESOURCES_DIR / "relational_synsets.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    synsets: list[tuple[str, tuple[str, ...]]] = []
    for item in payload.get("synsets", []):
        sid = item.get("synset_id")
        lemmas = item.get("lemmas", [])
        if sid and lemmas:
            synsets.append((sid, tuple(lemmas)))
    return synsets


@lru_cache(maxsize=1)
def load_cue_definitions() -> dict[str, Any]:
    """Load declarative intent cues, operators, and grouping markers from JSON resource file."""
    path = _RESOURCES_DIR / "cue_definitions.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
