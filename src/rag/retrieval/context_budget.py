"""Pure final-context budget selection shared by retrieval and simulations."""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Callable, Iterable
from typing import Any

from src.config.logging import get_logger
from src.rag.retrieval.context_builder import context_payload_for_budget

logger = get_logger(__name__)


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _context_overhead_multipliers(chunk: dict[str, Any]) -> tuple[int, int, int]:
    """Return source-header surfaces, visual count, and payload surfaces."""

    original = _mapping(chunk.get("original_content"))
    relational_sources = [
        source
        for source in _list(original.get("relational_citations"))
        if isinstance(source, dict) and source.get("document_id")
    ]
    source_keys = {
        (
            str(source.get("document_id")),
            str(source.get("page")),
            str(source.get("sheet")),
            str(source.get("row") or source.get("row_ranges")),
        )
        for source in relational_sources
    }
    source_count = max(1, len(source_keys))

    images = {
        value.strip()
        for value in _list(original.get("images"))
        if isinstance(value, str) and value.strip()
    }
    image_count = len(images)
    table_count = sum(
        table is not None for table in _list(original.get("tables"))
    )
    # Headers are repeated for the text block, each independently rendered
    # table, and each image-to-source marker. This is a conservative upper
    # bound; downstream deduplication may make the actual prompt smaller.
    surface_count = max(1, 1 + table_count + image_count)
    return source_count, image_count, surface_count


def default_context_token_count(text: str) -> int:
    """Estimate chat tokens using script-aware runs when no tokenizer exists.

    Counting every non-ASCII code point as one token wastes roughly half of a
    Persian context window for common subword tokenizers.  This deterministic
    fallback instead prices Persian/Arabic runs at two characters per token,
    Latin runs at four, numeric runs at three, and keeps conservative costs for
    CJK, emoji, and symbols.  A deployment safety factor is applied separately
    by :func:`apply_context_token_budget`.
    """

    value = str(text or "")
    if not value:
        return 0

    def character_class(character: str) -> str:
        codepoint = ord(character)
        if character.isspace():
            return "space"
        if character.isdigit() or character in ".,%٫٬٪+-":
            return "number"
        if character.isascii() and (character.isalpha() or character == "_"):
            return "latin"
        if (
            0x0600 <= codepoint <= 0x06FF
            or 0x0750 <= codepoint <= 0x077F
            or 0x08A0 <= codepoint <= 0x08FF
            or codepoint == 0x200C
        ):
            return "arabic"
        if (
            0x3400 <= codepoint <= 0x4DBF
            or 0x4E00 <= codepoint <= 0x9FFF
            or 0x3040 <= codepoint <= 0x30FF
            or 0xAC00 <= codepoint <= 0xD7AF
        ):
            return "cjk"
        if unicodedata.category(character).startswith(("P", "S")):
            return "symbol"
        return "other"

    costs = {
        "number": 3,
        "latin": 4,
        "arabic": 2,
        "symbol": 2,
    }
    estimated = 0
    position = 0
    while position < len(value):
        run_class = character_class(value[position])
        end = position + 1
        while end < len(value) and character_class(value[end]) == run_class:
            end += 1
        run = value[position:end]
        if run_class == "space":
            # Modern subword tokenizers normally absorb an isolated separator
            # into the following token.  Reserve only for long whitespace runs.
            estimated += len(run) // 8
        elif run_class == "cjk":
            estimated += len(run)
        elif run_class == "other":
            estimated += math.ceil(len(run.encode("utf-8")) / 3)
        else:
            estimated += math.ceil(len(run) / costs[run_class])
        position = end
    return max(1, estimated)


def apply_context_token_budget(
    chunks: Iterable[dict[str, Any]] | None,
    *,
    max_total_chunks: int = 24,
    token_budget: int = 8192,
    framing_token_reserve: int = 128,
    image_token_reserve: int = 1024,
    safety_factor: float = 1.10,
    token_counter: Callable[[str], int] | None = None,
) -> list[dict[str, Any]]:
    """Select strongest contexts under strict chunk and evidence-token budgets."""

    try:
        safe_total = max(0, int(max_total_chunks))
        safe_budget = max(1, int(token_budget))
        safe_framing_reserve = max(0, int(framing_token_reserve))
        safe_image_reserve = max(0, int(image_token_reserve))
        safe_safety_factor = min(1.5, max(1.0, float(safety_factor)))
    except (TypeError, ValueError):
        logger.warning("invalid_context_budget_rejected")
        return []
    candidates = list(chunks or [])
    if not candidates or safe_total == 0:
        return []

    count_tokens = token_counter or default_context_token_count

    def priority(position_chunk: tuple[int, dict[str, Any]]) -> tuple[int, int, int]:
        position, chunk = position_chunk
        try:
            rank = int(
                chunk.get("_parent_rank", chunk.get("_retrieval_rank", position))
            )
        except (TypeError, ValueError):
            rank = position
        is_expansion = bool(
            chunk.get("_is_neighbor") or chunk.get("_is_context_group_member")
        )
        return rank, int(is_expansion), position

    selected_positions: set[int] = set()
    used_tokens = 0
    for position, chunk in sorted(enumerate(candidates), key=priority):
        if len(selected_positions) >= safe_total:
            break
        payload = context_payload_for_budget(chunk)
        source_count, image_count, surface_count = _context_overhead_multipliers(
            chunk
        )
        try:
            payload_tokens = max(1, math.ceil(count_tokens(payload) * safe_safety_factor))
        except (TypeError, ValueError, AttributeError):
            payload_tokens = math.ceil(
                default_context_token_count(payload) * safe_safety_factor
            )
        chunk_tokens = (
            payload_tokens
            + safe_framing_reserve * source_count * surface_count
            + safe_image_reserve * image_count
        )
        if used_tokens + chunk_tokens > safe_budget:
            continue
        selected_positions.add(position)
        used_tokens += chunk_tokens
        chunk["_context_token_count"] = chunk_tokens

    return [
        chunk
        for position, chunk in enumerate(candidates)
        if position in selected_positions
    ]


__all__ = ["apply_context_token_budget", "default_context_token_count"]
