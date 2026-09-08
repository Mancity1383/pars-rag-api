"""Language-neutral utilities for bounded code fragments."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from src.rag.ingestion.code_chunk_models import CodeSegment

CountTokens = Callable[[str], int]

_FENCE = re.compile(
    r"^\s*```(?P<language>[A-Za-z0-9_+.#-]*)\s*\n(?P<body>.*)\n```\s*$",
    re.DOTALL,
)


def unwrap_code_fence(text: str) -> tuple[str, str | None, int]:
    """Return fenced content, optional language hint, and removed line count."""

    match = _FENCE.match(text or "")
    if not match:
        return text or "", None, 0
    return match.group("body"), (match.group("language") or None), 1


def unique(values: Iterable[str], *, limit: int = 64) -> list[str]:
    """Return stable, non-empty, bounded unique strings."""

    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = str(value or "").strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
        if len(result) >= limit:
            break
    return result


def fit_text_to_budget(text: str, max_tokens: int, count_tokens: CountTokens) -> str:
    """Return the longest character prefix that fits the token ceiling."""

    if count_tokens(text) <= max_tokens:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if count_tokens(text[:middle]) <= max_tokens:
            low = middle
        else:
            high = middle - 1
    return text[: max(1, low)]


def split_text_bounded(
    text: str,
    *,
    start_line: int,
    max_tokens: int,
    count_tokens: CountTokens,
) -> list[tuple[str, int, int]]:
    """Greedily split code on lines, then characters, with exact line spans."""

    max_tokens = max(1, int(max_tokens))
    if count_tokens(text) <= max_tokens:
        return [(text, start_line, start_line + max(0, text.count("\n")))]

    pieces: list[tuple[str, int, int]] = []
    lines = text.splitlines(keepends=True) or [text]
    buffer: list[str] = []
    buffer_start = start_line
    current_line = start_line

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        value = "".join(buffer).rstrip()
        if value:
            pieces.append(
                (value, buffer_start, buffer_start + max(0, value.count("\n")))
            )
        buffer = []

    for line in lines:
        candidate = "".join([*buffer, line])
        if buffer and count_tokens(candidate) > max_tokens:
            flush()
            buffer_start = current_line

        if count_tokens(line) <= max_tokens:
            buffer.append(line)
        else:
            flush()
            remainder = line
            fragment_line = current_line
            while remainder:
                prefix = fit_text_to_budget(remainder, max_tokens, count_tokens)
                if not prefix:
                    prefix = remainder[0]
                pieces.append(
                    (
                        prefix.rstrip(),
                        fragment_line,
                        fragment_line + max(0, prefix.count("\n")),
                    )
                )
                fragment_line += prefix.count("\n")
                remainder = remainder[len(prefix) :]
            buffer_start = current_line + line.count("\n")
        current_line += line.count("\n")
    flush()
    return [piece for piece in pieces if piece[0]]


def make_fallback_segments(
    text: str,
    *,
    language: str,
    symbol: str,
    max_tokens: int,
    count_tokens: CountTokens,
    start_line: int = 1,
    parse_status: str = "fallback",
    context: str | None = None,
) -> list[CodeSegment]:
    """Create guaranteed-bounded line fragments when structural parsing fails."""

    pieces = split_text_bounded(
        text,
        start_line=start_line,
        max_tokens=max_tokens,
        count_tokens=count_tokens,
    )
    total = len(pieces)
    return [
        CodeSegment(
            symbol=symbol if total == 1 else f"{symbol}#fragment-{index + 1}",
            node_type="Module" if total == 1 else "TextFragment",
            code=code,
            start_line=piece_start,
            end_line=piece_end,
            language=language,
            code_context=context,
            structural_path=[symbol],
            parse_status=parse_status,
            is_fallback=True,
            fragment_index=index,
            fragment_count=total,
        )
        for index, (code, piece_start, piece_end) in enumerate(pieces)
    ]


def finalize_fragments(segments: list[CodeSegment]) -> list[CodeSegment]:
    """Assign stable fragment ordinals per structural symbol."""

    groups: dict[tuple[str, tuple[str, ...]], list[CodeSegment]] = {}
    for segment in segments:
        key = (segment.symbol.split("#fragment-")[0], tuple(segment.structural_path))
        groups.setdefault(key, []).append(segment)
    for group in groups.values():
        for index, segment in enumerate(group):
            segment.fragment_index = index
            segment.fragment_count = len(group)
    return segments
