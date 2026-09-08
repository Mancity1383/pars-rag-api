"""Token-window, overlap, and bounded text rendering helpers."""

import re
from bisect import bisect_right
from dataclasses import dataclass

from src.config.index import appConfig
from src.rag.ingestion.element_context import parse_caption
from src.utils.persian_normalizer import normalize_persian_text, normalize_unicode_text

_CODE_PATTERN = re.compile(
    r"```|(?:^|\n)(?: {4}|\t)\S|"
    r"(?mi:^\s*(?:"
    r"def\s+[A-Za-z_]\w*\s*\(|"
    r"class\s+[A-Za-z_]\w*(?:\s*\([^)]*\))?\s*:|"
    r"function\s+[A-Za-z_$]\w*\s*\(|"
    r"from\s+[\w.]+\s+import\s+|"
    r"import\s+[\w.]+|"
    r"SELECT\s+.+\s+FROM\s+|"
    r"INSERT\s+INTO\s+|"
    r"UPDATE\s+\S+\s+SET\s+|"
    r"CREATE\s+TABLE\s+"
    r"))|"
    r"\b[A-Za-z_]\w*\s*=\s*[\w.]+(?:\(|\[)?|"
    r"^\s*\d+\s*(?:#|=|[A-Za-z_]\w*\s*=)",
    re.MULTILINE,
)
_SENTENCE_BOUNDARY = re.compile(
    r"""
    (?:
        # A full stop is terminal only when it is not the decimal separator.
        # Requiring whitespace/end below also prevents splitting file names,
        # domains, dotted identifiers, and most abbreviations.
        \.(?!\d)
        | \.{2,}                   # ASCII ellipsis
        | …+                     # Unicode ellipsis
        | [!?؟۔]+              # Latin/Persian/Arabic terminators
        | [。！？]+              # CJK/full-width terminators
    )
    [\"'»›”’)\]\}】）]*       # trailing quotes/brackets
    (?=[\s\u00a0\u200b\u202f]|$)      # real boundary, not punctuation in a token
    |
    (?:\r?\n[\t \u00a0\u200b\u202f]*){2,}  # blank-line paragraph boundary
    |
    [\u2028\u2029]+                 # Unicode line/paragraph separators
    """,
    re.VERBOSE,
)
_CODE_OCR_ARTIFACTS = re.compile(r"[�↪→]+")
_TABLE_ROW_LINE = re.compile(r"^\[ROW\s+[^\]]+\]\s*", re.IGNORECASE)


def _bounded_overlap(max_tokens: int, overlap_tokens: int) -> int:
    """Keep overlap useful while guaranteeing forward progress."""

    safe_max = max(1, int(max_tokens))
    return max(0, min(int(overlap_tokens), safe_max // 2))


def _get_chunk_policy(
    content_type: str, default_max_tokens: int = 384, default_overlap: int = 64
) -> dict:
    """Return max_tokens and overlap_tokens for a content type, respecting caller constraints."""
    policies = appConfig.get("chunk_policies", {})
    if content_type in policies:
        policy = policies[content_type]
        type_max_tokens = max(1, min(default_max_tokens, policy["max_tokens"]))
        return {
            "max_tokens": type_max_tokens,
            "overlap_tokens": _bounded_overlap(
                type_max_tokens,
                min(default_overlap, policy["overlap_tokens"]),
            ),
        }
    safe_max_tokens = max(1, int(default_max_tokens))
    return {
        "max_tokens": safe_max_tokens,
        "overlap_tokens": _bounded_overlap(safe_max_tokens, default_overlap),
    }


def classify_element(element):
    element_type = type(element).__name__.lower()
    text = _CODE_OCR_ARTIFACTS.sub(
        "",
        getattr(element, "text", "") or "",
    )
    if element_type == "table":
        return "table"
    if element_type == "image":
        return "image"
    if (
        element_type == "figurecaption"
        or getattr(getattr(element, "metadata", None), "is_caption", False)
        or parse_caption(text) is not None
    ):
        # Captions are structural evidence for a visual/table, not section
        # headings. Orphan captions remain ordinary text below.
        return "text"
    if (
        element_type in {"title", "header"}
        or getattr(getattr(element, "metadata", None), "heading_level", None)
        is not None
    ):
        return "title"
    if _CODE_PATTERN.search(text):
        return "code"
    if ":" in text and "\n" in text and len(text.splitlines()) >= 3:
        return "structured"
    return "text"


def _token_offsets(tokenizer, text):
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        # Long source elements are intentionally measured before they are
        # split. Suppress the model-length warning: no model inference occurs
        # here and the complete offsets are required for lossless chunking.
        verbose=False,
    )
    offsets = encoded.get("offset_mapping", [])
    return [tuple(offset) for offset in offsets if offset[1] > offset[0]]


def count_tokens(tokenizer, text):
    return len(_token_offsets(tokenizer, text))


def _choose_semantic_end(text, start_char, hard_end_char, minimum_end_char):
    # Search the original string rather than a truncated substring. Otherwise,
    # the artificial end of ``search_region`` can satisfy the regex's ``$``
    # assertion and turn punctuation inside a token into a false boundary.
    candidates = []
    for match in _SENTENCE_BOUNDARY.finditer(text, start_char):
        if match.end() > hard_end_char:
            break
        if match.end() >= minimum_end_char:
            candidates.append(match.end())
    return candidates[-1] if candidates else hard_end_char


def _is_word_character(value: str) -> bool:
    return bool(value) and (value.isalnum() or value in {"_", "\u200c"})


def _is_word_boundary(text: str, position: int) -> bool:
    return (
        position <= 0
        or position >= len(text)
        or not (
            _is_word_character(text[position - 1])
            and _is_word_character(text[position])
        )
    )


def _snap_start_to_word_boundary(text: str, position: int) -> int:
    """Move a subword offset to the beginning of its complete word."""

    position = max(0, min(len(text), position))
    while position > 0 and not _is_word_boundary(text, position):
        position -= 1
    return position


def _snap_end_to_word_boundary(text: str, position: int, minimum: int) -> int:
    """Move a subword end to the preceding complete-word boundary."""

    position = max(minimum, min(len(text), position))
    candidate = position
    while candidate > minimum and not _is_word_boundary(text, candidate):
        candidate -= 1
    return candidate if candidate > minimum else position


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _fit_end_to_token_budget(
    tokenizer,
    text: str,
    start: int,
    end: int,
    max_tokens: int,
) -> tuple[int, int]:
    """Re-tokenize a slice and shrink it until the hard limit is true."""

    start, end = _trim_span(text, start, end)
    while start < end:
        piece_offsets = _token_offsets(tokenizer, text[start:end])
        if len(piece_offsets) <= max_tokens:
            return start, end
        hard_end = start + piece_offsets[max_tokens - 1][1]
        safe_end = _snap_end_to_word_boundary(text, hard_end, start)
        if safe_end >= end:
            safe_end = hard_end
        if safe_end <= start:
            # A single very long identifier may have no word boundary inside
            # the budget. In that unavoidable case, retain the tokenizer edge.
            safe_end = hard_end
        end = safe_end
        start, end = _trim_span(text, start, end)
    return start, end


def _bounded_suffix(text: str, token_budget: int, tokenizer) -> str:
    """Return the longest exact suffix inside a strict token budget."""

    text = str(text or "").strip()
    if not text or token_budget <= 0:
        return ""
    offsets = _token_offsets(tokenizer, text)
    if len(offsets) <= token_budget:
        return text

    first_index = max(0, len(offsets) - token_budget)
    # Prefer a complete-word suffix. Moving forward is safe because the token
    # count can only become smaller.
    for index in range(first_index, len(offsets)):
        start = _snap_start_to_word_boundary(text, offsets[index][0])
        suffix = text[start:].strip()
        if suffix and count_tokens(tokenizer, suffix) <= token_budget:
            return suffix

    # Only a word longer than the entire budget reaches this fallback.
    for index in range(first_index, len(offsets)):
        suffix = text[offsets[index][0] :].strip()
        if suffix and count_tokens(tokenizer, suffix) <= token_budget:
            return suffix
    return ""


def _bounded_prefix(text: str, token_budget: int, tokenizer) -> str:
    """Return the longest exact prefix inside a strict token budget."""

    text = str(text or "").strip()
    if not text or token_budget <= 0:
        return ""
    offsets = _token_offsets(tokenizer, text)
    if not offsets or len(offsets) <= token_budget:
        return text
    last_index = min(token_budget - 1, len(offsets) - 1)
    for index in range(last_index, -1, -1):
        end = offsets[index][1]
        while (
            end > 0
            and end < len(text)
            and _is_word_character(text[end - 1])
            and _is_word_character(text[end])
        ):
            end -= 1
        prefix = text[:end].strip()
        if prefix and count_tokens(tokenizer, prefix) <= token_budget:
            return prefix
    return ""


def compose_embedding_content(
    *,
    base_text: str,
    enrichment_text: str,
    tokenizer,
    max_sequence_tokens: int,
    prefix_reserve_tokens: int = 8,
    max_enrichment_fraction: float = 0.25,
) -> str:
    """Compose enrichment plus evidence without exceeding encoder capacity.

    Generated enrichment is capped at one quarter of the usable window. The
    original chunk representation receives the remaining budget, preventing a
    long summary or hypothetical questions from truncating most source evidence.
    A small reserve covers model-specific prefixes applied by the embedding
    service after this function and any tokenizer special tokens.
    """

    base_text = str(base_text or "").strip()
    enrichment_text = str(enrichment_text or "").strip()
    try:
        special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
    except (AttributeError, TypeError, ValueError):
        special_tokens = 2
    usable = max(
        1,
        int(max_sequence_tokens)
        - max(0, special_tokens)
        - max(0, int(prefix_reserve_tokens)),
    )
    base_count = count_tokens(tokenizer, base_text)
    enrichment_count = count_tokens(tokenizer, enrichment_text)
    # Tokenizers used by lightweight tests may not expose offset mappings. In
    # that case preserve the former behavior instead of guessing character/token
    # ratios; production tokenizers provide exact offsets.
    if (base_text and base_count == 0) or (enrichment_text and enrichment_count == 0):
        return (
            f"{enrichment_text}\n\n{base_text}".strip()
            if enrichment_text
            else base_text
        )
    separator_tokens = count_tokens(tokenizer, "\n\n") if enrichment_text else 0
    if base_count + enrichment_count + separator_tokens <= usable:
        return (
            f"{enrichment_text}\n\n{base_text}".strip()
            if enrichment_text
            else base_text
        )

    fraction = min(0.4, max(0.0, float(max_enrichment_fraction)))
    enrichment_budget = min(enrichment_count, int(usable * fraction))
    base_budget = max(1, usable - enrichment_budget - separator_tokens)
    bounded_base = _bounded_prefix(base_text, base_budget, tokenizer)
    unused_base_budget = max(0, base_budget - count_tokens(tokenizer, bounded_base))
    bounded_enrichment = _bounded_prefix(
        enrichment_text,
        enrichment_budget + unused_base_budget,
        tokenizer,
    )
    result = (
        f"{bounded_enrichment}\n\n{bounded_base}".strip()
        if bounded_enrichment
        else bounded_base
    )
    # Defensive final bound for tokenizers whose newline handling differs from
    # the standalone separator measurement.
    if count_tokens(tokenizer, result) > usable:
        result = _bounded_prefix(result, usable, tokenizer)
    return result


def _get_sentence_overlap(
    text: str, overlap_tokens: int, tokenizer, max_sentences: int = 3
) -> str:
    """Extract up to max_sentences ending sentences fitting within overlap_tokens."""
    if not text or overlap_tokens <= 0:
        return ""
    text = str(text).strip()
    matches = list(_SENTENCE_BOUNDARY.finditer(text))
    sentences: list[tuple[int, int]] = []
    last_end = 0
    for match in matches:
        start, end = _trim_span(text, last_end, match.end())
        if start < end:
            sentences.append((start, end))
        last_end = match.end()
    if last_end < len(text):
        start, end = _trim_span(text, last_end, len(text))
        if start < end:
            sentences.append((start, end))

    if not sentences:
        return _bounded_suffix(text, overlap_tokens, tokenizer)

    max_sentences_cfg = appConfig.get("overlap_sentences", max_sentences)
    best = ""
    for sentence_count in range(1, min(max_sentences_cfg, len(sentences)) + 1):
        candidate = text[sentences[-sentence_count][0] :].strip()
        if count_tokens(tokenizer, candidate) > overlap_tokens:
            break
        best = candidate
    return best or _bounded_suffix(text, overlap_tokens, tokenizer)


@dataclass(frozen=True, slots=True)
class TextChunkWindow:
    """One normalized text window and its exact incoming-overlap span."""

    text: str
    start_char: int
    end_char: int
    overlap_prefix: str = ""
    overlap_tokens: int = 0


def split_text_with_spans(tokenizer, text, max_tokens, overlap_tokens):
    """Split text losslessly with word-safe boundaries and overlap provenance."""

    text = normalize_persian_text(text)
    max_tokens = max(1, int(max_tokens))
    overlap_tokens = _bounded_overlap(max_tokens, overlap_tokens)
    offsets = _token_offsets(tokenizer, text)
    if not offsets:
        return []
    if len(offsets) <= max_tokens:
        start, end = _trim_span(text, 0, len(text))
        return [TextChunkWindow(text[start:end], start, end)] if start < end else []

    pieces: list[TextChunkWindow] = []
    token_ends = [offset[1] for offset in offsets]
    start_token = 0
    forced_start_char: int | None = None

    while start_token < len(offsets):
        raw_start_char = (
            forced_start_char
            if forced_start_char is not None
            else offsets[start_token][0]
        )
        start_char = _snap_start_to_word_boundary(text, raw_start_char)
        if pieces and start_char <= pieces[-1].start_char:
            start_char = raw_start_char

        hard_end_token = min(len(offsets), start_token + max_tokens)
        hard_end_char = offsets[hard_end_token - 1][1]
        minimum_token = min(
            hard_end_token - 1,
            start_token + max(1, int(max_tokens * 0.65)),
        )
        minimum_end_char = offsets[minimum_token][1]
        semantic_end_char = _choose_semantic_end(
            text,
            start_char,
            hard_end_char,
            minimum_end_char,
        )
        if semantic_end_char == hard_end_char and not _is_word_boundary(
            text, semantic_end_char
        ):
            for token_index in range(hard_end_token - 1, minimum_token - 1, -1):
                candidate_end = offsets[token_index][1]
                if _is_word_boundary(text, candidate_end):
                    semantic_end_char = candidate_end
                    break

        piece_start, piece_end = _fit_end_to_token_budget(
            tokenizer,
            text,
            start_char,
            semantic_end_char,
            max_tokens,
        )
        if piece_start >= piece_end:
            break

        overlap_prefix = ""
        if pieces and piece_start < pieces[-1].end_char:
            overlap_end = min(piece_end, pieces[-1].end_char)
            overlap_prefix = text[piece_start:overlap_end].strip()
        piece_text = text[piece_start:piece_end]
        pieces.append(
            TextChunkWindow(
                text=piece_text,
                start_char=piece_start,
                end_char=piece_end,
                overlap_prefix=overlap_prefix,
                overlap_tokens=(
                    count_tokens(tokenizer, overlap_prefix) if overlap_prefix else 0
                ),
            )
        )

        next_token = bisect_right(token_ends, piece_end)
        if next_token >= len(offsets):
            break
        candidate_token = max(start_token + 1, next_token - overlap_tokens)
        candidate_token = min(candidate_token, len(offsets) - 1)
        candidate_start = _snap_start_to_word_boundary(
            text, offsets[candidate_token][0]
        )
        if candidate_start <= piece_start:
            candidate_start = offsets[candidate_token][0]
        while candidate_start <= piece_start and candidate_token + 1 < len(offsets):
            candidate_token += 1
            candidate_start = offsets[candidate_token][0]
        if candidate_start <= piece_start:
            break
        start_token = bisect_right(token_ends, candidate_start)
        forced_start_char = candidate_start

    return pieces


def split_text_by_tokens(tokenizer, text, max_tokens, overlap_tokens):
    return [
        piece.text
        for piece in split_text_with_spans(
            tokenizer,
            text,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
    ]


def split_table_by_rows(tokenizer, text, max_tokens):
    """
    Split serialized tables only between records.

    Row-aware serializers emit one ``[ROW n]`` record per line. Generic token
    windows could detach the row marker and leading fields from an identifier
    near the end of that row. Ordinary records stay atomic; if a single record
    exceeds the hard limit, its row marker is repeated on every fragment.
    """
    text = normalize_persian_text(text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    first_row = next(
        (index for index, line in enumerate(lines) if _TABLE_ROW_LINE.match(line)),
        None,
    )
    if first_row is None:
        return split_text_by_tokens(
            tokenizer,
            text,
            max_tokens=max_tokens,
            overlap_tokens=0,
        )

    table_prefix = "\n".join(lines[:first_row]).strip()
    rows = lines[first_row:]
    pieces = []
    current_rows = []

    def render(candidate_rows):
        parts = [table_prefix] if table_prefix else []
        parts.extend(candidate_rows)
        return "\n".join(parts).strip()

    def flush():
        nonlocal current_rows
        if current_rows:
            pieces.append(render(current_rows))
            current_rows = []

    for row in rows:
        candidate = render(current_rows + [row])
        if count_tokens(tokenizer, candidate) <= max_tokens:
            current_rows.append(row)
            continue

        flush()
        if count_tokens(tokenizer, render([row])) <= max_tokens:
            current_rows = [row]
            continue

        marker_match = _TABLE_ROW_LINE.match(row)
        marker = marker_match.group(0).strip() if marker_match else "[ROW]"
        row_body = row[marker_match.end() :].strip() if marker_match else row
        fixed_prefix = render([marker])
        available_tokens = max(
            1,
            max_tokens - count_tokens(tokenizer, fixed_prefix) - 1,
        )
        for fragment in split_text_by_tokens(
            tokenizer,
            row_body,
            max_tokens=available_tokens,
            overlap_tokens=0,
        ):
            pieces.append(render([f"{marker} {fragment}".strip()]))

    flush()
    return pieces


def truncate_visual_text_by_tokens(tokenizer, text, max_tokens):
    """Bound image OCR text without duplicating the underlying image payload."""
    text = normalize_persian_text(text)
    offsets = _token_offsets(tokenizer, text)
    if len(offsets) <= max_tokens:
        return text
    usable_tokens = max(2, max_tokens - 2)
    head_tokens = max(1, int(usable_tokens * 0.65))
    tail_tokens = max(1, usable_tokens - head_tokens)
    head = text[: offsets[head_tokens - 1][1]].strip()
    tail = text[offsets[-tail_tokens][0] :].strip()
    return f"{head}\n[…]\n{tail}"


def clean_extracted_code(text):
    """Remove OCR line-number/arrow debris without rewriting code semantics."""
    cleaned_lines = []
    raw_text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    for raw_line in raw_text.splitlines():
        # Normalize each line's content independently and restore its original
        # indentation.  The prose normalizer intentionally removes whitespace
        # around newlines, which must never be applied to indentation-sensitive
        # source code as one complete string.
        indent_match = re.match(r"^[ \t]*", raw_line)
        indent = indent_match.group(0) if indent_match else ""
        # Code may legally contain mixed-script identifiers and string values.
        # The Persian prose normalizer inserts cross-script spaces, so use the
        # conservative Unicode-only form here to avoid changing semantics.
        body = normalize_unicode_text(raw_line[len(indent) :])
        normalized_line = f"{indent}{body}" if body else ""
        # Leading whitespace is syntax in Python (and useful formatting in SQL),
        # so only trim the right edge.  The former per-line ``strip()`` silently
        # turned valid function bodies into invalid top-level statements.
        line = _CODE_OCR_ARTIFACTS.sub("", normalized_line).rstrip()
        if re.fullmatch(r"\s*\d+\s*", line):
            continue
        line = re.sub(
            r"^(?P<indent>\s*)\d+\s*(?=(?:#|=|[A-Za-z_]))",
            r"\g<indent>",
            line,
        )
        if line.lstrip().startswith("="):
            continue
        if line.strip():
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()
