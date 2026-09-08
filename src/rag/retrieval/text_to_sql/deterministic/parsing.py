"""Explicit syntax parsing for deterministic Text-to-SQL planning."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from typing import Sequence, TypeAlias

import regex as re

from src.rag.retrieval.text_to_sql.deterministic.cues import (
    LIMIT_PREFIX_PATTERN,
    LIMIT_TARGET_PATTERN,
    get_planner_cues,
)
from src.rag.retrieval.text_to_sql.deterministic.dates import (
    date_expressions,
    explicit_date_range,
    strip_date_expressions,
)
from src.rag.retrieval.text_to_sql.deterministic.numeric import (
    normalize_number_phrases,
)
from src.rag.retrieval.text_to_sql.deterministic.semantics import (
    contains_cue,
    expanded_cue_terms,
    literal_spans,
    semantic_normalize,
)
from src.rag.retrieval.text_to_sql.models import SpreadsheetSource
from src.rag.retrieval.text_to_sql.sql_policy import _NUMBER_WORDS

Comparison: TypeAlias = tuple[str, str, str | None]
DateRange: TypeAlias = tuple[str, str]


def explicit_order_direction(query: str) -> str | None:
    directions = order_direction_candidates(query)
    return next(iter(directions)) if len(directions) == 1 else None


def order_direction_candidates(
    query: str,
    *,
    include_ranking_terms: bool = True,
) -> frozenset[str]:
    """Return all independently requested sort directions."""
    cues = get_planner_cues()
    directions: set[str] = set()
    if contains_cue(query, cues.ascending_terms, use_farsnet=True):
        directions.add("asc")
    if contains_cue(query, cues.descending_terms, use_farsnet=True):
        directions.add("desc")
    if include_ranking_terms:
        if contains_cue(query, cues.argmin_terms, use_farsnet=True):
            directions.add("asc")
        if contains_cue(
            query,
            cues.argmax_terms + ("top", "برتر"),
            use_farsnet=True,
        ):
            directions.add("desc")
    return frozenset(directions)


def explicit_sort_direction(query: str) -> str | None:
    """Resolve only explicit ascending/descending syntax, excluding Top-N cues."""
    directions = order_direction_candidates(query, include_ranking_terms=False)
    return next(iter(directions)) if len(directions) == 1 else None


def explicitly_combines_all_sources(
    query: str,
    sources: Sequence[SpreadsheetSource],
) -> bool:
    if len(sources) < 2:
        return False
    return contains_cue(
        query,
        get_planner_cues().combine_all_terms,
        use_farsnet=False,
    )


@lru_cache(maxsize=1)
def _limit_patterns() -> tuple[re.Pattern[str], ...]:
    word_alternation = (
        "(?:"
        + "|".join(
            re.escape(word) for word in sorted(_NUMBER_WORDS, key=len, reverse=True)
        )
        + ")"
    )
    return (
        re.compile(rf"(?<!\w){LIMIT_PREFIX_PATTERN}\s+(\d{{1,4}})(?!\d)"),
        re.compile(rf"(?<!\d)(\d{{1,4}})\s*{LIMIT_TARGET_PATTERN}(?!\w)"),
        re.compile(rf"(?<!\w){LIMIT_PREFIX_PATTERN}\s+({word_alternation})(?!\w)"),
        re.compile(rf"(?<!\w)({word_alternation})\s*{LIMIT_TARGET_PATTERN}(?!\w)"),
        re.compile(rf"(?<!\w)(?:first|اولین)\s+{LIMIT_TARGET_PATTERN}(?!\w)"),
    )


@lru_cache(maxsize=4096)
def query_limit(query: str, default: int = 100) -> int:
    """Parse only explicit result limits; ignore unrelated numeric values."""
    normalized = normalize_number_phrases(semantic_normalize(query))
    prefix_digits, target_digits, prefix_words, target_words, first_target = (
        _limit_patterns()
    )
    for pattern in (prefix_digits, target_digits):
        if match := pattern.search(normalized):
            return max(1, min(5000, int(match.group(1))))
    for pattern in (prefix_words, target_words):
        if match := pattern.search(normalized):
            return max(1, min(5000, _NUMBER_WORDS[match.group(1)]))
    if first_target.search(normalized):
        return 1
    return default


def query_limit_before_columns(
    query: str,
    column_names: Sequence[str],
    *,
    default: int,
) -> int:
    """Parse a row limit immediately preceding a grounded result column.

    This covers natural ranking requests such as ``2 Order ID with lowest
    Revenue`` without treating unrelated numbers as result limits.
    """
    explicit = query_limit(query, default=0)
    if explicit:
        return explicit
    normalized = normalize_number_phrases(semantic_normalize(query))
    for column_name in sorted(column_names, key=len, reverse=True):
        normalized_column = semantic_normalize(column_name)
        if not normalized_column:
            continue
        match = re.search(
            rf"(?<!\w)(\d{{1,4}})\s+{re.escape(normalized_column)}(?!\w)",
            normalized,
        )
        if match:
            return max(1, min(5000, int(match.group(1))))
    return default


@lru_cache(maxsize=4096)
def is_explicit_limit_target(query: str, column_name: str) -> bool:
    """Return whether a column-like word is serving as the row-count noun."""
    normalized = normalize_number_phrases(semantic_normalize(query))
    normalized_column = semantic_normalize(column_name)
    if not normalized_column:
        return False
    word_alternation = (
        "(?:"
        + "|".join(
            re.escape(word) for word in sorted(_NUMBER_WORDS, key=len, reverse=True)
        )
        + ")"
    )
    optional_plural = "s?" if normalized_column.isascii() else ""
    return bool(
        re.search(
            rf"(?<!\w)(?:\d{{1,4}}|{word_alternation})\s*"
            rf"{re.escape(normalized_column)}{optional_plural}(?!\w)",
            normalized,
        )
    )


def extract_numbers(query: str) -> list[str]:
    normalized = normalize_number_phrases(semantic_normalize(query))
    normalized = normalized.replace("٬", "").replace("٫", ".")
    return [
        match.group(0)
        for match in re.finditer(r"(?<!\w)-?\d+(?:\.\d+)?(?:[%٪])?", normalized)
    ]


def comparison_marker_candidates(
    query: str,
) -> list[tuple[str, tuple[int, int], str]]:
    """Return non-overlapping comparison markers, preferring longer phrases."""
    candidates: list[tuple[str, tuple[int, int], str]] = []
    for operator, terms in get_planner_cues().comparison_operators:
        for term in terms:
            normalized_term = semantic_normalize(term)
            candidates.extend(
                (operator, span, normalized_term)
                for span in literal_spans(query, normalized_term)
            )

    selected: list[tuple[str, tuple[int, int], str]] = []
    for candidate in candidates:
        _, span, term = candidate
        contained_by_longer = any(
            other_span[0] <= span[0]
            and other_span[1] >= span[1]
            and len(other_term) > len(term)
            for _, other_span, other_term in candidates
        )
        if not contained_by_longer and candidate not in selected:
            selected.append(candidate)
    return sorted(selected, key=lambda item: item[1])


def _query_without_date_literals(query: str) -> str:
    normalized = normalize_number_phrases(semantic_normalize(query))
    return strip_date_expressions(normalized)


def has_comparison_request(query: str) -> bool:
    query_without_dates = _query_without_date_literals(query)
    if not extract_numbers(query_without_dates):
        return False
    if comparison_marker_candidates(query_without_dates):
        return True
    return contains_cue(
        query_without_dates,
        ("between", "بین", "مابین", "بازه", "در بازه", "تا", "الی"),
        use_farsnet=False,
    )


def comparison_from_query(query: str) -> Comparison | None:
    normalized = _query_without_date_literals(query)
    number_pattern = r"-?\d+(?:\.\d+)?(?:[%٪])?"
    number_matches = list(re.finditer(rf"(?<!\w){number_pattern}", normalized))

    range_match = re.search(
        rf"(?:\bاز\b\s*)?({number_pattern})\s*(?:تا|الی)\s*({number_pattern})",
        normalized,
    )
    if range_match:
        return "between", range_match.group(1), range_match.group(2)

    between_match = re.search(
        rf"(?:between|بین|مابین|بازه|در بازه)[^\d]{{0,120}}"
        rf"({number_pattern})\s*(?:and|و|تا|الی)\s*({number_pattern})",
        normalized,
    )
    if between_match:
        return "between", between_match.group(1), between_match.group(2)

    if not number_matches:
        return None

    markers = comparison_marker_candidates(normalized)
    if len(markers) != 1:
        return None

    operator, marker_span, marker = markers[0]
    after = [match for match in number_matches if match.start() >= marker_span[1]]
    if after:
        value_match = min(after, key=lambda match: match.start() - marker_span[1])
        return operator, value_match.group(0), None

    before = [match for match in number_matches if match.end() <= marker_span[0]]
    if not before:
        return None
    value_match = max(before, key=lambda match: match.end())
    if marker in {"=", "==", "!=", "<>"}:
        return operator, value_match.group(0), None
    if marker not in {"<", ">", "<=", ">="}:
        return None
    inverted = {"lt": "gt", "lte": "gte", "gt": "lt", "gte": "lte"}
    return inverted[operator], value_match.group(0), None


def comparison_has_unconsumed_numbers(
    query: str,
    comparison: Comparison,
) -> bool:
    """Reject comparison plans that would silently discard another number."""
    normalized = _query_without_date_literals(query).replace("٬", "").replace("٫", ".")
    number_matches = list(re.finditer(r"(?<!\w)-?\d+(?:\.\d+)?(?:[%٪])?", normalized))
    limit_spans = {
        match.span(1)
        for pattern in _limit_patterns()[:2]
        for match in pattern.finditer(normalized)
    }
    remaining = [
        match.group(0) for match in number_matches if match.span() not in limit_spans
    ]
    _, value, second_value = comparison
    expected = [value]
    if second_value is not None:
        expected.append(second_value)
    return Counter(remaining) != Counter(expected)


def extract_date_literals(query: str) -> list[str]:
    normalized = normalize_number_phrases(semantic_normalize(query))
    return [expression.value for expression in date_expressions(normalized)]


def date_range_from_query(query: str) -> DateRange | None:
    """Parse two dates only when an explicit range connector is present."""
    normalized = normalize_number_phrases(semantic_normalize(query))
    return explicit_date_range(normalized)


def ranking_markers(operation: str) -> tuple[str, ...]:
    cues = get_planner_cues()
    terms = cues.argmax_terms if operation == "max" else cues.argmin_terms
    return expanded_cue_terms(terms, use_farsnet=True)
