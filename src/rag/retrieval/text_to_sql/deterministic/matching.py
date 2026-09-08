"""Fast boundary-aware cue indexing and guarded schema typo recovery."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import ahocorasick
import regex
from rapidfuzz.distance import DamerauLevenshtein

from src.rag.retrieval.text_to_sql.models import SchemaColumn

_WORD_CHAR = regex.compile(r"[\p{L}\p{N}_\u200c]")
_TOKENS = regex.compile(r"[\p{L}\p{N}_\u200c]+")


def _is_boundary(text: str, start: int, end: int, term: str) -> bool:
    if regex.fullmatch(r"[!<>=]+", term):
        return True
    return not (
        (start and _WORD_CHAR.fullmatch(text[start - 1]))
        or (end < len(text) and _WORD_CHAR.fullmatch(text[end]))
    )


@lru_cache(maxsize=1024)
def _automaton(terms: tuple[str, ...]):
    automaton = ahocorasick.Automaton()
    for term in terms:
        if term:
            automaton.add_word(term, term)
    automaton.make_automaton()
    return automaton


def indexed_literal_matches(
    text: str, terms: Sequence[str]
) -> tuple[tuple[tuple[int, int], str], ...]:
    """Find all normalized terms in one Aho-Corasick scan."""
    unique = tuple(sorted(set(filter(None, terms))))
    if not text or not unique:
        return ()
    matches: list[tuple[tuple[int, int], str]] = []
    for end_index, term in _automaton(unique).iter(text):
        end = end_index + 1
        start = end - len(term)
        if _is_boundary(text, start, end, term):
            matches.append(((start, end), term))
    return tuple(sorted(matches, key=lambda item: (item[0][0], -len(item[1]), item[1])))


def unique_typo_column(
    normalized_query: str,
    columns: Sequence[SchemaColumn],
    normalized_labels: dict[str, str],
) -> tuple[int, SchemaColumn] | None:
    """Return one schema column only for a one-edit, clearly unique label typo."""
    query_tokens = [match for match in _TOKENS.finditer(normalized_query)]
    candidates: list[tuple[float, int, str, SchemaColumn]] = []
    for column in columns:
        label = normalized_labels.get(column.name, "")
        label_tokens = label.split()
        if not label or not label_tokens:
            continue
        width = len(label_tokens)
        for start in range(len(query_tokens) - width + 1):
            fragment_matches = query_tokens[start : start + width]
            fragment = " ".join(match.group(0) for match in fragment_matches)
            compact_fragment = fragment.replace(" ", "").replace("\u200c", "")
            compact_label = label.replace(" ", "").replace("\u200c", "")
            if min(len(compact_fragment), len(compact_label)) < 4:
                continue
            distance = DamerauLevenshtein.distance(compact_fragment, compact_label)
            score = (
                DamerauLevenshtein.normalized_similarity(
                    compact_fragment, compact_label
                )
                * 100
            )
            if distance == 1 and score >= 74:
                candidates.append(
                    (score, fragment_matches[0].start(), column.name, column)
                )
    if not candidates:
        return None
    best_by_column: dict[str, tuple[float, int, str, SchemaColumn]] = {}
    for candidate in candidates:
        current = best_by_column.get(candidate[2])
        if current is None or candidate[:2] > current[:2]:
            best_by_column[candidate[2]] = candidate
    ranked = sorted(
        best_by_column.values(), key=lambda item: (-item[0], item[1], item[2])
    )
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 12:
        return None
    return ranked[0][1], ranked[0][3]
