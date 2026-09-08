"""Persian-aware normalization and conservative semantic matching."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Sequence

import regex as re
from persiantools import characters, digits

try:
    from hazm import InformalNormalizer as _HazmInformalNormalizer
except ImportError:
    _HazmInformalNormalizer = None

from src.rag.retrieval.text_to_sql.deterministic.cues import (
    ROW_COUNT_TARGET_CUES,
    get_planner_cues,
)
from src.rag.retrieval.text_to_sql.deterministic.matching import (
    indexed_literal_matches,
    unique_typo_column,
)
from src.rag.retrieval.text_to_sql.farsnet_lexicon import load_farsnet_from_env
from src.rag.retrieval.text_to_sql.models import SchemaColumn
from src.rag.retrieval.text_to_sql.router import _aggregate_operation
from src.rag.retrieval.text_to_sql.sql_policy import (
    _literal_span,
    _normalize,
)
from src.utils.text_analysis import TEXT_ANALYZER


@lru_cache(maxsize=1)
def _informal_normalizer():
    if _HazmInformalNormalizer is None:
        return None
    try:
        return _HazmInformalNormalizer()
    except Exception:
        return None


@lru_cache(maxsize=4096)
def semantic_normalize(text: str) -> str:
    """Normalize Persian spelling, digits, and ZWNJ consistently."""
    if not text:
        return ""
    source = characters.ar_to_fa(str(text))
    source = digits.ar_to_fa(source)
    source = digits.fa_to_en(source)
    normalized = _normalize(TEXT_ANALYZER.normalize(source))
    normalized = re.sub(r"([!<>])\s*=", r"\1=", normalized)
    normalized = re.sub(r"<\s*>", "<>", normalized)
    return re.sub(r"=\s*=", "==", normalized)


@lru_cache(maxsize=16384)
def literal_spans(haystack: str, literal: str) -> tuple[tuple[int, int], ...]:
    """Return every boundary-aware normalized occurrence of ``literal``."""
    normalized_haystack = semantic_normalize(haystack)
    normalized_literal = semantic_normalize(literal)
    if not normalized_haystack or not normalized_literal:
        return ()
    if re.fullmatch(r"[!<>=]+", normalized_literal):
        pattern = re.escape(normalized_literal)
    else:
        pattern = r"(?<!\w)" + re.escape(normalized_literal) + r"(?!\w)"
    return tuple(match.span() for match in re.finditer(pattern, normalized_haystack))


@lru_cache(maxsize=4096)
def token_forms(text: str) -> frozenset[str]:
    """Return surface, informal-normalized, and lemmatized token forms."""
    normalized = semantic_normalize(text)
    if not normalized:
        return frozenset()

    try:
        tokens = TEXT_ANALYZER.tokenizer.tokenize(normalized)
    except Exception:
        tokens = normalized.split()

    informal = _informal_normalizer()
    plurals = get_planner_cues().common_plurals
    forms: set[str] = set()

    for raw_token in tokens:
        token = _normalize(raw_token.replace("_", " "))
        if not token:
            continue
        forms.add(token)

        if token in plurals:
            forms.add(_normalize(plurals[token]))

        if token.endswith("ات") and len(token) > 3:
            forms.add(token[:-2])
            forms.add(token[:-2] + "ه")

        variants = [raw_token]
        if informal is not None and re.search(r"[\u0600-\u06FF]", raw_token):
            try:
                variants.extend(informal.normalized_word(raw_token))
            except Exception:
                pass

        for variant in variants:
            normalized_variant = _normalize(str(variant).replace("_", " "))
            if normalized_variant:
                forms.add(normalized_variant)
            try:
                forms.update(TEXT_ANALYZER.canonical_forms(str(variant)))
            except Exception:
                pass

    return frozenset(forms)


@lru_cache(maxsize=2048)
def _token_form_sequence(text: str) -> tuple[frozenset[str], ...]:
    """Keep token order while attaching lemma and informal alternatives."""
    normalized = semantic_normalize(text)
    try:
        tokens = TEXT_ANALYZER.tokenizer.tokenize(normalized)
    except Exception:
        tokens = normalized.split()
    return tuple(token_forms(token) for token in tokens if token_forms(token))


def _contains_morphological_phrase(query: str, term: str) -> bool:
    query_sequence = _token_form_sequence(query)
    term_sequence = _token_form_sequence(term)
    if not term_sequence or len(term_sequence) > len(query_sequence):
        return False
    width = len(term_sequence)
    return any(
        all(
            query_sequence[start + offset] & term_sequence[offset]
            for offset in range(width)
        )
        for start in range(len(query_sequence) - width + 1)
    )


@lru_cache(maxsize=8192)
def _farsnet_synonyms(term: str) -> tuple[str, ...]:
    """Return direct same-synset FarsNet synonyms for an intent cue."""
    normalized = semantic_normalize(term)
    if not normalized:
        return ()
    return load_farsnet_from_env().synonyms(normalized)


@lru_cache(maxsize=1024)
def expanded_cue_terms(
    terms: tuple[str, ...],
    use_farsnet: bool = True,
) -> tuple[str, ...]:
    expanded: set[str] = set()
    for term in terms:
        normalized = semantic_normalize(term)
        if normalized:
            expanded.add(normalized)
        if use_farsnet:
            expanded.update(_farsnet_synonyms(term))
    return tuple(sorted(expanded, key=lambda item: (-len(item), item)))


def contains_cue(
    query: str,
    terms: Iterable[str],
    *,
    use_farsnet: bool = True,
) -> bool:
    """Match intent cues through literals, morphology, and FarsNet."""
    return _contains_cue_cached(query, tuple(terms), use_farsnet)


@lru_cache(maxsize=16384)
def _contains_cue_cached(
    query: str,
    terms: tuple[str, ...],
    use_farsnet: bool,
) -> bool:
    normalized = semantic_normalize(query)
    expanded = expanded_cue_terms(terms, use_farsnet=use_farsnet)
    if indexed_literal_matches(normalized, expanded):
        return True

    query_forms = token_forms(query) - get_planner_cues().grammar_particles
    if not query_forms:
        return False
    for term in expanded:
        if " " in term:
            if _contains_morphological_phrase(query, term):
                return True
            continue
        term_forms = token_forms(term) - get_planner_cues().grammar_particles
        if query_forms & term_forms:
            return True
    return False


def semantic_mentioned_columns(
    query: str,
    columns: Sequence[SchemaColumn],
) -> list[SchemaColumn]:
    """Resolve exact or uniquely supported morphological column mentions.

    Exact longer names suppress contained shorter names unless the shorter name has
    another occurrence outside the longer span. Fuzzy matches are accepted only
    when a matched form uniquely identifies one schema column.
    """
    grammar_particles = get_planner_cues().grammar_particles
    query_forms = token_forms(query) - grammar_particles
    normalized_query = semantic_normalize(query)
    exact_occurrences: list[tuple[tuple[int, int], SchemaColumn, str]] = []
    for column in columns:
        normalized_column = semantic_normalize(column.normalized)
        if not normalized_column:
            continue
        exact_occurrences.extend(
            (span, column, normalized_column)
            for span in literal_spans(normalized_query, normalized_column)
        )

    exact_found: dict[str, tuple[int, SchemaColumn]] = {}
    for span, column, normalized_column in exact_occurrences:
        contained_by_longer = any(
            other_column.name != column.name
            and len(other_normalized) > len(normalized_column)
            and other_span[0] <= span[0]
            and other_span[1] >= span[1]
            for other_span, other_column, other_normalized in exact_occurrences
        )
        if contained_by_longer:
            continue
        current = exact_found.get(column.name)
        if current is None or span[0] < current[0]:
            exact_found[column.name] = (span[0], column)

    exact_forms: set[str] = set()
    for _, column in exact_found.values():
        exact_forms.update(token_forms(column.normalized) - grammar_particles)

    fuzzy_candidates: list[tuple[SchemaColumn, frozenset[str]]] = []
    for column in columns:
        if column.name in exact_found:
            continue
        column_forms = token_forms(column.normalized) - grammar_particles
        matched = frozenset(query_forms & column_forms)
        if matched:
            fuzzy_candidates.append((column, matched))

    form_owners: dict[str, set[str]] = {}
    for column, matched in fuzzy_candidates:
        for form in matched:
            form_owners.setdefault(form, set()).add(column.name)

    found: list[tuple[int, SchemaColumn]] = list(exact_found.values())
    for column, matched in fuzzy_candidates:
        unique_forms = {
            form
            for form in matched
            if form not in exact_forms and len(form_owners.get(form, ())) == 1
        }
        if not unique_forms:
            continue
        position = len(normalized_query)
        for token in normalized_query.split():
            if token_forms(token) & unique_forms:
                token_span = _literal_span(normalized_query, token)
                if token_span is not None:
                    position = min(position, token_span[0])
        found.append((position, column))

    if not found:
        normalized_labels = {
            column.name: semantic_normalize(column.normalized) for column in columns
        }
        if typo_match := unique_typo_column(
            normalized_query,
            columns,
            normalized_labels,
        ):
            found.append(typo_match)

    found.sort(key=lambda item: (item[0], -len(item[1].normalized), item[1].name))
    return [column for _, column in found]


def first_cue_span(
    query: str,
    terms: Iterable[str],
    *,
    use_farsnet: bool = False,
) -> tuple[int, int] | None:
    """Find the first exact cue span after semantic normalization."""
    normalized = semantic_normalize(query)
    matches = indexed_literal_matches(
        normalized,
        expanded_cue_terms(tuple(terms), use_farsnet=use_farsnet),
    )
    spans = [span for span, _ in matches]
    return min(spans, key=lambda span: span[0]) if spans else None


def semantic_aggregate_operations(
    query: str,
    *,
    has_comparison: bool = False,
    mentioned_columns: Sequence[SchemaColumn] = (),
) -> frozenset[str]:
    """Return every independently requested aggregate operation."""
    explicit = _aggregate_operation(query)
    matches = {
        operation
        for operation, terms in get_planner_cues().aggregate_terms.items()
        if contains_cue(query, terms, use_farsnet=True)
    }
    if explicit:
        matches.add(explicit)
    if has_comparison:
        matches.difference_update({"min", "max"})
    if mentioned_columns:
        matches = {
            operation
            for operation in matches
            if _aggregate_cue_outside_column_mentions(
                query,
                operation,
                mentioned_columns,
            )
        }
    return frozenset(matches)


def _aggregate_cue_outside_column_mentions(
    query: str,
    operation: str,
    mentioned_columns: Sequence[SchemaColumn],
) -> bool:
    """Ignore aggregate words that occur only inside an exact column label."""
    if operation == "count" and contains_cue(
        query,
        ROW_COUNT_TARGET_CUES,
        use_farsnet=False,
    ):
        return True
    column_spans = [
        span
        for column in mentioned_columns
        for span in literal_spans(query, column.normalized)
    ]
    if not column_spans:
        return True
    terms = get_planner_cues().aggregate_terms.get(operation, ())
    cue_spans = [
        span
        for term in expanded_cue_terms(terms, use_farsnet=True)
        for span in literal_spans(query, term)
    ]
    if not cue_spans:
        return True
    return any(
        not any(
            column_span[0] <= cue_span[0] and column_span[1] >= cue_span[1]
            for column_span in column_spans
        )
        for cue_span in cue_spans
    )


def persian_semantic_status() -> dict[str, bool | int | str | None]:
    """Return diagnostic status for Persian NLP and FarsNet components."""
    lexicon = load_farsnet_from_env()
    stats = lexicon.stats()
    return {
        "hazm_available": hasattr(TEXT_ANALYZER, "normalizer"),
        "hazm_informal_available": _informal_normalizer() is not None,
        "farsnet_available": stats.words > 0,
        "farsnet_source": stats.source,
        "farsnet_words": stats.words,
        "farsnet_synsets": stats.synsets,
        "farsnet_memberships": stats.memberships,
    }
