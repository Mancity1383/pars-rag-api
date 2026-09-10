"""Fail-closed claim-to-span and multilingual citation verification."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import Any

from src.rag.retrieval.citation_nli import NLIScore, SemanticScorer
from src.rag.retrieval.text_signals import extract_identifiers, normalize_identifier
from src.utils.language import detect_language_family
from src.utils.lexical_resources import CITATION_OVERLAP_STOPWORDS
from src.utils.persian_normalizer import normalize_search_text

_CLAIM_BOUNDARY = re.compile(r"(?<=[.!?؟؛;])\s+|[\r\n]+")
_TITLE_ABBREVIATION = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr)\.$", re.IGNORECASE)
_TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9_%.-]+|[\u0600-\u06ff]+(?:\u200c[\u0600-\u06ff]+)*"
)
_NUMBER_CORE = r"[-+]?\d+(?:[.,\u066b\u066c]\d+)*%?"
_NUMBER_PATTERN = re.compile(rf"(?<![\w]){_NUMBER_CORE}(?![\w])")
_COMPACT_MEASUREMENT_NUMBER = re.compile(
    r"(?<!\w)(?P<number>[-+]?\d+(?:[.,\u066b\u066c]\d+)*)\s*"
    r"(?P<unit>%|hz|khz|mhz|ghz|rpm|psi|kpa|mpa|pa|kg|km|cm|mm|m/s|m|s)(?!\w)",
    re.IGNORECASE,
)
_UNIT_AFTER_NUMBER = re.compile(
    rf"(?<![\w])(?P<number>{_NUMBER_CORE})\s*"
    r"(?P<unit>°?\s*(?:[A-Za-zµμ]+(?:/[A-Za-z]+)?|"
    r"[\u0600-\u06ff]+(?:\u200c[\u0600-\u06ff]+)*))",
    re.IGNORECASE | re.UNICODE,
)
_NEGATION_PATTERN = re.compile(
    r"(?<!\w)(?:not|no|never|none|neither|nor|without|cannot|"
    r"can't|won't|isn't|aren't|wasn't|weren't|doesn't|don't|didn't|"
    r"hasn't|haven't|hadn't|shouldn't|mustn't)(?!\w)"
    r"|(?<!\w)(?:نیست|نبود|نبوده|ندارد|نداشت|نشد|نشده|نخواهد|فاقد|نباید)(?!\w)"
    r"|(?<!\w)نمی(?:\u200c)?[\u0600-\u06ff]+",
    re.IGNORECASE | re.UNICODE,
)
_NUMBER_TRANSLATION = str.maketrans({"٫": ".", "٬": ","})
_UNIT_ALIASES = {
    "%": "percent",
    "٪": "percent",
    "percent": "percent",
    "percentage": "percent",
    "درصد": "percent",
    "kg": "kilogram",
    "kilogram": "kilogram",
    "kilograms": "kilogram",
    "کیلوگرم": "kilogram",
    "km": "kilometer",
    "kilometer": "kilometer",
    "kilometers": "kilometer",
    "کیلومتر": "kilometer",
    "usd": "usd",
    "dollar": "usd",
    "dollars": "usd",
    "دلار": "usd",
    "rial": "rial",
    "rials": "rial",
    "ریال": "rial",
    "bar": "bar",
    "بار": "bar",
    "psi": "psi",
    "pa": "pascal",
    "kpa": "kilopascal",
    "mpa": "megapascal",
    "hz": "hertz",
    "khz": "kilohertz",
    "mhz": "megahertz",
    "ghz": "gigahertz",
    "rpm": "rpm",
    "°c": "celsius",
    "c": "celsius",
    "celsius": "celsius",
    "سانتیگراد": "celsius",
    "سانتی\u200cگراد": "celsius",
    "°f": "fahrenheit",
    "f": "fahrenheit",
    "fahrenheit": "fahrenheit",
    "فارنهایت": "fahrenheit",
    "m": "meter",
    "meter": "meter",
    "meters": "meter",
    "metre": "meter",
    "metres": "meter",
    "متر": "meter",
    "cm": "centimeter",
    "mm": "millimeter",
    "m/s": "meter_per_second",
    "meter/second": "meter_per_second",
    "meters/second": "meter_per_second",
    "s": "second",
    "sec": "second",
    "second": "second",
    "seconds": "second",
    "ثانیه": "second",
}

_COMPACT_MEASUREMENT = re.compile(
    r"[-+]?\d+(?:\.\d+)?(?:%|hz|khz|mhz|ghz|rpm|psi|kpa|mpa|pa|kg|km|cm|mm|m|s|ms|v|w|kw|mw)",
    re.IGNORECASE,
)
_CLAUSE_BOUNDARY = re.compile(
    r"(?<=[.!?؟؛;])\s+|[\r\n]+|(?<=[,،])\s*(?=(?:and|but|while|whereas|و|اما|ولی)\b)",
    re.IGNORECASE,
)
_CONJUNCTION_BOUNDARY = re.compile(
    r"\s+(?:and|but|while|whereas|و|اما|ولی)\s+", re.IGNORECASE
)
_PERSON_NAME = r"[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*(?:\s+[A-Z][a-z]+)*"
_ACTIVE_PERSON_RELATION = re.compile(
    rf"(?P<subject>{_PERSON_NAME})\s+"
    r"(?P<predicate>hired|hires|appointed|appoints|fired|fires|replaced|replaces|"
    r"sued|sues|defeated|defeats|employed|employs|helped|helps|invited|invites)\s+"
    rf"(?P<object>{_PERSON_NAME})[.!;]?"
)
_PERSIAN_PERSON_RELATION = re.compile(
    r"(?P<subject>[\u0600-\u06ff]+)\s+(?P<object>[\u0600-\u06ff]+)\s+را\s+"
    r"(?P<predicate>استخدام کرد|منصوب کرد|اخراج کرد|شکست داد|دعوت کرد)[.!؛]?"
)

_DIRECTION_CONTRASTS = (
    (
        re.compile(
            r"(?<!\w)(?:increase(?:d|s|ing)?|rise|rises|rose|risen|rising|"
            r"grow|grows|grew|grown|growth|higher|upward|افزایش|رشد|بیشتر)(?!\w)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?<!\w)(?:decrease(?:d|s|ing)?|fall|falls|fell|fallen|falling|"
            r"drop|drops|dropped|decline(?:d|s)?|lower|downward|کاهش|افت|کمتر)(?!\w)",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"(?<!\w)(?:before|earlier|prior|قبل|پیش)(?!\w)", re.IGNORECASE),
        re.compile(r"(?<!\w)(?:after|later|subsequent|بعد|پس)(?!\w)", re.IGNORECASE),
    ),
    (
        re.compile(
            r"(?<!\w)(?:maximum|max|highest|بیشترین|حداکثر)(?!\w)", re.IGNORECASE
        ),
        re.compile(r"(?<!\w)(?:minimum|min|lowest|کمترین|حداقل)(?!\w)", re.IGNORECASE),
    ),
    (
        re.compile(r"(?<!\w)(?:active|enabled|open|فعال|باز)(?!\w)", re.IGNORECASE),
        re.compile(
            r"(?<!\w)(?:inactive|disabled|closed|غیرفعال|بسته)(?!\w)", re.IGNORECASE
        ),
    ),
)


@dataclass(frozen=True)
class CitationVerification:
    verified: bool
    citations: list[dict[str, Any]]
    unsupported_claims: list[str]
    rejected_source_ids: list[str]
    claim_support: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class _ResolvedSpan:
    claim_index: int
    claim: str
    source_id: str
    quote: str
    start: int
    end: int
    chunk_id: str | None = None
    excerpt_index: int | None = None
    evidence_text: str = ""
    page: Any = None


@dataclass(frozen=True)
class _EvidenceSegment:
    source_id: str
    text: str
    chunk_id: str | None
    excerpt_index: int | None
    page: Any = None


def _content_tokens(value: str) -> set[str]:
    tokens: set[str] = set()
    for token in _TOKEN_PATTERN.findall(
        normalize_search_text(value, ascii_digits=True)
    ):
        cleaned = token.strip("._-%")
        if (
            not cleaned
            or len(cleaned) <= 1
            or cleaned in CITATION_OVERLAP_STOPWORDS
            or (any(character.isdigit() for character in cleaned) and _numbers(cleaned))
        ):
            continue
        tokens.add(cleaned)
    return tokens


def _canonical_number(raw: str) -> str:
    """Canonicalize a number without conflating decimal and thousands syntax."""

    value = str(raw).translate(_NUMBER_TRANSLATION).rstrip("%")
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+", value):
        value = value.replace(",", "")
    elif "," in value and "." not in value:
        value = value.replace(",", ".")
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        return value
    if not parsed.is_finite():
        return value
    canonical = format(parsed, "f")
    if "." in canonical:
        canonical = canonical.rstrip("0").rstrip(".")
    return "0" if canonical in {"", "-0", "+0"} else canonical


def _numbers(value: str) -> set[str]:
    normalized = normalize_search_text(value, ascii_digits=True)
    raw_numbers = list(_NUMBER_PATTERN.findall(normalized))
    raw_numbers.extend(
        match.group("number")
        for match in _COMPACT_MEASUREMENT_NUMBER.finditer(normalized)
    )
    return {_canonical_number(number) for number in raw_numbers if number}


def _units(value: str) -> set[str]:
    normalized = normalize_search_text(value, ascii_digits=True)
    units: set[str] = set()
    percent_pattern = (
        r"(?<!\w)[-+]?\d+(?:[.,\u066b\u066c]\d+)*\s*(?:%|٪)(?!\w)"
        rf"|(?<!\w){_NUMBER_CORE}\s*(?:percent(?:age)?|درصد)(?!\w)"
    )
    if re.search(percent_pattern, normalized, re.IGNORECASE):
        units.add("percent")
    multiword_units = (
        (r"degrees?\s+celsius|درجه\s+سانتی(?:\u200c|\s)?گراد", "celsius"),
        (r"degrees?\s+fahrenheit|درجه\s+فارنهایت", "fahrenheit"),
        (r"meters?\s+per\s+second|متر\s+بر\s+ثانیه", "meter_per_second"),
    )
    for pattern, canonical in multiword_units:
        if re.search(
            rf"(?<!\w){_NUMBER_CORE}\s*{pattern}(?!\w)", normalized, re.IGNORECASE
        ):
            units.add(canonical)
    for match in _UNIT_AFTER_NUMBER.finditer(normalized):
        unit = re.sub(r"\s+", "", match.group("unit")).casefold()
        canonical_unit = _UNIT_ALIASES.get(unit)
        if canonical_unit:
            units.add(canonical_unit)
    return units


def _has_negation(value: str) -> bool:
    normalized = normalize_search_text(value, ascii_digits=True)
    return bool(_NEGATION_PATTERN.search(normalized))


def _identifiers(value: str) -> set[str]:
    return {
        normalized
        for item in extract_identifiers(value)
        if (normalized := normalize_identifier(item))
        and not _COMPACT_MEASUREMENT.fullmatch(normalized)
        and (
            any(character.isalpha() for character in normalized)
            or any(separator in normalized for separator in ("-", "_", "/", "."))
        )
    }


def _citation_segments(citation: dict[str, Any]) -> list[_EvidenceSegment]:
    """Return real source excerpts without creating cross-excerpt text."""

    source_id = str(citation.get("source_id") or "").strip().casefold()
    segments: list[_EvidenceSegment] = []
    excerpts = citation.get("excerpts") or []
    if isinstance(excerpts, list):
        for index, item in enumerate(excerpts):
            if not isinstance(item, dict):
                continue
            text = str(item.get("content") or "")
            if not text.strip():
                continue
            segments.append(
                _EvidenceSegment(
                    source_id=source_id,
                    text=text,
                    chunk_id=str(item.get("chunk_id") or "").strip() or None,
                    excerpt_index=index,
                    page=item.get("page", citation.get("page")),
                )
            )
    content = str(citation.get("content") or "")
    if content.strip() and not segments:
        segments.append(
            _EvidenceSegment(
                source_id=source_id,
                text=content,
                chunk_id=str(citation.get("chunk_id") or "").strip() or None,
                excerpt_index=None,
                page=citation.get("page"),
            )
        )
    return segments


_DISCOURSE_FRAMING = re.compile(
    r"^(?:"
    r"با\s+توجه\s+به\s+(?:مستندات|اطلاعات|گزارش|متن|داده|موارد)(?:\s+ارائه\s+شده)?"
    r"|بر\s+اساس\s+(?:مستندات|اطلاعات|گزارش|متن|داده|موارد)(?:\s+ارائه\s+شده)?"
    r"|طبق\s+(?:مستندات|اطلاعات|گزارش|متن|داده|موارد)(?:\s+ارائه\s+شده)?"
    r"|پاسخ\s+(?:شما\s+)?به\s+شرح\s+زیر\s+(?:است|می‌باشد|میباشد)"
    r"|به\s+طور\s+کلی|در\s+ادامه\s+به\s+(?:بررسی|شرح|توضیح)"
    r"|خلاصه\s+(?:مطالب|پاسخ|گزارش)|امیدوارم\s+این\s+اطلاعات"
    r"|based\s+on\s+the\s+(?:provided\s+)?(?:documents?|context|information|data|sources?)"
    r"|according\s+to\s+the\s+(?:provided\s+)?(?:documents?|context|information|data|sources?)"
    r"|in\s+summary|the\s+following\s+(?:details|information|points)"
    r"|here\s+is\s+the\s+(?:summary|information|requested)|i\s+hope\s+this\s+helps"
    r")\s*(?::|：)?$",
    re.IGNORECASE | re.UNICODE,
)


def _is_discourse_framing(claim: str) -> bool:
    if _numbers(claim) or _identifiers(claim):
        return False
    return bool(_DISCOURSE_FRAMING.fullmatch(claim.strip()))


def _claims(answer: str) -> list[str]:
    claims: list[str] = []
    text = str(answer or "")
    start = 0
    pieces: list[str] = []
    for boundary in _CLAIM_BOUNDARY.finditer(text):
        prefix = text[start : boundary.start()]
        if "\n" not in boundary.group() and (
            _TITLE_ABBREVIATION.search(prefix) or re.fullmatch(r"\s*\d+\.", prefix)
        ):
            continue
        pieces.append(prefix)
        start = boundary.end()
    pieces.append(text[start:])
    for raw_claim in pieces:
        claim = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", raw_claim).strip()
        if not claim or claim.endswith(("?", "؟")) or _is_discourse_framing(claim):
            continue
        if _content_tokens(claim) or _numbers(claim) or _identifiers(claim):
            claims.append(claim)
    return claims


def _claim_key(value: str) -> str:
    normalized = normalize_search_text(value, ascii_digits=True)
    return normalized.strip(" .!?؟؛;,،:\"'()[]{}")


def _hard_signals_match(claim: str, evidence: str) -> bool:
    return (
        _numbers(claim).issubset(_numbers(evidence))
        and _units(claim).issubset(_units(evidence))
        and _identifiers(claim).issubset(_identifiers(evidence))
    )


def _directional_conflict(claim: str, evidence: str) -> bool:
    normalized_claim = normalize_search_text(claim, ascii_digits=True)
    normalized_evidence = normalize_search_text(evidence, ascii_digits=True)
    for left, right in _DIRECTION_CONTRASTS:
        claim_left = bool(left.search(normalized_claim))
        claim_right = bool(right.search(normalized_claim))
        evidence_left = bool(left.search(normalized_evidence))
        evidence_right = bool(right.search(normalized_evidence))
        if claim_left != claim_right and evidence_left != evidence_right:
            if (claim_left and evidence_right) or (claim_right and evidence_left):
                return True
    return False


def _nearest_number_attributes(value: str) -> dict[str, set[str]]:
    """Bind each number to nearby preceding content words within its clause."""

    bindings: dict[str, set[str]] = {}
    normalized = normalize_search_text(value, ascii_digits=True)
    clauses = [
        part
        for clause in _CLAUSE_BOUNDARY.split(normalized)
        for part in _CONJUNCTION_BOUNDARY.split(clause)
    ]
    for clause in clauses:
        tokens = list(_TOKEN_PATTERN.finditer(clause))
        for index, token_match in enumerate(tokens):
            token = token_match.group(0)
            number_values = _numbers(token)
            if not number_values:
                continue
            attributes: list[str] = []
            for previous in reversed(tokens[:index]):
                candidate = previous.group(0).strip("._-%").casefold()
                if not candidate or candidate in CITATION_OVERLAP_STOPWORDS:
                    continue
                if _numbers(candidate) or candidate in _UNIT_ALIASES:
                    continue
                if _COMPACT_MEASUREMENT.fullmatch(candidate):
                    continue
                if any(
                    pattern.fullmatch(candidate) for pattern in _DIRECTION_CONTRASTS[0]
                ):
                    continue
                attributes.append(candidate)
                if len(attributes) == 2:
                    break
            for number in number_values:
                bindings.setdefault(number, set()).update(attributes)
    return bindings


def _number_attributes_match(claim: str, evidence: str) -> bool:
    claim_numbers = _numbers(claim)
    if not claim_numbers:
        return True
    claim_language = detect_language_family(claim)
    evidence_language = detect_language_family(evidence)
    if claim_language != evidence_language and "unknown" not in {
        claim_language,
        evidence_language,
    }:
        return True
    claim_bindings = _nearest_number_attributes(claim)
    evidence_bindings = _nearest_number_attributes(evidence)
    for number in claim_numbers:
        claim_attributes = claim_bindings.get(number, set())
        if not claim_attributes:
            continue
        evidence_attributes = evidence_bindings.get(number, set())
        required = min(2, len(claim_attributes))
        if len(claim_attributes & evidence_attributes) < required:
            return False
    return True


def _negation_conflict(claim: str, evidence: str) -> bool:
    clauses = [
        item.strip() for item in _CLAUSE_BOUNDARY.split(evidence) if item.strip()
    ]
    if not clauses:
        return False
    claim_tokens = _content_tokens(claim)
    best = max(clauses, key=lambda item: len(claim_tokens & _content_tokens(item)))
    if len(clauses) > 1 and not (claim_tokens & _content_tokens(best)):
        return False
    return _has_negation(claim) != _has_negation(best)


def _compound_hard_parts_match(claim: str, evidence: str) -> bool:
    claim_language = detect_language_family(claim)
    evidence_language = detect_language_family(evidence)
    if claim_language != evidence_language and "unknown" not in {
        claim_language,
        evidence_language,
    }:
        return True
    parts = [
        part.strip() for part in _CONJUNCTION_BOUNDARY.split(claim) if part.strip()
    ]
    if len(parts) < 2:
        return True
    evidence_tokens = _content_tokens(evidence)
    direction_patterns = [pattern for pair in _DIRECTION_CONTRASTS for pattern in pair]
    for part in parts:
        has_hard_predicate = (
            bool(_numbers(part) or _units(part) or _identifiers(part))
            or _has_negation(part)
            or any(pattern.search(part) for pattern in direction_patterns)
        )
        if has_hard_predicate and not (_content_tokens(part) & evidence_tokens):
            return False
    return True


def _hard_constraints_match(claim: str, evidence: str) -> bool:
    return (
        _hard_signals_match(claim, evidence)
        and not _directional_conflict(claim, evidence)
        and not _negation_conflict(claim, evidence)
        and _number_attributes_match(claim, evidence)
        and _compound_hard_parts_match(claim, evidence)
        and not _explicit_person_role_conflict(claim, evidence)
    )


def _explicit_person_role_conflict(claim: str, evidence: str) -> bool:
    """Veto mismatched actors in unambiguous active person/verb/person forms.

    NLI can confidently entail role reversals with identical words. Keep this
    rule narrow: passive voice, aliases, pronouns and other syntax need semantic
    analysis and must not be rejected just because their token order differs.
    """

    def relations(text: str) -> dict[str, set[tuple[str, str]]]:
        result: dict[str, set[tuple[str, str]]] = {}
        for clause in _CLAUSE_BOUNDARY.split(text):
            for pattern in (_ACTIVE_PERSON_RELATION, _PERSIAN_PERSON_RELATION):
                match = pattern.fullmatch(clause.strip())
                if match:
                    predicate = _claim_key(match["predicate"])
                    result.setdefault(predicate, set()).add(
                        (_claim_key(match["subject"]), _claim_key(match["object"]))
                    )
        return result

    evidence_relations = relations(evidence)
    return any(
        predicate in evidence_relations
        and not actors.issubset(evidence_relations[predicate])
        for predicate, actors in relations(claim).items()
    )


def _segment_supports_claim(claim: str, evidence: str) -> bool:
    if not _hard_constraints_match(claim, evidence):
        return False

    # A bag of words cannot establish who did what to whom. Preserve order and
    # require every content word, including names; semantic paraphrases need NLI.
    def ordered_tokens(text: str) -> list[str]:
        normalized = normalize_search_text(text, ascii_digits=True)
        tokens = []
        for match in _TOKEN_PATTERN.finditer(normalized):
            token = match.group().strip("._-%")
            if token in _UNIT_ALIASES or _numbers(token):
                continue
            if token and token not in CITATION_OVERLAP_STOPWORDS:
                tokens.append(token)
        return tokens

    claim_tokens = ordered_tokens(claim)
    evidence_tokens = iter(ordered_tokens(evidence))
    return bool(claim_tokens or _numbers(claim) or _identifiers(claim)) and all(
        any(token == candidate for candidate in evidence_tokens)
        for token in claim_tokens
    )


def _supports_claim_lexically(claim: str, evidence: str) -> bool:
    normalized_claim = normalize_search_text(claim, ascii_digits=True)
    normalized_evidence = normalize_search_text(evidence, ascii_digits=True)
    if not normalized_claim or not normalized_evidence:
        return False
    if re.search(
        rf"(?<![\w\u200c]){re.escape(normalized_claim)}(?![\w\u200c])",
        normalized_evidence,
        flags=re.UNICODE,
    ):
        return _hard_constraints_match(claim, evidence)
    segments = [
        segment.strip()
        for segment in _CLAUSE_BOUNDARY.split(evidence)
        if segment.strip()
    ]
    if any(_segment_supports_claim(claim, segment) for segment in segments):
        return True

    # Numeric values and identifiers must be grounded in the same clause as
    # the claimed attribute.  Aggregating tokens across clauses can otherwise
    # turn "temperature was monitored, pressure was 12" into false support for
    # "temperature is 12".  Exact full-claim matches were already accepted
    # above; semantic entailment can still validate genuine cross-clause lists.
    if len(segments) > 1 and (_numbers(claim) or _identifiers(claim)):
        return False

    # A non-numeric claim can legitimately summarize a comma/semicolon-separated
    # list.  In that case the complete, explicitly selected quote is the proper
    # lexical surface rather than an arbitrary fragment.
    return _segment_supports_claim(claim, evidence)


def _resolve_claim_spans(
    claims: list[str],
    claim_attributions: list[dict[str, Any]],
    evidence_by_source: dict[str, list[_EvidenceSegment]],
) -> tuple[list[_ResolvedSpan], list[str], list[str]]:
    by_claim: dict[str, dict[str, Any]] = {}
    duplicate_claims: set[str] = set()
    for attribution in claim_attributions:
        if not isinstance(attribution, dict):
            continue
        # A provider may map a whole semicolon-separated sentence. Keep its
        # exact component claims while retaining the supplied evidence mapping.
        for part in _claims(str(attribution.get("claim") or "")):
            key = _claim_key(part)
            if key in by_claim:
                duplicate_claims.add(key)
            elif key:
                by_claim[key] = attribution

    resolved: list[_ResolvedSpan] = []
    unsupported: list[str] = []
    invalid_sources: list[str] = []
    for claim_index, claim in enumerate(claims):
        claim_key = _claim_key(claim)
        if claim_key in duplicate_claims:
            unsupported.append(claim)
            continue
        resolved_attribution = by_claim.get(claim_key)
        if resolved_attribution is None:
            unsupported.append(claim)
            continue
        raw_spans = resolved_attribution.get(
            "evidence_spans", resolved_attribution.get("evidence", [])
        )
        spans = raw_spans if isinstance(raw_spans, list) else []
        claim_has_span = False
        for raw_span in spans:
            if not isinstance(raw_span, dict):
                continue
            raw_source_id = str(raw_span.get("source_id") or "").strip()
            source_id = raw_source_id.casefold()
            quote = str(raw_span.get("quote") or "").strip()
            source_segments = evidence_by_source.get(source_id)
            if not source_id or not source_segments:
                invalid_sources.append(raw_source_id or "<missing-source-id>")
                continue
            matched_segment: _EvidenceSegment | None = None
            start = -1
            if quote:
                for segment in source_segments:
                    if any(
                        key in raw_span and raw_span[key] != expected
                        for key, expected in (
                            ("chunk_id", segment.chunk_id),
                            ("excerpt_index", segment.excerpt_index),
                            ("page", segment.page),
                        )
                    ):
                        continue
                    start = segment.text.find(quote)
                    if "start" in raw_span:
                        offset = raw_span["start"]
                        if type(offset) is not int or offset < 0:
                            continue
                        start = (
                            offset
                            if segment.text[offset : offset + len(quote)] == quote
                            else -1
                        )
                    if "end" in raw_span and (
                        type(raw_span["end"]) is not int
                        or raw_span["end"] != start + len(quote)
                    ):
                        continue
                    if start >= 0:
                        matched_segment = segment
                        break
            if matched_segment is None:
                invalid_sources.append(raw_source_id)
                continue
            claim_has_span = True
            resolved.append(
                _ResolvedSpan(
                    claim_index=claim_index,
                    claim=claim,
                    source_id=source_id,
                    quote=quote,
                    start=start,
                    end=start + len(quote),
                    chunk_id=matched_segment.chunk_id,
                    excerpt_index=matched_segment.excerpt_index,
                    evidence_text=matched_segment.text,
                    page=matched_segment.page,
                )
            )
        if not claim_has_span:
            unsupported.append(claim)
    return resolved, unsupported, invalid_sources


def _semantic_support(
    scores: list[NLIScore] | None,
    *,
    lexical_support: list[bool],
    hard_constraints: list[bool],
    exact_equivalence: list[bool] | None = None,
    entailment_threshold: float,
    contradiction_threshold: float,
    semantic_margin: float,
    semantic_required: bool,
) -> list[bool]:
    if not all(
        type(value) in (int, float) and isfinite(value) and 0.0 <= value <= 1.0
        for value in (entailment_threshold, contradiction_threshold, semantic_margin)
    ):
        return [False] * len(lexical_support)
    exact = exact_equivalence or [False] * len(lexical_support)
    if len(hard_constraints) != len(lexical_support) or len(exact) != len(
        lexical_support
    ):
        return [False] * len(lexical_support)
    if scores is not None and len(scores) != len(lexical_support):
        return [False] * len(lexical_support)
    if scores is None:
        return [
            hard and (same if semantic_required else lexical)
            for lexical, hard, same in zip(
                lexical_support, hard_constraints, exact, strict=True
            )
        ]
    accepted: list[bool] = []
    for lexical, hard, same, score in zip(
        lexical_support, hard_constraints, exact, scores, strict=True
    ):
        try:
            values = (score.entailment, score.neutral, score.contradiction)
        except (AttributeError, TypeError):
            accepted.append(False)
            continue
        valid_score = (
            all(type(value) in (int, float) and isfinite(value) for value in values)
            and all(0.0 <= value <= 1.0 for value in values)
            and abs(sum(values) - 1.0) <= 1e-4
        )
        if not hard or not valid_score:
            accepted.append(False)
            continue
        contradicted = (
            score.contradiction >= contradiction_threshold
            and score.contradiction > score.entailment
        )
        entailed = (
            score.entailment >= entailment_threshold
            and score.entailment > max(score.neutral, score.contradiction)
            and score.entailment - max(score.neutral, score.contradiction) + 1e-12
            >= semantic_margin
        )
        # A working NLI model's neutral result is not evidence of entailment.
        # Deterministic exact equivalence remains the model-outage fallback.
        supported = same or entailed
        accepted.append(not contradicted and supported)
    return accepted


def verify_answer_citations(
    answer: str,
    citations: list[dict[str, Any]],
    *,
    claim_attributions: list[dict[str, Any]] | None = None,
    require_claim_spans: bool = False,
    semantic_scorer: SemanticScorer | None = None,
    semantic_required: bool = False,
    entailment_threshold: float = 0.68,
    contradiction_threshold: float = 0.55,
    semantic_margin: float = 0.20,
) -> CitationVerification:
    """Verify every answer claim against exact cited spans and optional NLI."""

    claims = _claims(answer)
    if not citations or not claims:
        return CitationVerification(False, [], claims, [])

    normalized_citations: list[dict[str, Any]] = []
    provided_source_ids: set[str] = set()
    invalid_source_ids: list[str] = []
    for citation in citations:
        if not isinstance(citation, dict):
            invalid_source_ids.append("<invalid-citation>")
            continue
        raw_source_id = str(citation.get("source_id") or "").strip()
        source_id = raw_source_id.casefold()
        if not source_id or source_id in provided_source_ids:
            invalid_source_ids.append(raw_source_id or "<missing-source-id>")
            continue
        provided_source_ids.add(source_id)
        normalized_citations.append(citation)
    if invalid_source_ids:
        return CitationVerification(False, [], claims, invalid_source_ids)

    required_selected_sources: set[str] = set()
    missing_required_sources: set[str] = set()
    for citation in normalized_citations:
        raw_required = citation.get("required_source_ids") or []
        required_sources = (
            raw_required
            if isinstance(raw_required, (list, tuple, set))
            else [raw_required]
        )
        for required in required_sources:
            source_id = str(required).strip().casefold()
            if source_id:
                required_selected_sources.add(source_id)
            if source_id and source_id not in provided_source_ids:
                missing_required_sources.add(str(required))
    if missing_required_sources:
        return CitationVerification(False, [], claims, sorted(missing_required_sources))

    evidence_by_source = {
        str(citation.get("source_id") or "").casefold(): _citation_segments(citation)
        for citation in normalized_citations
    }
    if require_claim_spans and not claim_attributions:
        return CitationVerification(False, [], claims, [])

    answer_cursor = 0
    answer_offsets: dict[int, tuple[int, int]] = {}
    for claim_index, claim in enumerate(claims):
        answer_start = answer.find(claim, answer_cursor)
        answer_end = answer_start + len(claim) if answer_start >= 0 else -1
        answer_offsets[claim_index] = (answer_start, answer_end)
        if answer_end >= 0:
            answer_cursor = answer_end

    if claim_attributions:
        spans, unsupported, span_errors = _resolve_claim_spans(
            claims, claim_attributions, evidence_by_source
        )
        if unsupported or span_errors:
            return CitationVerification(False, [], unsupported or claims, span_errors)

        spans_by_claim: dict[int, list[_ResolvedSpan]] = {}
        for span in spans:
            spans_by_claim.setdefault(span.claim_index, []).append(span)
        grouped: list[tuple[int, str, list[_ResolvedSpan], str]] = []
        for claim_index, claim in enumerate(claims):
            claim_spans = spans_by_claim.get(claim_index, [])
            if not claim_spans:
                continue
            evidence_parts = list(
                dict.fromkeys(span.quote for span in claim_spans if span.quote)
            )
            grouped.append((claim_index, claim, claim_spans, "\n".join(evidence_parts)))

        lexical = [
            _supports_claim_lexically(claim, premise)
            for _, claim, _, premise in grouped
        ]
        hard_constraints = [
            _hard_constraints_match(claim, premise)
            and not any(
                _directional_conflict(claim, span.quote) for span in claim_spans
            )
            and not any(
                _negation_conflict(claim, span.evidence_text) for span in claim_spans
            )
            for _, claim, claim_spans, premise in grouped
        ]
        exact = [
            _claim_key(claim) == _claim_key(premise) for _, claim, _, premise in grouped
        ]
        try:
            scores = (
                semantic_scorer.score_pairs(
                    [(premise, claim) for _, claim, _, premise in grouped]
                )
                if semantic_scorer is not None
                else None
            )
        except Exception:
            scores = None
        accepted = _semantic_support(
            scores,
            lexical_support=lexical,
            hard_constraints=hard_constraints,
            exact_equivalence=exact,
            entailment_threshold=entailment_threshold,
            contradiction_threshold=contradiction_threshold,
            semantic_margin=semantic_margin,
            semantic_required=semantic_required,
        )
        # Joint entailment does not prove that every attached source contributed.
        # Require each span to support at least one component of the claim too;
        # otherwise an unrelated page can piggyback on a valid citation.
        for group_index, (_, claim, claim_spans, _) in enumerate(grouped):
            if not accepted[group_index] or len(claim_spans) < 2:
                continue
            parts = [
                part.strip()
                for part in _CONJUNCTION_BOUNDARY.split(claim)
                if part.strip()
            ]
            contributions = [
                (span.quote, part) for span in claim_spans for part in parts
            ]
            try:
                contribution_scores = (
                    semantic_scorer.score_pairs(contributions)
                    if semantic_scorer is not None
                    else None
                )
            except Exception:
                contribution_scores = None
            supported_parts = _semantic_support(
                contribution_scores,
                lexical_support=[
                    _supports_claim_lexically(part, quote)
                    for quote, part in contributions
                ],
                hard_constraints=[
                    _hard_constraints_match(part, quote)
                    for quote, part in contributions
                ],
                exact_equivalence=[
                    _claim_key(part) == _claim_key(quote)
                    for quote, part in contributions
                ],
                entailment_threshold=entailment_threshold,
                contradiction_threshold=contradiction_threshold,
                semantic_margin=semantic_margin,
                semantic_required=semantic_required,
            )
            accepted[group_index] = all(
                any(supported_parts[index : index + len(parts)])
                for index in range(0, len(contributions), len(parts))
            )
        supported_claims: set[str] = set()
        supported_sources: set[str] = set()
        claim_support: list[dict[str, Any]] = []
        score_items: list[NLIScore | None] = (
            list(scores)
            if scores is not None and len(scores) == len(grouped)
            else [None] * len(grouped)
        )
        for group, is_supported, score in zip(
            grouped, accepted, score_items, strict=True
        ):
            if not is_supported:
                continue
            claim_index, claim, claim_spans, _premise = group
            supported_claims.add(_claim_key(claim))
            for span in claim_spans:
                supported_sources.add(span.source_id)
                answer_start, answer_end = answer_offsets[claim_index]
                claim_support.append(
                    {
                        "claim": claim,
                        "source_id": span.source_id.upper(),
                        "quote": span.quote,
                        "start": span.start,
                        "end": span.end,
                        "chunk_id": span.chunk_id,
                        "excerpt_index": span.excerpt_index,
                        "page": span.page,
                        "answer_start": answer_start,
                        "answer_end": answer_end,
                        "entailment": None if score is None else score.entailment,
                        "contradiction": None if score is None else score.contradiction,
                    }
                )
        unsupported_claims = [
            claim for claim in claims if _claim_key(claim) not in supported_claims
        ]
    else:
        supported_sources = set()
        unsupported_claims = []
        claim_support = []
        for claim_index, claim in enumerate(claims):
            candidates = [
                (source_id, segment)
                for source_id, segments in evidence_by_source.items()
                for segment in segments
                if source_id and segment.text
            ]
            lexical = [
                _supports_claim_lexically(claim, segment.text)
                for _source_id, segment in candidates
            ]
            hard_constraints = [
                _hard_constraints_match(claim, segment.text)
                for _source_id, segment in candidates
            ]
            exact = [
                _claim_key(claim) == _claim_key(segment.text)
                for _source_id, segment in candidates
            ]
            try:
                scores = (
                    semantic_scorer.score_pairs(
                        [(segment.text, claim) for _source_id, segment in candidates]
                    )
                    if semantic_scorer is not None
                    else None
                )
            except Exception:
                scores = None
            accepted = _semantic_support(
                scores,
                lexical_support=lexical,
                hard_constraints=hard_constraints,
                exact_equivalence=exact,
                entailment_threshold=entailment_threshold,
                contradiction_threshold=contradiction_threshold,
                semantic_margin=semantic_margin,
                semantic_required=semantic_required,
            )
            supporting = {
                source_id
                for (source_id, _segment), is_supported in zip(
                    candidates, accepted, strict=True
                )
                if is_supported
            }
            if not supporting:
                unsupported_claims.append(claim)
            supported_sources.update(supporting)
            legacy_scores: list[NLIScore | None] = (
                list(scores)
                if scores is not None and len(scores) == len(candidates)
                else [None] * len(candidates)
            )
            for (source_id, segment), supported, score in zip(
                candidates, accepted, legacy_scores, strict=True
            ):
                if not supported:
                    continue
                answer_start, answer_end = answer_offsets[claim_index]
                claim_support.append(
                    {
                        "claim": claim,
                        "source_id": source_id.upper(),
                        "quote": segment.text,
                        "start": 0,
                        "end": len(segment.text),
                        "chunk_id": segment.chunk_id,
                        "excerpt_index": segment.excerpt_index,
                        "page": segment.page,
                        "answer_start": answer_start,
                        "answer_end": answer_end,
                        "entailment": None if score is None else score.entailment,
                        "contradiction": None if score is None else score.contradiction,
                    }
                )

    unsupported_required = required_selected_sources - supported_sources
    rejected = [
        str(citation.get("source_id") or "")
        for citation in normalized_citations
        if str(citation.get("source_id") or "").casefold() not in supported_sources
    ]
    if unsupported_claims or unsupported_required:
        return CitationVerification(
            False,
            [],
            unsupported_claims or claims,
            sorted(unsupported_required) or rejected,
            claim_support,
        )

    verified_citations: list[dict[str, Any]] = []
    for citation in normalized_citations:
        source_id = str(citation.get("source_id") or "").casefold()
        if source_id not in supported_sources:
            continue
        enriched = dict(citation)
        enriched["claim_spans"] = [
            item
            for item in claim_support
            if str(item["source_id"]).casefold() == source_id
        ]
        verified_citations.append(enriched)
    return CitationVerification(True, verified_citations, [], rejected, claim_support)


def infer_verified_answer_citations(
    answer: str,
    citations: list[dict[str, Any]],
    *,
    semantic_scorer: SemanticScorer | None = None,
    semantic_required: bool = False,
    entailment_threshold: float = 0.68,
    contradiction_threshold: float = 0.55,
    semantic_margin: float = 0.20,
) -> CitationVerification:
    """Infer exact claim spans only when the existing verifier can prove them.

    This is a deterministic fallback for providers that return a grounded answer
    but omit the requested JSON attribution.  It never trusts retrieval rank as
    proof: every answer claim must be supported by one complete, verbatim source
    span and pass the same lexical, hard-signal, contradiction, and optional NLI
    checks used for provider-supplied attribution.
    """

    claims = _claims(answer)
    if not claims or not citations:
        return CitationVerification(False, [], claims, [])

    normalized: list[dict[str, Any]] = []
    source_ids: set[str] = set()
    for citation in citations:
        if not isinstance(citation, dict):
            return CitationVerification(False, [], claims, ["<invalid-citation>"])
        source_id = str(citation.get("source_id") or "").strip().casefold()
        if not source_id or source_id in source_ids:
            return CitationVerification(
                False,
                [],
                claims,
                [str(citation.get("source_id") or "<missing-source-id>")],
            )
        # Atomic multi-source relational results require explicit attribution;
        # guessing only part of such a provenance group would be unsafe.
        if citation.get("required_source_ids"):
            return CitationVerification(False, [], claims, [source_id.upper()])
        source_ids.add(source_id)
        normalized.append(citation)

    candidates: list[tuple[str, str, str, bool, bool, bool]] = []
    for claim in claims:
        for citation in normalized:
            source_id = str(citation["source_id"]).casefold()
            for segment in _citation_segments(citation):
                quote = segment.text
                hard = _hard_constraints_match(claim, quote)
                if not quote or not hard:
                    continue
                candidates.append(
                    (
                        claim,
                        source_id,
                        quote,
                        _supports_claim_lexically(claim, quote),
                        hard,
                        _claim_key(claim) == _claim_key(quote),
                    )
                )
    if not candidates:
        return CitationVerification(False, [], claims, [])

    try:
        semantic_scores = (
            semantic_scorer.score_pairs(
                [(quote, claim) for claim, _, quote, _, _, _ in candidates]
            )
            if semantic_scorer is not None
            else None
        )
    except Exception:
        semantic_scores = None
    accepted = _semantic_support(
        semantic_scores,
        lexical_support=[lexical for _, _, _, lexical, _, _ in candidates],
        hard_constraints=[hard for _, _, _, _, hard, _ in candidates],
        exact_equivalence=[same for _, _, _, _, _, same in candidates],
        entailment_threshold=entailment_threshold,
        contradiction_threshold=contradiction_threshold,
        semantic_margin=semantic_margin,
        semantic_required=semantic_required,
    )
    scored = (
        list(semantic_scores)
        if semantic_scores is not None and len(semantic_scores) == len(candidates)
        else [None] * len(candidates)
    )

    selected: dict[str, tuple[str, str]] = {}
    selected_rank: dict[str, tuple[int, float, int]] = {}
    for (claim, source_id, quote, lexical, _hard, _same), supported, score in zip(
        candidates,
        accepted,
        scored,
        strict=True,
    ):
        if not supported:
            continue
        claim_key = _claim_key(claim)
        semantic_margin_score = (
            0.0 if score is None else score.entailment - score.contradiction
        )
        rank = (int(lexical), semantic_margin_score, -len(quote))
        if claim_key not in selected_rank or rank > selected_rank[claim_key]:
            selected_rank[claim_key] = rank
            selected[claim_key] = (source_id, quote)

    missing_claims = [claim for claim in claims if _claim_key(claim) not in selected]
    if missing_claims:
        return CitationVerification(False, [], missing_claims, [])

    attributions = [
        {
            "claim": claim,
            "evidence_spans": [
                {
                    "source_id": selected[_claim_key(claim)][0].upper(),
                    "quote": selected[_claim_key(claim)][1],
                }
            ],
        }
        for claim in dict.fromkeys(claims)
    ]
    selected_ids = {source_id for source_id, _ in selected.values()}
    selected_citations = [
        citation
        for citation in normalized
        if str(citation["source_id"]).casefold() in selected_ids
    ]
    return verify_answer_citations(
        answer,
        selected_citations,
        claim_attributions=attributions,
        require_claim_spans=True,
        semantic_scorer=semantic_scorer,
        semantic_required=semantic_required,
        entailment_threshold=entailment_threshold,
        contradiction_threshold=contradiction_threshold,
        semantic_margin=semantic_margin,
    )


__all__ = [
    "CitationVerification",
    "infer_verified_answer_citations",
    "verify_answer_citations",
]
