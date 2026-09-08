"""Fail-closed claim-to-span and multilingual citation verification."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.rag.retrieval.citation_nli import NLIScore, SemanticScorer
from src.rag.retrieval.text_signals import extract_identifiers, normalize_identifier
from src.utils.lexical_resources import CITATION_OVERLAP_STOPWORDS
from src.utils.persian_normalizer import normalize_search_text

_CLAIM_BOUNDARY = re.compile(r"(?<=[.!?؟])\s+|[\r\n]+")
_EVIDENCE_BOUNDARY = re.compile(r"(?<=[.!?؟؛;,،])\s+|[\r\n]+")
_TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9_%.-]+|[\u0600-\u06ff]+(?:\u200c[\u0600-\u06ff]+)*"
)
_NUMBER_CORE = r"[-+]?\d+(?:[.,\u066b\u066c]\d+)*%?"
_NUMBER_PATTERN = re.compile(rf"(?<![\w]){_NUMBER_CORE}(?![\w])")
_UNIT_AFTER_NUMBER = re.compile(
    rf"(?<![\w]){_NUMBER_CORE}\s*"
    r"(?P<unit>°?\s*(?:[A-Za-zµμ]+(?:/[A-Za-z]+)?|"
    r"[\u0600-\u06ff]+(?:\u200c[\u0600-\u06ff]+)*))",
    re.IGNORECASE | re.UNICODE,
)
_NEGATION_PATTERN = re.compile(
    r"(?<!\w)(?:not|no|never|none|neither|nor|without|cannot|"
    r"can't|won't|isn't|aren't|wasn't|weren't|doesn't|don't|didn't)(?!\w)"
    r"|(?<!\w)(?:نیست|نبود|نبوده|ندارد|نداشت|نشد|نشده|نخواهد)(?!\w)"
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
}


@dataclass(frozen=True)
class CitationVerification:
    verified: bool
    citations: list[dict[str, Any]]
    unsupported_claims: list[str]
    rejected_source_ids: list[str]
    claim_support: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class _ResolvedSpan:
    claim: str
    source_id: str
    quote: str
    start: int
    end: int


def _content_tokens(value: str) -> set[str]:
    return {
        cleaned
        for token in _TOKEN_PATTERN.findall(
            normalize_search_text(value, ascii_digits=True)
        )
        if (cleaned := token.strip("._-%"))
        and len(cleaned) > 1
        and cleaned not in CITATION_OVERLAP_STOPWORDS
    }


def _numbers(value: str) -> set[str]:
    return {
        number.translate(_NUMBER_TRANSLATION)
        for number in _NUMBER_PATTERN.findall(
            normalize_search_text(value, ascii_digits=True)
        )
    }


def _units(value: str) -> set[str]:
    normalized = normalize_search_text(value, ascii_digits=True)
    units: set[str] = set()
    for match in _UNIT_AFTER_NUMBER.finditer(normalized):
        unit = re.sub(r"\s+", "", match.group("unit")).casefold()
        if unit and unit not in CITATION_OVERLAP_STOPWORDS:
            units.add(_UNIT_ALIASES.get(unit, unit))
    return units


def _has_negation(value: str) -> bool:
    normalized = normalize_search_text(value, ascii_digits=True)
    return bool(_NEGATION_PATTERN.search(normalized))


def _identifiers(value: str) -> set[str]:
    return {
        normalized
        for item in extract_identifiers(value)
        if (normalized := normalize_identifier(item))
        and (
            any(character.isalpha() for character in normalized)
            or any(separator in normalized for separator in ("-", "_", "/", "."))
        )
    }


def _citation_evidence(citation: dict[str, Any]) -> str:
    excerpts = citation.get("excerpts") or []
    excerpt_text = " ".join(
        str(item.get("content") or "") for item in excerpts if isinstance(item, dict)
    )
    return " ".join((str(citation.get("content") or ""), excerpt_text)).strip()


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
    for raw_claim in _CLAIM_BOUNDARY.split(str(answer or "")):
        claim = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", raw_claim).strip()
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


def _segment_supports_claim(claim: str, evidence: str) -> bool:
    if _has_negation(claim) != _has_negation(evidence):
        return False
    if not _hard_signals_match(claim, evidence):
        return False
    claim_numbers = _numbers(claim)
    claim_identifiers = _identifiers(claim)
    claim_tokens = _content_tokens(claim) - claim_numbers - claim_identifiers
    overlap = claim_tokens & _content_tokens(evidence)
    if claim_numbers or claim_identifiers:
        if not claim_tokens:
            return True
        required_overlap = min(2, len(claim_tokens))
        return len(overlap) >= required_overlap and len(overlap) / len(claim_tokens) >= 0.5
    return len(overlap) >= 2 and len(overlap) / max(1, len(claim_tokens)) >= 0.35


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
        return _hard_signals_match(claim, evidence)
    # A single factual claim can legitimately summarize a comma/semicolon
    # separated list (for example three report numbers or three degrees of
    # freedom).  Test the complete, explicitly selected quote before splitting
    # it into sentence fragments; otherwise every fragment is missing some of
    # the claim's hard signals and an exactly grounded list is falsely rejected.
    if _segment_supports_claim(claim, evidence):
        return True
    segments = [
        segment.strip()
        for segment in _EVIDENCE_BOUNDARY.split(evidence)
        if segment.strip()
    ]
    return any(_segment_supports_claim(claim, segment) for segment in segments)


def _resolve_claim_spans(
    claims: list[str],
    claim_attributions: list[dict[str, Any]],
    evidence_by_source: dict[str, str],
) -> tuple[list[_ResolvedSpan], list[str], list[str]]:
    by_claim: dict[str, dict[str, Any]] = {}
    duplicate_claims: set[str] = set()
    for attribution in claim_attributions:
        if not isinstance(attribution, dict):
            continue
        key = _claim_key(str(attribution.get("claim") or ""))
        if key in by_claim:
            duplicate_claims.add(key)
        elif key:
            by_claim[key] = attribution

    resolved: list[_ResolvedSpan] = []
    unsupported: list[str] = []
    invalid_sources: list[str] = []
    for claim in claims:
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
            evidence = evidence_by_source.get(source_id)
            if not source_id or evidence is None:
                invalid_sources.append(raw_source_id or "<missing-source-id>")
                continue
            start = evidence.find(quote) if quote else -1
            if start < 0:
                invalid_sources.append(raw_source_id)
                continue
            claim_has_span = True
            resolved.append(_ResolvedSpan(claim, source_id, quote, start, start + len(quote)))
        if not claim_has_span:
            unsupported.append(claim)
    return resolved, unsupported, invalid_sources


def _semantic_support(
    scores: list[NLIScore] | None,
    *,
    lexical_support: list[bool],
    entailment_threshold: float,
    contradiction_threshold: float,
    semantic_margin: float,
    semantic_required: bool,
) -> list[bool]:
    if scores is None or len(scores) != len(lexical_support):
        return [False] * len(lexical_support) if semantic_required else lexical_support
    accepted: list[bool] = []
    for lexical, score in zip(lexical_support, scores, strict=True):
        contradicted = (
            score.contradiction >= contradiction_threshold
            and score.contradiction > score.entailment
        )
        entailed = (
            score.entailment >= entailment_threshold
            and score.entailment - score.contradiction >= semantic_margin
        )
        accepted.append(not contradicted and (lexical or entailed))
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
            raw_required if isinstance(raw_required, (list, tuple, set)) else [raw_required]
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
        str(citation.get("source_id") or "").casefold(): _citation_evidence(citation)
        for citation in normalized_citations
    }
    if require_claim_spans and not claim_attributions:
        return CitationVerification(False, [], claims, [])

    if claim_attributions:
        spans, unsupported, span_errors = _resolve_claim_spans(
            claims, claim_attributions, evidence_by_source
        )
        if unsupported or span_errors:
            return CitationVerification(False, [], unsupported or claims, span_errors)
        lexical = [_supports_claim_lexically(span.claim, span.quote) for span in spans]
        scores = (
            semantic_scorer.score_pairs([(span.quote, span.claim) for span in spans])
            if semantic_scorer is not None
            else None
        )
        accepted = _semantic_support(
            scores,
            lexical_support=lexical,
            entailment_threshold=entailment_threshold,
            contradiction_threshold=contradiction_threshold,
            semantic_margin=semantic_margin,
            semantic_required=semantic_required,
        )
        supported_claims: set[str] = set()
        supported_sources: set[str] = set()
        claim_support: list[dict[str, Any]] = []
        score_items: list[NLIScore | None] = list(scores) if scores is not None else [None] * len(spans)
        for span, is_supported, score in zip(
            spans, accepted, score_items, strict=True
        ):
            if not is_supported:
                continue
            supported_claims.add(_claim_key(span.claim))
            supported_sources.add(span.source_id)
            claim_support.append(
                {
                    "claim": span.claim,
                    "source_id": span.source_id.upper(),
                    "quote": span.quote,
                    "start": span.start,
                    "end": span.end,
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
        for claim in claims:
            supporting = {
                source_id
                for source_id, evidence in evidence_by_source.items()
                if source_id and _supports_claim_lexically(claim, evidence)
            }
            if not supporting:
                unsupported_claims.append(claim)
            supported_sources.update(supporting)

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

    candidates: list[tuple[str, str, str, bool]] = []
    for claim in claims:
        for citation in normalized:
            source_id = str(citation["source_id"]).casefold()
            quote = _citation_evidence(citation)
            if not quote or not _hard_signals_match(claim, quote):
                continue
            candidates.append(
                (claim, source_id, quote, _supports_claim_lexically(claim, quote))
            )
    if not candidates:
        return CitationVerification(False, [], claims, [])

    semantic_scores = (
        semantic_scorer.score_pairs([(quote, claim) for claim, _, quote, _ in candidates])
        if semantic_scorer is not None
        else None
    )
    accepted = _semantic_support(
        semantic_scores,
        lexical_support=[lexical for _, _, _, lexical in candidates],
        entailment_threshold=entailment_threshold,
        contradiction_threshold=contradiction_threshold,
        semantic_margin=semantic_margin,
        semantic_required=semantic_required,
    )
    scored = list(semantic_scores) if semantic_scores is not None else [None] * len(candidates)

    selected: dict[str, tuple[str, str]] = {}
    selected_rank: dict[str, tuple[int, float, int]] = {}
    for (claim, source_id, quote, lexical), supported, score in zip(
        candidates,
        accepted,
        scored,
        strict=True,
    ):
        if not supported:
            continue
        claim_key = _claim_key(claim)
        semantic_margin_score = 0.0 if score is None else score.entailment - score.contradiction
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
        for claim in claims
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
