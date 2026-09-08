"""Build explicit, generation-scoped links between multimodal and narrative chunks."""

from __future__ import annotations

import re
import uuid
from typing import Any

from src.config.index import appConfig
from src.config.logging import get_logger
from src.rag.ingestion.context_group_llm import resolve_ambiguous_context_links
from src.utils.persian_normalizer import to_ascii_digits
from src.utils.text_patterns import REPEATED_GLYPH_PATTERN

logger = get_logger(__name__)

_REFERENCE_NUMBER = r"(?:\d+(?:\s*[.\-/–—]\s*\d+)*(?:[a-zآ-ی])?|[ivxlcdm]+)"
_REFERENCE_RE = re.compile(
    rf"(?<!\w)(?P<english>figure|fig(?:ure)?|table)"
    rf"\s*[.:#\-–—]?\s*(?P<english_number>{_REFERENCE_NUMBER})(?!\w|\s*[.\-/–—]\s*\d)|"
    rf"(?<!\w)(?P<persian>شکل|تصویر|نمودار|جدول)"
    rf"\s*[.:#\-–—]?\s*(?P<persian_number>{_REFERENCE_NUMBER})(?!\w|\s*[.\-/–—]\s*\d)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_ANCHOR_DEPTHS = {3, 4}
_NON_NARRATIVE_DEPTHS = {3, 4, 5}
_GENERIC_ANCHOR_RE = re.compile(
    r"^(?:embedded image|document figure|vector diagram) on page \d+$",
    re.IGNORECASE,
)


def _metadata(chunk: Any) -> Any:
    return (
        chunk.get("metadata")
        if isinstance(chunk, dict)
        else getattr(chunk, "metadata", None)
    )


def _text(chunk: Any) -> str:
    value = (
        chunk.get("text", "") if isinstance(chunk, dict) else getattr(chunk, "text", "")
    )
    return str(value or "").strip()


def _chunk_id(chunk: Any) -> str | None:
    value = chunk.get("id") if isinstance(chunk, dict) else getattr(chunk, "id", None)
    return str(value) if value else None


def _ensure_chunk_id(chunk: Any) -> str:
    existing = _chunk_id(chunk)
    if existing:
        return existing
    value = str(uuid.uuid4())
    if isinstance(chunk, dict):
        chunk["id"] = value
    elif hasattr(chunk, "_element_id"):
        chunk._element_id = value
    else:
        object.__setattr__(chunk, "_element_id", value)
    return value


def _content_type(chunk: Any) -> str:
    metadata = _metadata(chunk)
    depth = getattr(metadata, "category_depth", None) if metadata else None
    if depth == 3:
        return "table"
    if depth == 4:
        return "image"
    declared = getattr(metadata, "content_type", None) if metadata else None
    if declared:
        return str(declared).casefold()
    return type(chunk).__name__.casefold()


def _is_anchor(chunk: Any) -> bool:
    metadata = _metadata(chunk)
    depth = getattr(metadata, "category_depth", None) if metadata else None
    if depth in _ANCHOR_DEPTHS or _content_type(chunk) in {
        "table",
        "image",
        "unstructuredimage",
    }:
        return True
    for element in (getattr(metadata, "orig_elements", None) or []) if metadata else []:
        if type(element).__name__.casefold() in {"table", "image", "unstructuredimage"}:
            return True
    return False


def _is_narrative_candidate(chunk: Any) -> bool:
    metadata = _metadata(chunk)
    if getattr(metadata, "is_parent_chunk", False):
        return False
    depth = getattr(metadata, "category_depth", 0) if metadata else 0
    return depth not in _NON_NARRATIVE_DEPTHS and not _is_anchor(chunk)


def _reference_keys(text: str) -> set[tuple[str, str]]:
    normalized = to_ascii_digits(text)
    keys: set[tuple[str, str]] = set()
    for match in _REFERENCE_RE.finditer(normalized):
        kind = (match.group("english") or match.group("persian") or "").casefold()
        number = (
            match.group("english_number") or match.group("persian_number") or ""
        ).casefold()
        number = re.sub(r"\s*([./])\s*", r"\1", number)
        number = re.sub(r"\s*[\-–—]\s*", "-", number)
        if kind in {"figure", "fig", "شکل", "تصویر", "نمودار"}:
            kind = "figure"
        elif kind in {"table", "جدول"}:
            kind = "table"
        keys.add((kind, number))
    return keys


def _anchor_reference_keys(chunk: Any) -> set[tuple[str, str]]:
    metadata = _metadata(chunk)
    values = [_text(chunk)]
    for name in ("caption", "table_caption", "title"):
        value = getattr(metadata, name, None) if metadata else None
        if value:
            values.append(str(value))
    return set().union(*(_reference_keys(value) for value in values))


def _anchor_semantic_text(chunk: Any) -> str:
    """Combine searchable anchor fields without inventing visual content."""

    metadata = _metadata(chunk)
    values = [_text(chunk)]
    for name in (
        "caption",
        "table_caption",
        "title",
        "visual_description",
        "visible_text",
    ):
        value = getattr(metadata, name, None) if metadata else None
        if value:
            values.append(str(value))
    unique: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = re.sub(r"\s+", " ", value).strip()
        if not normalized or normalized.casefold() in seen:
            continue
        seen.add(normalized.casefold())
        unique.append(normalized)
    return "\n".join(unique)


def _has_meaningful_anchor_text(text: str) -> bool:
    compact = re.sub(r"\s+", " ", text).strip()
    return bool(compact and not _GENERIC_ANCHOR_RE.fullmatch(compact))


def _text_quality(text: str) -> float:
    """Return a language-neutral quality score without rejecting Persian or numbers."""

    compact = re.sub(r"\s+", " ", text).strip()
    if not compact or "�" in compact or REPEATED_GLYPH_PATTERN.search(compact):
        return 0.0
    words = _WORD_RE.findall(compact)
    meaningful_chars = sum(character.isalnum() for character in compact)
    visible_chars = sum(not character.isspace() for character in compact)
    if len(words) < 3 or meaningful_chars < 8 or visible_chars == 0:
        return 0.0
    ratio = meaningful_chars / visible_chars
    if ratio < 0.45:
        return 0.0
    length_score = min(1.0, meaningful_chars / 80)
    return min(1.0, (ratio * 0.7) + (length_score * 0.3))


def _estimate_tokens(text: str) -> int:
    # Conservative multilingual estimate used only for selecting group members.
    words = len(_WORD_RE.findall(text))
    return max(words, (len(text) + 3) // 4)


def _score_candidate(
    candidate: Any,
    anchor: Any,
    *,
    candidate_index: int,
    anchor_index: int,
    anchor_references: set[tuple[str, str]],
) -> tuple[float, str]:
    text = _text(candidate)
    quality = _text_quality(text)
    if quality <= 0:
        return 0.0, "LOW_QUALITY_TEXT"

    candidate_metadata = _metadata(candidate)
    anchor_metadata = _metadata(anchor)
    candidate_section = getattr(candidate_metadata, "section_id", None)
    anchor_section = getattr(anchor_metadata, "section_id", None)
    candidate_page = getattr(candidate_metadata, "page_number", None)
    anchor_page = getattr(anchor_metadata, "page_number", None)
    candidate_references = _reference_keys(text)
    exact_reference = bool(
        anchor_references and candidate_references & anchor_references
    )

    score = quality * 0.15
    reasons: list[str] = []
    if exact_reference:
        score += 0.55
        reasons.append("EXPLICIT_REFERENCE")
    elif not anchor_references and candidate_references:
        score += 0.20
        reasons.append("GENERIC_REFERENCE")

    same_section = bool(
        candidate_section and anchor_section and candidate_section == anchor_section
    )
    if same_section:
        score += 0.30
        reasons.append("SAME_SECTION")
    elif candidate_section and anchor_section and not exact_reference:
        score -= 0.35

    same_page = (
        candidate_page is not None
        and anchor_page is not None
        and candidate_page == anchor_page
    )
    if same_page:
        score += 0.25
        reasons.append("SAME_PAGE")
    elif (
        candidate_page is not None
        and anchor_page is not None
        and abs(int(candidate_page) - int(anchor_page)) == 1
    ):
        score += 0.05
        reasons.append("ADJACENT_PAGE")

    distance = max(1, abs(candidate_index - anchor_index))
    score += 0.15 / distance
    if distance == 1:
        reasons.append("ADJACENT")
        if same_page and not candidate_section and not anchor_section:
            score += 0.12

    return max(0.0, min(1.0, score)), "+".join(reasons) or "PROXIMITY"


def resolve_context_groups(
    chunks: list[Any],
    document_id: str,
    generation_id: str,
    *,
    llm: Any | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Link anchors to narrative text using heuristics plus bounded LLM adjudication."""

    logger.info(
        "resolving_context_groups_started",
        document_id=document_id,
        generation_id=generation_id,
    )
    groups: list[dict[str, Any]] = []
    members: list[dict[str, Any]] = []
    window_size = appConfig.get("context_group_window_size", 5)
    min_score = appConfig.get("context_group_min_link_score", 0.65)
    max_members = appConfig.get("context_group_max_members", 3)
    token_budget = appConfig.get("context_group_token_budget", 768)
    llm_enabled = bool(appConfig.get("context_group_llm_enabled", False))
    llm_candidate_floor = float(
        appConfig.get("context_group_llm_candidate_min_score", 0.35)
    )
    llm_confidence_threshold = float(
        appConfig.get("context_group_llm_confidence_threshold", 0.72)
    )
    llm_bypass_score = float(appConfig.get("context_group_llm_bypass_score", 0.90))
    llm_max_candidates = int(appConfig.get("context_group_llm_max_candidates", 6))
    llm_max_calls = int(appConfig.get("context_group_llm_max_calls_per_document", 12))
    llm_timeout = float(appConfig.get("context_group_llm_timeout_seconds", 15))
    llm_text_chars = int(appConfig.get("context_group_llm_text_chars", 900))
    llm_calls = 0
    llm_links = 0

    for anchor_index, anchor in enumerate(chunks):
        if not _is_anchor(anchor):
            continue
        group_id = str(uuid.uuid4())
        groups.append(
            {
                "id": group_id,
                "document_id": document_id,
                "generation_id": generation_id,
            }
        )
        members.append(
            {
                "context_group_id": group_id,
                "chunk_id": _ensure_chunk_id(anchor),
                "role": "anchor",
                "relation_reason": "MULTIMODAL_ANCHOR",
                "relation_score": 1.0,
            }
        )

        anchor_references = _anchor_reference_keys(anchor)
        start = max(0, anchor_index - window_size)
        stop = min(len(chunks), anchor_index + window_size + 1)
        scored_candidates: list[tuple[float, int, Any, str]] = []
        for candidate_index in range(start, stop):
            if candidate_index == anchor_index:
                continue
            candidate = chunks[candidate_index]
            if not _is_narrative_candidate(candidate):
                continue
            score, reason = _score_candidate(
                candidate,
                anchor,
                candidate_index=candidate_index,
                anchor_index=anchor_index,
                anchor_references=anchor_references,
            )
            if score > 0:
                scored_candidates.append((score, candidate_index, candidate, reason))

        scored_candidates.sort(
            key=lambda item: (-item[0], abs(item[1] - anchor_index), item[1])
        )
        candidates_by_index = {
            item[1]: item for item in scored_candidates if item[0] >= min_score
        }

        anchor_semantic_text = _anchor_semantic_text(anchor)
        ambiguous = [
            item
            for item in scored_candidates
            if item[0] >= llm_candidate_floor
            and item[0] < llm_bypass_score
            and "EXPLICIT_REFERENCE" not in item[3]
        ][:llm_max_candidates]
        if (
            llm_enabled
            and ambiguous
            and llm_calls < llm_max_calls
            and _has_meaningful_anchor_text(anchor_semantic_text)
        ):
            if llm is None:
                try:
                    from src.services.llm import openAI

                    llm = openAI.get("mini_llm") or openAI.get("chat_llm")
                except Exception as exc:
                    logger.warning(
                        "context_group_llm_unavailable_using_heuristics",
                        document_id=document_id,
                        error=str(exc),
                    )
                    llm_enabled = False
            if llm is not None:
                anchor_metadata = _metadata(anchor)
                prompt_candidates: list[dict[str, Any]] = []
                local_to_candidate: dict[str, tuple[float, int, Any, str]] = {}
                for local_index, item in enumerate(ambiguous):
                    score, candidate_index, candidate, reason = item
                    candidate_metadata = _metadata(candidate)
                    local_id = f"C{local_index}"
                    local_to_candidate[local_id] = item
                    prompt_candidates.append(
                        {
                            "candidate_id": local_id,
                            "text": _text(candidate)[:llm_text_chars],
                            "page_number": getattr(
                                candidate_metadata, "page_number", None
                            ),
                            "section_id": getattr(
                                candidate_metadata, "section_id", None
                            ),
                            "heuristic_score": round(score, 3),
                            "heuristic_reason": reason,
                        }
                    )
                llm_calls += 1
                decisions = resolve_ambiguous_context_links(
                    llm=llm,
                    anchor={
                        "content_type": _content_type(anchor),
                        "text": anchor_semantic_text[: llm_text_chars * 2],
                        "page_number": getattr(anchor_metadata, "page_number", None),
                        "section_id": getattr(anchor_metadata, "section_id", None),
                    },
                    candidates=prompt_candidates,
                    timeout_seconds=llm_timeout,
                )
                if decisions is not None:
                    for local_id, decision in decisions.items():
                        item = local_to_candidate.get(local_id)
                        if item is None:
                            continue
                        score, candidate_index, candidate, _reason = item
                        if decision.confidence < llm_confidence_threshold:
                            continue
                        if not decision.related:
                            candidates_by_index.pop(candidate_index, None)
                            continue
                        blended_score = min(
                            1.0,
                            (score * 0.35) + (decision.confidence * 0.65),
                        )
                        relation = f"LLM_{decision.relation_type.upper()}"
                        candidates_by_index[candidate_index] = (
                            blended_score,
                            candidate_index,
                            candidate,
                            relation,
                        )
                        llm_links += 1

        candidates = sorted(
            candidates_by_index.values(),
            key=lambda item: (-item[0], abs(item[1] - anchor_index), item[1]),
        )
        selected: list[tuple[float, int, Any, str]] = []
        used_tokens = 0
        for candidate in candidates:
            estimated_tokens = _estimate_tokens(_text(candidate[2]))
            if selected and used_tokens + estimated_tokens > token_budget:
                continue
            selected.append(candidate)
            used_tokens += estimated_tokens
            if len(selected) >= max_members:
                break

        for score, _candidate_index, candidate, reason in selected:
            members.append(
                {
                    "context_group_id": group_id,
                    "chunk_id": _ensure_chunk_id(candidate),
                    "role": "supporting_text",
                    "relation_reason": reason,
                    "relation_score": round(score, 3),
                }
            )

        # Enrich only the anchor embedding; never mutate canonical chunk text.
        anchor_metadata = _metadata(anchor)
        if anchor_metadata is not None:
            before = [item for item in selected if item[1] < anchor_index]
            after = [item for item in selected if item[1] > anchor_index]
            if before:
                text_before = _text(max(before, key=lambda item: item[1])[2])
                if isinstance(anchor_metadata, dict):
                    anchor_metadata["related_text_before"] = text_before
                else:
                    anchor_metadata.related_text_before = text_before
            if after:
                text_after = _text(min(after, key=lambda item: item[1])[2])
                if isinstance(anchor_metadata, dict):
                    anchor_metadata["related_text_after"] = text_after
                else:
                    anchor_metadata.related_text_after = text_after

    logger.info(
        "resolving_context_groups_completed",
        document_id=document_id,
        group_count=len(groups),
        member_count=len(members),
        llm_enabled=llm_enabled,
        llm_calls=llm_calls,
        llm_links=llm_links,
    )
    return groups, members
