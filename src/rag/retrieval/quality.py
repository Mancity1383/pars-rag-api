"""Noise-robustness, chunk quality scoring, and deduplication for retrieval.

This module provides deterministic chunk quality assessment, deduplication,
quality penalty weighting, and source limiting for RAG pipelines. It never
mutates original chunk text.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from src.config.index import appConfig
from src.rag.retrieval.text_signals import extract_identifiers
from src.utils.persian_normalizer import normalize_persian_text, normalize_search_text
from src.utils.text_patterns import WORD_TOKEN_PATTERN

# ── BM25-only punctuation stripping ─────────────────────────────────────

_BM25_STRIP = re.compile(r"[^\w\s\u0600-\u06ff\u200c]", re.UNICODE)


def normalize_for_bm25(text: str) -> str:
    """Normalized text with extra punctuation removed, for BM25 only."""
    normalized = normalize_persian_text(text or "")
    return _BM25_STRIP.sub(" ", normalized)


# ── OCR noise detection ─────────────────────────────────────────────────
_UNKNOWN_GLYPHS = re.compile(r"[\ufffd\u25a1□]")
_BROKEN_WORD = re.compile(
    r"(?:\b[^\W\d_]\s+){2,}[^\W\d_]\b",
    re.UNICODE,
)
_EXCESS_DOTS_DASHES = re.compile(r"[.\-ـ]{4,}")
_PUNCT_ONLY = re.compile(r"^[\s\W_]+$", re.UNICODE)


def detect_ocr_noise(text: str) -> Dict:
    """Detect OCR noise signals in a text."""
    if not isinstance(text, str):
        return {
            "is_noisy": True,
            "noise_ratio": 1.0,
            "reasons": ["invalid_text_type"],
        }
    if not text or not text.strip():
        return {"is_noisy": True, "noise_ratio": 1.0, "reasons": ["empty_text"]}

    reasons = []
    text_len = max(1, len(text))

    unknown_count = len(_UNKNOWN_GLYPHS.findall(text))
    if unknown_count > 0:
        reasons.append("unknown_glyphs")

    broken_runs = [m.group(0) for m in _BROKEN_WORD.finditer(text)]
    broken_count = sum(len(run.split()) for run in broken_runs)
    if broken_count >= 3:
        reasons.append("broken_words")

    dots_count = len(_EXCESS_DOTS_DASHES.findall(text))
    if dots_count > 0:
        reasons.append("excessive_dots_dashes")

    if _PUNCT_ONLY.match(text):
        reasons.append("punctuation_only")

    noise_ratio = min(
        1.0,
        (unknown_count * 0.3 + broken_count * 0.15 + dots_count * 0.2)
        / max(1, text_len / 50),
    )
    is_noisy = len(reasons) >= 2 or noise_ratio > 0.4 or "punctuation_only" in reasons

    return {
        "is_noisy": is_noisy,
        "noise_ratio": round(noise_ratio, 4),
        "reasons": reasons,
    }


# ── Quality scoring ─────────────────────────────────────────────────────
_REPEATED_CHAR_RUN = re.compile(r"(.)\1{4,}", re.UNICODE)


def _quality_multiplier_floor() -> float:
    raw_floor = appConfig.get(
        "retrieval_quality_multiplier_floor",
        appConfig.get("retrieval_quality_penalty_floor", 0.3),
    )
    try:
        floor = float(raw_floor)
    except (TypeError, ValueError):
        return 0.3
    if not math.isfinite(floor):
        return 0.3
    return max(0.0, min(1.0, floor))


def compute_chunk_quality(chunk: Dict) -> Dict:
    """Compute structural quality score (0.0 to 1.0) and multiplier for a chunk."""
    original = chunk.get("original_content") or {}
    if not isinstance(original, dict):
        original = {}
    text = chunk.get("text") or chunk.get("content") or original.get("text") or ""
    multiplier_floor = _quality_multiplier_floor()

    if not isinstance(text, str):
        return {
            "quality_score": 0.0,
            "quality_multiplier": multiplier_floor,
            "penalty": multiplier_floor,
            "reasons": ["invalid_text_type"],
            "is_noisy": True,
        }

    length = len(text)
    if not text or not text.strip():
        return {
            "quality_score": 0.0,
            "quality_multiplier": multiplier_floor,
            "penalty": multiplier_floor,  # Backward compatibility
            "reasons": ["empty_text"],
            "is_noisy": True,
        }

    reasons = []
    score = 1.0

    readable = sum(
        1
        for c in text
        if c.isalnum()
        or c.isspace()
        or c in "\u200c\u200e\u200f"
        or unicodedata.category(c).startswith("P")
    )
    readable_ratio = readable / max(1, length)
    if readable_ratio < 0.85:
        penalty_val = (0.85 - readable_ratio) * 1.5
        score -= min(0.5, penalty_val)
        reasons.append("low_readable_ratio")

    tokens = WORD_TOKEN_PATTERN.findall(text)
    if tokens:
        meaningless = sum(
            1
            for t in tokens
            if len(t) == 1
            and not t.isdigit()
            and t.lower() not in {"و", "a", "i"}
        )
        meaningless_ratio = meaningless / len(tokens)
        if meaningless_ratio > 0.3 and len(tokens) >= 10:
            score -= min(0.35, (meaningless_ratio - 0.3) * 1.2)
            reasons.append("meaningless_tokens")

    repeated = sum(len(m.group(0)) for m in _REPEATED_CHAR_RUN.finditer(text))
    repeated_ratio = repeated / max(1, length)
    if repeated_ratio > 0.05:
        score -= min(0.3, repeated_ratio * 2)
        reasons.append("repeated_characters")

    if length < 20 and not extract_identifiers(text):
        score -= 0.15
        reasons.append("very_short")

    real_words = sum(1 for t in tokens if len(t) >= 3)
    if tokens and real_words / len(tokens) < 0.2 and not extract_identifiers(text):
        score -= 0.2
        reasons.append("few_real_words")

    ocr_quality = chunk.get("ocr_quality")
    if ocr_quality is None:
        ocr_quality = original.get("ocr_quality")
    if isinstance(ocr_quality, (int, float)) and not isinstance(ocr_quality, bool):
        numeric_ocr_quality = float(ocr_quality)
        if math.isfinite(numeric_ocr_quality):
            numeric_ocr_quality = max(0.0, min(1.0, numeric_ocr_quality))
            if numeric_ocr_quality < 0.5:
                score -= (0.5 - numeric_ocr_quality) * 0.6
                reasons.append("low_ocr_quality")
        else:
            score -= 0.3
            reasons.append("invalid_ocr_quality")
    elif ocr_quality is not None:
        score -= 0.3
        reasons.append("invalid_ocr_quality")

    chunk_types = chunk.get("type") or []
    if isinstance(chunk_types, str):
        chunk_types = [chunk_types]
    types_lower = {str(t).lower() for t in chunk_types}
    if types_lower & {"table", "code"}:
        score = min(1.0, score + 0.05)

    noise = detect_ocr_noise(text)
    if noise["is_noisy"]:
        score -= noise["noise_ratio"] * 0.5
        reasons.extend(noise["reasons"])

    score = round(max(0.0, min(1.0, score)), 4)

    quality_multiplier = max(multiplier_floor, score)

    return {
        "quality_score": score,
        "quality_multiplier": round(quality_multiplier, 4),
        "penalty": round(quality_multiplier, 4),  # Backward compatibility
        "reasons": reasons,
        "is_noisy": noise["is_noisy"],
    }


# ── Deduplication ───────────────────────────────────────────────────────


def _text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()


def _text_fingerprint(text: str, ngram: int = 3) -> frozenset:
    """Character-ngram fingerprint of normalized text for near-dup detection."""
    normalized = normalize_search_text(text)
    if len(normalized) < ngram:
        return frozenset({normalized}) if normalized else frozenset()
    return frozenset(
        normalized[i : i + ngram] for i in range(len(normalized) - ngram + 1)
    )


def _token_set(text: str) -> frozenset:
    normalized = normalize_search_text(text)
    return frozenset(WORD_TOKEN_PATTERN.findall(normalized))


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _chunk_text(chunk: Dict) -> str:
    original = (
        chunk.get("original_content")
        if isinstance(chunk.get("original_content"), dict)
        else {}
    )
    text = original.get("text") if isinstance(original.get("text"), str) else None
    return text or chunk.get("content") or ""


def _provenance_key(chunk: Dict) -> Tuple:
    return (
        chunk.get("document_id"),
        chunk.get("page_number"),
    )


def _is_better(candidate: Dict, incumbent: Dict) -> bool:
    """Decide whether candidate should replace incumbent for a duplicate slot."""
    candidate_penalized = candidate.get("_penalized_score")
    incumbent_penalized = incumbent.get("_penalized_score")
    if isinstance(candidate_penalized, (int, float)) and isinstance(
        incumbent_penalized, (int, float)
    ):
        if abs(float(candidate_penalized) - float(incumbent_penalized)) > 1e-6:
            return float(candidate_penalized) > float(incumbent_penalized)

    cand_rerank = candidate.get("_reranker_score")
    inc_rerank = incumbent.get("_reranker_score")
    if cand_rerank is not None and inc_rerank is not None:
        if abs(float(cand_rerank) - float(inc_rerank)) > 1e-6:
            return float(cand_rerank) > float(inc_rerank)
    elif cand_rerank is not None:
        return True

    cand_ocr = candidate.get("ocr_quality")
    inc_ocr = incumbent.get("ocr_quality")
    if isinstance(cand_ocr, (int, float)) and isinstance(inc_ocr, (int, float)):
        if abs(float(cand_ocr) - float(inc_ocr)) > 1e-6:
            return float(cand_ocr) > float(inc_ocr)
    elif isinstance(cand_ocr, (int, float)):
        return True

    cand_len = len(_chunk_text(candidate))
    inc_len = len(_chunk_text(incumbent))
    if abs(cand_len - inc_len) > 4:
        return cand_len > inc_len

    cand_prov = sum(1 for v in _provenance_key(candidate) if v is not None)
    inc_prov = sum(1 for v in _provenance_key(incumbent) if v is not None)
    return cand_prov > inc_prov


class _SlotState:
    """Encapsulates all indexing representations for a kept chunk slot."""

    def __init__(self, idx: int, chunk: Dict):
        self.idx = idx
        self.chunk = chunk
        self.text = _chunk_text(chunk)
        normalized = normalize_search_text(self.text)
        self.normalized = re.sub(r"\s+", " ", normalized).strip()
        self.hash = _text_hash(self.normalized)
        self.provenance = _provenance_key(chunk)
        self.fp = _text_fingerprint(self.text)
        self.ts = _token_set(self.text)


class _CandidateIndex:
    """Map fingerprint/token features to active slot indices."""

    def __init__(self) -> None:
        self.fingerprints: dict[str, set[int]] = {}
        self.tokens: dict[str, set[int]] = {}

    @staticmethod
    def _add_features(
        index: dict[str, set[int]],
        features: frozenset,
        slot_index: int,
    ) -> None:
        for feature in features:
            index.setdefault(feature, set()).add(slot_index)

    @staticmethod
    def _remove_features(
        index: dict[str, set[int]],
        features: frozenset,
        slot_index: int,
    ) -> None:
        for feature in features:
            indices = index.get(feature)
            if not indices:
                continue
            indices.discard(slot_index)
            if not indices:
                del index[feature]

    @staticmethod
    def _candidates(
        index: dict[str, set[int]],
        features: frozenset,
    ) -> set[int]:
        candidates: set[int] = set()
        for feature in features:
            candidates.update(index.get(feature, ()))
        return candidates

    def add(self, slot: _SlotState) -> None:
        self._add_features(self.fingerprints, slot.fp, slot.idx)
        self._add_features(self.tokens, slot.ts, slot.idx)

    def remove(self, slot: _SlotState) -> None:
        self._remove_features(self.fingerprints, slot.fp, slot.idx)
        self._remove_features(self.tokens, slot.ts, slot.idx)

    def fingerprint_candidates(
        self,
        slot: _SlotState,
        *,
        threshold: float,
        slot_count: int,
    ) -> list[int]:
        if threshold <= 0.0:
            return list(range(slot_count))
        return sorted(self._candidates(self.fingerprints, slot.fp))

    def token_candidates(self, slot: _SlotState) -> list[int]:
        return sorted(self._candidates(self.tokens, slot.ts))


def deduplicate_chunks(
    chunks: List[Dict],
    jaccard_threshold: Optional[float] = None,
) -> Tuple[List[Dict], List[Dict]]:
    """Remove exact, near-duplicate, and overlapping chunks while keeping all slot states in sync."""
    if not chunks:
        return [], []

    raw_threshold = (
        jaccard_threshold
        if jaccard_threshold is not None
        else appConfig.get("retrieval_dedup_jaccard_threshold", 0.7)
    )
    threshold = max(0.0, min(1.0, float(raw_threshold)))

    slots: List[_SlotState] = []
    removed: List[Dict] = []
    hash_to_slot: Dict[str, int] = {}
    prov_to_slot: Dict[Tuple, int] = {}
    candidate_index = _CandidateIndex()

    def replace_slot(idx: int, new_chunk: Dict, reason: str) -> None:
        old_slot = slots[idx]
        removed.append({**old_slot.chunk, "_dedup_reason": reason})
        candidate_index.remove(old_slot)

        # Purge old references if they belong to this slot index
        if hash_to_slot.get(old_slot.hash) == idx:
            del hash_to_slot[old_slot.hash]
        if (
            old_slot.provenance in prov_to_slot
            and prov_to_slot[old_slot.provenance] == idx
        ):
            del prov_to_slot[old_slot.provenance]

        # Re-register with new chunk data
        new_slot = _SlotState(idx, new_chunk)
        slots[idx] = new_slot
        hash_to_slot[new_slot.hash] = idx
        candidate_index.add(new_slot)
        if all(v is not None for v in new_slot.provenance):
            prov_to_slot[new_slot.provenance] = idx

    for chunk in chunks:
        candidate_slot = _SlotState(-1, chunk)

        # 1. Exact duplicate by text hash
        if candidate_slot.hash in hash_to_slot:
            idx = hash_to_slot[candidate_slot.hash]
            if _is_better(chunk, slots[idx].chunk):
                replace_slot(idx, chunk, "exact_duplicate_replaced")
            else:
                removed.append({**chunk, "_dedup_reason": "exact_duplicate"})
            continue

        # 2. Same document + same page duplicate
        prov_key = candidate_slot.provenance
        if all(v is not None for v in prov_key) and prov_key in prov_to_slot:
            idx = prov_to_slot[prov_key]
            incumbent_slot = slots[idx]
            if _jaccard(candidate_slot.fp, incumbent_slot.fp) >= threshold:
                if _is_better(chunk, incumbent_slot.chunk):
                    replace_slot(idx, chunk, "same_page_replaced")
                else:
                    removed.append({**chunk, "_dedup_reason": "same_page_duplicate"})
                continue

        # 3. Near-duplicate via fingerprint Jaccard
        is_near_dup = False
        near_candidate_indices = candidate_index.fingerprint_candidates(
            candidate_slot,
            threshold=threshold,
            slot_count=len(slots),
        )
        for slot_index in near_candidate_indices:
            slot = slots[slot_index]
            smaller = min(len(candidate_slot.fp), len(slot.fp))
            larger = max(len(candidate_slot.fp), len(slot.fp))
            if larger and smaller / larger < threshold:
                continue
            if _jaccard(candidate_slot.fp, slot.fp) >= threshold:
                if _is_better(chunk, slot.chunk):
                    replace_slot(slot.idx, chunk, "near_duplicate_replaced")
                else:
                    removed.append({**chunk, "_dedup_reason": "near_duplicate"})
                is_near_dup = True
                break
        if is_near_dup:
            continue

        # 4. Overlapping chunks via token containment
        is_overlap = False
        if candidate_slot.ts:
            for slot_index in candidate_index.token_candidates(candidate_slot):
                slot = slots[slot_index]
                if not slot.ts:
                    continue
                overlap = len(candidate_slot.ts & slot.ts) / min(
                    len(candidate_slot.ts), len(slot.ts)
                )
                if overlap >= 0.85:
                    if _is_better(chunk, slot.chunk):
                        replace_slot(slot.idx, chunk, "overlap_replaced")
                    else:
                        removed.append({**chunk, "_dedup_reason": "overlapping_chunk"})
                    is_overlap = True
                    break
        if is_overlap:
            continue

        # Register new slot
        new_idx = len(slots)
        candidate_slot.idx = new_idx
        slots.append(candidate_slot)
        hash_to_slot[candidate_slot.hash] = new_idx
        candidate_index.add(candidate_slot)
        if all(v is not None for v in prov_key):
            prov_to_slot[prov_key] = new_idx

    kept = [s.chunk for s in slots]
    return kept, removed


# ── Fusion robustness ───────────────────────────────────────────────────


def normalize_scores_to_unit_interval(
    chunks: List[Dict],
    score_key: str,
    *,
    score_type: str = "minmax",
) -> List[Dict]:
    """Normalize score_key into ``_normalized_<score_key>`` in [0, 1] by score_type."""
    if not chunks:
        return chunks

    out_key = f"_normalized_{score_key.lstrip('_')}"
    raw_values = []

    for chunk in chunks:
        val = chunk.get(score_key)
        if (
            isinstance(val, (int, float))
            and not math.isnan(val)
            and not math.isinf(val)
        ):
            raw_values.append(float(val))
        else:
            raw_values.append(0.0)

    if score_type == "probability":
        for chunk, val in zip(chunks, raw_values, strict=True):
            chunk[out_key] = max(0.0, min(1.0, val))
        return chunks

    if score_type == "cross_encoder_logit":
        for chunk, val in zip(chunks, raw_values, strict=True):
            chunk[out_key] = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, val))))
        return chunks

    if score_type == "cosine":
        for chunk, val in zip(chunks, raw_values, strict=True):
            clamped = max(-1.0, min(1.0, val))
            chunk[out_key] = (clamped + 1.0) / 2.0
        return chunks

    if score_type == "bm25":
        raw_values = [math.log1p(max(0.0, v)) for v in raw_values]

    lo, hi = min(raw_values), max(raw_values)
    span = hi - lo
    for chunk, val in zip(chunks, raw_values, strict=True):
        chunk[out_key] = (val - lo) / span if span > 1e-12 else 0.5

    return chunks


def apply_quality_penalty(chunks: List[Dict]) -> List[Dict]:
    """Attach quality metadata and a relevance-aware penalized score in place.

    Quality must refine the strongest score produced by the ranking pipeline,
    not fall back to the pre-rerank retrieval score.  Keeping the selection
    score explicit also lets callers apply the penalty before final truncation.
    """
    for chunk in chunks:
        quality = compute_chunk_quality(chunk)
        chunk["_quality_score"] = quality["quality_score"]
        chunk["_quality_multiplier"] = quality["quality_multiplier"]
        chunk["_quality_penalty"] = quality["penalty"]  # Backward compatibility
        chunk["_quality_reasons"] = quality["reasons"]
        chunk["_is_noisy"] = quality["is_noisy"]

        base = next(
            (
                val
                for val in (
                    chunk.get("_priority_adjusted_score"),
                    chunk.get("_final_score"),
                    chunk.get("_reranker_score"),
                    chunk.get("_rrf_score"),
                    chunk.get("rrf_score"),
                    chunk.get("similarity"),
                    chunk.get("_vector_score"),
                    chunk.get("_bm25_score"),
                )
                if isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(float(val))
            ),
            0.0,
        )
        chunk["_quality_base_score"] = float(base)
        chunk["_penalized_score"] = max(0.0, float(base)) * quality[
            "quality_multiplier"
        ]
    return chunks


def rank_chunks_by_quality(chunks: List[Dict]) -> List[Dict]:
    """Stably rank a candidate pool by its quality-adjusted relevance score."""

    return [
        chunk
        for _score, _rank, chunk in sorted(
            (
                (-float(chunk.get("_penalized_score", 0.0)), rank, chunk)
                for rank, chunk in enumerate(chunks)
            ),
            key=lambda item: (item[0], item[1]),
        )
    ]


_IDENTIFIER_KEYWORDS = re.compile(
    r"\b(کد|شناسه|سریال|serial|code|part\s*number|item\s*code)\b",
    re.IGNORECASE | re.UNICODE,
)


def classify_query(query: str) -> str:
    """Classify a query as 'identifier' (code/serial) or 'conceptual'."""
    if not query:
        return "conceptual"
    if extract_identifiers(query):
        return "identifier"
    if _IDENTIFIER_KEYWORDS.search(query):
        return "identifier"
    return "conceptual"


def adaptive_fusion_weights(query: str) -> Tuple[float, float]:
    """Return (vector_weight, keyword_weight) from config, adapted to query type."""
    query_type = classify_query(query)
    if query_type == "identifier":
        v = float(appConfig.get("fusion_identifier_vector_weight", 0.35))
        k = float(appConfig.get("fusion_identifier_keyword_weight", 0.65))
    else:
        v = float(appConfig.get("fusion_conceptual_vector_weight", 0.7))
        k = float(appConfig.get("fusion_conceptual_keyword_weight", 0.3))
    total = v + k
    if total <= 0:
        return 0.7, 0.3
    return v / total, k / total


# ── Answer-level dedup & source limiting ────────────────────────────────


def limit_chunks_per_source(
    chunks: List[Dict],
    max_per_source: Optional[int] = None,
    query: str = "",
) -> List[Dict]:
    """Cap the number of chunks from a single source unless explicitly targeted."""
    if max_per_source is None:
        max_per_source = int(appConfig.get("retrieval_max_chunks_per_source", 4))
    if max_per_source <= 0:
        return chunks

    query_lower = (query or "").casefold()
    counts: Dict[str, int] = {}
    result: List[Dict] = []
    for chunk in chunks:
        source_key = (
            chunk.get("document_id") or chunk.get("filename") or chunk.get("source")
        )
        if not source_key:
            # Unidentified sources are retained without capping
            result.append(chunk)
            continue

        source_key_str = str(source_key)
        filename = str(chunk.get("filename") or "").casefold()
        explicit = bool(filename and filename in query_lower)
        if explicit:
            result.append(chunk)
            continue
        counts[source_key_str] = counts.get(source_key_str, 0) + 1
        if counts[source_key_str] <= max_per_source:
            result.append(chunk)
    return result


def _normalize_page_number(val: Any) -> Tuple[int, Any]:
    if val is None:
        return (2, 0)
    try:
        return (0, int(val))
    except (TypeError, ValueError):
        return (1, str(val))


def group_chunks_by_source(chunks: List[Dict]) -> List[Dict]:
    """Stable sort so chunks from the same document/page/section are adjacent."""
    return sorted(
        chunks,
        key=lambda c: (
            str(c.get("document_id") or ""),
            _normalize_page_number(c.get("page_number")),
            str(c.get("section_id") or ""),
        ),
    )
