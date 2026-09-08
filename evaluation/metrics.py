"""Deterministic RAG metrics that do not call an LLM or external embedding API."""

from __future__ import annotations

import math
import re
import warnings
from collections import Counter
from decimal import Decimal, InvalidOperation
from statistics import mean
from typing import Any

from src.utils.lexical_resources import EVALUATION_OVERLAP_STOPWORDS
from src.utils.persian_normalizer import normalize_persian_text

_TOKEN_PATTERN = re.compile(r"[^\W_]+(?:\u200c[^\W_]+)*", re.UNICODE)
_DIGIT_TRANSLATION = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_NUMBER_PATTERN = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?%?")
_IDENTIFIER_PATTERN = re.compile(
    r"(?<![\w-])(?=[A-Za-z0-9_./-]*[A-Za-z])"
    r"(?=[A-Za-z0-9_./-]*\d)[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*(?![\w-])"
)
_ABSTENTION_PATTERNS = (
    "اطلاعاتی در",
    "اطلاعات موجود نیست",
    "یافت نشد",
    "ذکر نشده",
    "نمی‌توان از اسناد",
    "نمی توان",
    "نمی‌توان",
    "قابل تعیین نیست",
    "not contain",
    "not provided",
    "cannot be answered",
    "couldn't find",
    "could not find",
    "no relevant information",
    "insufficient information",
)


def _tokens(value: Any) -> list[str]:
    normalized = normalize_persian_text(str(value or "")).casefold()
    return [
        token
        for token in _TOKEN_PATTERN.findall(normalized)
        if len(token) > 1 and token not in EVALUATION_OVERLAP_STOPWORDS
    ]


def _lcs_length(left: list[str], right: list[str]) -> int:
    """Longest Common Subsequence length using space-optimized DP."""
    if not left or not right:
        return 0
    dp = [0] * (len(right) + 1)
    for left_item in left:
        current = [0] * (len(right) + 1)
        for right_idx, right_item in enumerate(right, start=1):
            if left_item == right_item:
                current[right_idx] = dp[right_idx - 1] + 1
            else:
                current[right_idx] = max(dp[right_idx], current[right_idx - 1])
        dp = current
    return dp[-1]


def rouge_l(candidate: Any, reference: Any) -> float | None:
    """ROUGE-L sentence-level F1 metric based on Longest Common Subsequence."""
    cand_tokens = _tokens(candidate)
    ref_tokens = _tokens(reference)
    if not ref_tokens:
        return None
    if not cand_tokens:
        return 0.0
    lcs = _lcs_length(cand_tokens, ref_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(cand_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def token_f1(candidate: Any, reference: Any) -> float | None:
    candidate_tokens = Counter(_tokens(candidate))
    reference_tokens = Counter(_tokens(reference))
    if not reference_tokens:
        return None
    if not candidate_tokens:
        return 0.0
    common = sum((candidate_tokens & reference_tokens).values())
    precision = common / sum(candidate_tokens.values())
    recall = common / sum(reference_tokens.values())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def citation_metrics(
    expected: list[dict[str, Any]],
    retrieved: list[dict[str, Any]],
) -> tuple[float | None, float | None]:
    """Score file/page/chunk citations using every field supplied by gold data."""
    if not expected:
        return None, None

    def matches(gold: dict[str, Any], actual: dict[str, Any]) -> bool:
        comparable = {
            key: str(value).casefold()
            for key, value in gold.items()
            if value not in (None, "")
        }
        if not comparable:
            return False
        for key, value in comparable.items():
            if key == "chunk_id" and actual.get("chunk_ids"):
                actual_chunk_ids = {
                    str(chunk_id).casefold() for chunk_id in actual["chunk_ids"]
                }
                if value not in actual_chunk_ids:
                    return False
            elif str(actual.get(key, "")).casefold() != value:
                return False
        return True

    recall = sum(any(matches(gold, item) for item in retrieved) for gold in expected)
    precision = sum(any(matches(gold, item) for gold in expected) for item in retrieved)
    return (
        precision / len(retrieved) if retrieved else 0.0,
        recall / len(expected),
    )


def _numbers(value: Any) -> set[str]:
    normalized = (
        normalize_persian_text(str(value or ""))
        .translate(_DIGIT_TRANSLATION)
        .replace("٫", ".")
        .replace("٬", "")
    )
    normalized = re.sub(r"(?<=\d),(?=\d{3}(?:\d{3})*(?:[^\d]|$))", "", normalized)
    return {
        match.group(0).replace(",", ".")
        for match in _NUMBER_PATTERN.finditer(normalized)
    }


def _decimal_number(value: str) -> Decimal | None:
    try:
        return Decimal(value.rstrip("%"))
    except InvalidOperation:
        return None


def _derived_numbers(context_numbers: set[str]) -> set[Decimal]:
    """Safe deterministic arithmetic closure for explicit table/calculation tasks."""
    ordered_numbers = sorted(context_numbers)
    if len(ordered_numbers) > 24:
        warnings.warn(
            "numeric derivation is limited to the first 24 unique context values",
            RuntimeWarning,
            stacklevel=2,
        )
    values = [
        parsed
        for parsed in (_decimal_number(value) for value in ordered_numbers[:24])
        if parsed is not None
    ]
    derived: set[Decimal] = set(values)
    for left_index, left in enumerate(values):
        for right_index, right in enumerate(values):
            if left_index == right_index:
                continue
            derived.update({
                left + right,
                left - right,
                abs(left - right),
                left * right,
            })
            if right:
                derived.add(left / right)
                derived.add((left / right) * Decimal("100"))
                derived.add((left * right) / Decimal("100"))
    return derived


def _numeric_match(value: Decimal, candidates: set[Decimal]) -> bool:
    tolerance = max(Decimal("0.000001"), abs(value) * Decimal("0.000001"))
    return any(abs(value - candidate) <= tolerance for candidate in candidates)


def numeric_grounding(
    answer: str,
    contexts: list[str],
    *,
    allow_derivations: bool = False,
) -> float:
    answer_numbers = _numbers(answer)
    if not answer_numbers:
        return 1.0
    context_numbers = _numbers("\n".join(contexts))
    directly_grounded = answer_numbers & context_numbers
    if not allow_derivations:
        return len(directly_grounded) / len(answer_numbers)

    candidates = _derived_numbers(context_numbers)
    grounded = set(directly_grounded)
    for raw_value in answer_numbers - directly_grounded:
        parsed = _decimal_number(raw_value)
        if parsed is not None and _numeric_match(parsed, candidates):
            grounded.add(raw_value)
    return len(grounded) / len(answer_numbers)


def identifier_grounding(answer: str, contexts: list[str]) -> float:
    answer_ids = {
        value.casefold()
        for value in _IDENTIFIER_PATTERN.findall(normalize_persian_text(answer))
    }
    if not answer_ids:
        return 1.0
    context_ids = {
        value.casefold()
        for value in _IDENTIFIER_PATTERN.findall(
            normalize_persian_text("\n".join(contexts))
        )
    }
    return len(answer_ids & context_ids) / len(answer_ids)


def _edit_distance(left: list[str], right: list[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_value in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_value in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_value != right_value),
                )
            )
        previous = current
    return previous[-1]


def character_error_rate(reference: str, prediction: str) -> float | None:
    normalized_reference = normalize_persian_text(reference)
    normalized_prediction = normalize_persian_text(prediction)
    if not normalized_reference:
        return None
    return _edit_distance(
        list(normalized_reference),
        list(normalized_prediction),
    ) / len(normalized_reference)


def word_error_rate(reference: str, prediction: str) -> float | None:
    reference_words = normalize_persian_text(reference).split()
    prediction_words = normalize_persian_text(prediction).split()
    if not reference_words:
        return None
    return _edit_distance(reference_words, prediction_words) / len(reference_words)


def table_cell_accuracy(
    expected: list[list[Any]],
    extracted: list[list[Any]],
) -> float | None:
    expected_cells = [
        normalize_persian_text(str(cell or "")).casefold()
        for row in expected
        for cell in row
    ]
    extracted_cells = [
        normalize_persian_text(str(cell or "")).casefold()
        for row in extracted
        for cell in row
    ]
    if not expected_cells:
        return None
    width = max(len(expected_cells), len(extracted_cells))
    expected_cells.extend([""] * (width - len(expected_cells)))
    extracted_cells.extend([""] * (width - len(extracted_cells)))
    matches = sum(
        expected_value == extracted_value
        for expected_value, extracted_value in zip(
            expected_cells,
            extracted_cells,
        )
    )
    return matches / width


def detection_metrics(
    expected: list[Any],
    detected: list[Any],
) -> tuple[float | None, float | None]:
    expected_set = {str(value) for value in expected}
    detected_set = {str(value) for value in detected}
    if not expected_set and not detected_set:
        return None, None
    true_positives = len(expected_set & detected_set)
    precision = true_positives / len(detected_set) if detected_set else 0.0
    recall = true_positives / len(expected_set) if expected_set else 1.0
    return precision, recall


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def source_ranking_metrics(
    expected_sources: list[str],
    retrieved_sources: list[str],
    *,
    k: int = 10,
) -> dict[str, float | None]:
    expected = set(expected_sources)
    retrieved = list(dict.fromkeys(retrieved_sources))
    if not expected_sources and not retrieved_sources:
        return {
            "source_precision": None,
            "source_recall": None,
            "recall_at_k": None,
            "mrr": None,
            "map_at_k": None,
            "ndcg_at_k": None,
        }

    if not expected:
        return {
            "source_precision": 0.0 if retrieved else 1.0,
            "source_recall": 1.0,
            "recall_at_k": 1.0,
            "mrr": 0.0,
            "map_at_k": 0.0 if retrieved else 1.0,
            "ndcg_at_k": 0.0,
        }

    relevant_retrieved = [source for source in retrieved if source in expected]
    source_precision = len(relevant_retrieved) / len(retrieved) if retrieved else 0.0
    source_recall = len(set(relevant_retrieved)) / len(expected)
    top_k = retrieved[:k]
    recall_at_k = len(expected & set(top_k)) / len(expected)

    reciprocal_rank = 0.0
    for rank, source in enumerate(retrieved, start=1):
        if source in expected:
            reciprocal_rank = 1.0 / rank
            break

    hits = 0
    precisions_sum = 0.0
    for rank, source in enumerate(top_k, start=1):
        if source in expected:
            hits += 1
            precisions_sum += hits / rank
    ideal_count = min(len(expected), k)
    ap_at_k = precisions_sum / ideal_count if ideal_count > 0 else 0.0

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, source in enumerate(top_k, start=1)
        if source in expected
    )
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return {
        "source_precision": source_precision,
        "source_recall": source_recall,
        "recall_at_k": recall_at_k,
        "mrr": reciprocal_rank,
        "map_at_k": ap_at_k,
        "ndcg_at_k": dcg / ideal_dcg if ideal_dcg else None,
    }


def _context_metrics(
    reference_answer: str,
    contexts: list[str],
) -> tuple[float | None, float | None]:
    reference_tokens = set(_tokens(reference_answer))
    if not reference_tokens:
        return None, None
    if not contexts:
        return 0.0, 0.0

    relevant_contexts = 0
    all_context_tokens: set[str] = set()
    for context in contexts:
        context_tokens = set(_tokens(context))
        all_context_tokens.update(context_tokens)
        overlap = len(reference_tokens & context_tokens) / len(reference_tokens)
        if overlap >= 0.2:
            relevant_contexts += 1
    precision = relevant_contexts / len(contexts)
    recall = len(reference_tokens & all_context_tokens) / len(reference_tokens)
    return precision, recall


def _is_abstention(answer: str) -> bool:
    normalized = normalize_persian_text(answer).casefold()
    return any(pattern in normalized for pattern in _ABSTENTION_PATTERNS)


def evaluate_record(record: dict[str, Any], *, rank_k: int = 10) -> dict[str, Any]:
    answer = str(record.get("generated_answer") or "")
    reference = str(record.get("reference_answer") or "")
    contexts = [str(value) for value in record.get("retrieved_contexts", [])]
    answerable = bool(record.get("answerable", True))

    lexical_answer_similarity = token_f1(answer, reference)
    rouge_l_score = rouge_l(answer, reference)
    answer_tokens = set(_tokens(answer))
    context_tokens = set(_tokens("\n".join(contexts)))
    lexical_faithfulness = (
        len(answer_tokens & context_tokens) / len(answer_tokens)
        if answer_tokens
        else (1.0 if not answerable else 0.0)
    )
    number_score = numeric_grounding(
        answer,
        contexts,
        allow_derivations=record.get("question_type")
        in {
            "table_reasoning",
            "multi_doc_synthesis",
            "calculation",
            "comparison",
            "aggregate",
        },
    )
    identifier_score = identifier_grounding(answer, contexts)

    context_precision, context_recall = _context_metrics(reference, contexts)
    source_metrics = source_ranking_metrics(
        list(record.get("expected_sources") or []),
        list(record.get("retrieved_sources") or []),
        k=rank_k,
    )
    chunk_metrics = source_ranking_metrics(
        list(record.get("expected_chunk_ids") or []),
        list(record.get("retrieved_chunk_ids") or []),
        k=rank_k,
    )
    retrieval_citation_precision, retrieval_citation_recall = citation_metrics(
        list(record.get("expected_citations") or []),
        list(record.get("retrieved_citations") or []),
    )
    answer_citations = record.get("answer_citations")
    citation_precision, citation_recall = citation_metrics(
        list(record.get("expected_citations") or []),
        list(answer_citations)
        if record.get("answer_citations_labeled", False) and answer_citations is not None
        else list(record.get("retrieved_citations") or []),
    )
    if record.get("chunk_relevance_labeled"):
        context_precision = chunk_metrics["source_precision"]
        context_recall = chunk_metrics["source_recall"]
    elif source_metrics["source_precision"] is not None:
        context_precision = source_metrics["source_precision"]
        context_recall = source_metrics["source_recall"]

    unanswerable_detection = (
        (1.0 if _is_abstention(answer) else 0.0) if not answerable else None
    )
    if answerable and not answer.strip():
        lexical_answer_similarity = 0.0
        rouge_l_score = 0.0

    result = {
        "id": record.get("id", ""),
        "question": record.get("question", ""),
        "question_type": record.get("question_type", ""),
        "language": record.get("language", ""),
        "split": record.get("split", ""),
        "lexical_grounding": lexical_faithfulness,
        "lexical_answer_similarity": lexical_answer_similarity,
        "rouge_l": rouge_l_score,
        "context_precision": context_precision,
        "context_recall": context_recall,
        "unanswerable_detection": unanswerable_detection,
        "numeric_grounding": number_score,
        "identifier_grounding": identifier_score,
        "noise_group": record.get("noise_group", ""),
        "noise_variant": record.get("noise_variant", ""),
        **source_metrics,
        "chunk_precision": chunk_metrics["source_precision"],
        "chunk_recall": chunk_metrics["source_recall"],
        "chunk_recall_at_k": chunk_metrics["recall_at_k"],
        "chunk_mrr": chunk_metrics["mrr"],
        "chunk_map_at_k": chunk_metrics["map_at_k"],
        "chunk_ndcg_at_k": chunk_metrics["ndcg_at_k"],
        "citation_precision": citation_precision,
        "citation_recall": citation_recall,
        "retrieval_citation_precision": retrieval_citation_precision,
        "retrieval_citation_recall": retrieval_citation_recall,
    }
    signals = record.get("signals") or {}
    if "ocr_reference" in signals:
        result["ocr_cer"] = character_error_rate(
            str(signals.get("ocr_reference") or ""),
            str(signals.get("ocr_prediction") or ""),
        )
        result["ocr_wer"] = word_error_rate(
            str(signals.get("ocr_reference") or ""),
            str(signals.get("ocr_prediction") or ""),
        )
    if "expected_table" in signals:
        result["table_cell_accuracy"] = table_cell_accuracy(
            list(signals.get("expected_table") or []),
            list(signals.get("extracted_table") or []),
        )
    if "expected_images" in signals:
        image_precision, image_recall = detection_metrics(
            list(signals.get("expected_images") or []),
            list(signals.get("detected_images") or []),
        )
        result["image_precision"] = image_precision
        result["image_recall"] = image_recall
    if "base_retrieved_sources" in signals and record.get("expected_sources"):
        base_metrics = source_ranking_metrics(
            list(record.get("expected_sources", [])),
            list(signals.get("base_retrieved_sources") or []),
            k=rank_k,
        )
        result["reranker_ndcg_delta"] = (source_metrics["ndcg_at_k"] or 0.0) - (
            base_metrics["ndcg_at_k"] or 0.0
        )
    if "latency_ms" in signals:
        result["latency_ms"] = float(signals["latency_ms"])
    return result


def aggregate_metrics(results: list[dict[str, Any]]) -> dict[str, float]:
    metric_names = sorted(
        {
            key
            for result in results
            for key, value in result.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    )
    aggregate = {
        name: mean(
            float(result[name])
            for result in results
            if isinstance(result.get(name), (int, float))
            and not isinstance(result.get(name), bool)
        )
        for name in metric_names
        if any(
            isinstance(result.get(name), (int, float))
            and not isinstance(result.get(name), bool)
            for result in results
        )
    }
    latencies = [
        float(result["latency_ms"])
        for result in results
        if isinstance(result.get("latency_ms"), (int, float))
    ]
    if latencies:
        aggregate["latency_min_ms"] = min(latencies)
        aggregate["latency_avg_ms"] = mean(latencies)
        aggregate["latency_p50_ms"] = percentile(latencies, 0.50)
        aggregate["latency_p90_ms"] = percentile(latencies, 0.90)
        aggregate["latency_p95_ms"] = percentile(latencies, 0.95)
        aggregate["latency_max_ms"] = max(latencies)
    return aggregate
