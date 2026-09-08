import math
import operator
from collections import Counter, defaultdict
from collections.abc import Iterable

from src.rag.retrieval.text_signals import tokenize_preserving_identifiers


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize and canonicalize text for BM25 preserving full identifiers."""
    return tokenize_preserving_identifiers(text)


class BM25Okapi:
    """Persian/English BM25 Okapi with safe parameter validation.

    ``k3 > 0`` applies the standard query-term-frequency saturation factor.
    ``k3 == 0`` is the explicit compatibility mode that disables saturation
    while preserving linear query-term-frequency evidence.
    """

    def __init__(
        self,
        documents: Iterable[str],
        k1: float = 1.5,
        b: float = 0.75,
        k3: float = 8.0,
    ) -> None:
        self.k1 = self._finite_parameter("k1", k1)
        self.b = self._finite_parameter("b", b)
        self.k3 = self._finite_parameter("k3", k3)
        if self.k1 < 0.0:
            raise ValueError("k1 must be greater than or equal to 0")
        if not 0.0 <= self.b <= 1.0:
            raise ValueError("b must be between 0 and 1 inclusive")
        if self.k3 < 0.0:
            raise ValueError("k3 must be greater than or equal to 0")
        if isinstance(documents, (str, bytes)):
            raise TypeError("documents must be an iterable of strings, not one string")
        try:
            self.documents = list(documents)
        except TypeError as exc:
            raise TypeError("documents must be an iterable of strings") from exc
        if any(not isinstance(document, str) for document in self.documents):
            raise TypeError("every document must be a string")
        self.tokenized_documents = [
            tokenize_for_bm25(document) for document in self.documents
        ]
        self.document_lengths = [len(tokens) for tokens in self.tokenized_documents]
        self.average_document_length = (
            sum(self.document_lengths) / len(self.document_lengths)
            if self.document_lengths
            else 0.0
        )
        self.term_frequencies = [Counter(tokens) for tokens in self.tokenized_documents]
        document_frequencies = defaultdict(int)
        for tokens in self.tokenized_documents:
            for token in set(tokens):
                document_frequencies[token] += 1

        document_count = len(self.tokenized_documents)
        self.idf = {
            term: math.log(1.0 + (document_count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequencies.items()
        }

    @staticmethod
    def _finite_parameter(name: str, value: float) -> float:
        try:
            resolved = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        if not math.isfinite(resolved):
            raise ValueError(f"{name} must be a finite number")
        return resolved

    def _query_term_weight(self, frequency: int) -> float:
        if self.k3 <= 0:
            return float(frequency)
        return (frequency * (self.k3 + 1.0)) / (frequency + self.k3)

    def get_scores(self, query: str) -> list[float]:
        query_terms = tokenize_for_bm25(query)
        if not query_terms or not self.documents:
            return [0.0] * len(self.documents)

        query_frequencies = Counter(query_terms)
        scores = []
        average_length = self.average_document_length or 1.0
        for frequencies, document_length in zip(
            self.term_frequencies,
            self.document_lengths,
            strict=True,
        ):
            score = 0.0
            length_normalization = (
                1.0 - self.b + self.b * (document_length / average_length)
            )
            for term, query_freq in query_frequencies.items():
                term_frequency = frequencies.get(term, 0)
                if not term_frequency:
                    continue
                q_weight = self._query_term_weight(query_freq)
                numerator = term_frequency * (self.k1 + 1.0)
                denominator = term_frequency + self.k1 * length_normalization
                score += q_weight * self.idf.get(term, 0.0) * numerator / denominator
            scores.append(score)
        return scores

    def rank(
        self,
        query: str,
        limit: int | None = None,
    ) -> list[tuple[int, float]]:
        scored = list(enumerate(self.get_scores(query)))
        scored.sort(key=lambda item: item[1], reverse=True)
        if limit is not None:
            try:
                safe_limit = max(0, operator.index(limit))
            except TypeError as exc:
                raise ValueError("limit must be an integer or None") from exc
            scored = scored[:safe_limit]
        return scored
