"""Small, dependency-free lexical resources shared by text pipelines.

The exported profiles are composed from common cores but remain use-case
specific.  Evaluation and citation verification deliberately remove different
function words, so exposing one oversized global stopword set would change
their scoring semantics.
"""

from __future__ import annotations

CORE_ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "for",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "was",
        "were",
    }
)

CORE_PERSIAN_STOPWORDS = frozenset(
    {"از", "است", "این", "با", "برای", "به", "در", "را", "و", "یا", "که"}
)

TEXT_ANALYSIS_ENGLISH_STOPWORDS = CORE_ENGLISH_STOPWORDS | frozenset(
    {"about", "how", "what", "which"}
)

EVALUATION_OVERLAP_STOPWORDS = (
    CORE_ENGLISH_STOPWORDS
    | CORE_PERSIAN_STOPWORDS
    | frozenset(
        {
            "آن",
            "آیا",
            "بود",
            "شد",
            "چه",
            "کدام",
            "هست",
            "یک",
            "does",
            "what",
            "which",
        }
    )
)

CITATION_OVERLAP_STOPWORDS = (
    CORE_ENGLISH_STOPWORDS
    | CORE_PERSIAN_STOPWORDS
    | frozenset(
        {
            "as",
            "at",
            "be",
            "by",
            "from",
            "it",
            "that",
            "this",
            "with",
            "شده",
            "شود",
            "می",
        }
    )
)

__all__ = [
    "CITATION_OVERLAP_STOPWORDS",
    "CORE_ENGLISH_STOPWORDS",
    "CORE_PERSIAN_STOPWORDS",
    "EVALUATION_OVERLAP_STOPWORDS",
    "TEXT_ANALYSIS_ENGLISH_STOPWORDS",
]
