"""Typed cue configuration for deterministic Text-to-SQL planning."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Mapping

from src.rag.retrieval.text_to_sql.resources import load_cue_definitions

CAUSAL_AND_SUBJECTIVE_CUES = (
    "چرا",
    "چگونه",
    "چطور",
    "علت",
    "دلیل",
    "نظرت",
    "توضیح بده چرا",
    "پیش بینی",
    "پیش‌بینی",
    "استراتژی",
    "راهکار",
    "بهترین روش",
    "most important",
    "مهم ترین",
    "مهم‌ترین",
    "what should we do",
    "improve",
    "بهتر شدن",
    "چه کار کنیم",
    "explain",
    "anomaly",
    "توضیح بده",
    "ناهنجاری",
)

UNSUPPORTED_NEGATION_CUES = (
    "do not",
    "don't",
    "isn't",
    "isnt",
    "aren't",
    "arent",
    "without",
    "not",
    "exclude",
    "excluding",
    "except",
    "other than",
    "نکن",
    "نکنید",
    "نکنه",
    "نشود",
    "نیست",
    "نیستند",
    "نبود",
    "نباشند",
    "برابر نباشد",
    "مساوی نباشد",
    "فاقد",
    "غیر از",
    "به غیر از",
    "به جز",
    "به‌جز",
    "بجز",
    "جز",
    "مگر",
)

UNSUPPORTED_ANALYTIC_CUES = (
    "median",
    "mode",
    "variance",
    "standard deviation",
    "stddev",
    "percentile",
    "quantile",
    "distinct",
    "unique count",
    "count distinct",
    "correlation",
    "covariance",
    "moving average",
    "weighted average",
    "cumulative",
    "ranking",
    "rank",
    "trend",
    "over time",
    "month-over-month",
    "month over month",
    "میانه",
    "نما",
    "واریانس",
    "انحراف معیار",
    "صدک",
    "چارک",
    "یکتا",
    "متمایز",
    "تعداد یکتا",
    "شمارش یکتا",
    "همبستگی",
    "کوواریانس",
    "میانگین متحرک",
    "میانگین وزنی",
    "تجمعی",
    "رتبه بندی",
    "رتبه‌بندی",
    "روند",
    "در طول زمان",
    "ماه به ماه",
    "ماه‌به‌ماه",
)

UNSUPPORTED_FILTER_OPERATION_CUES = (
    "is null",
    "is not null",
    "null",
    "contains",
    "not contains",
    "starts with",
    "ends with",
    "regex",
    "matches pattern",
    "خالی",
    "تهی",
    "بدون مقدار",
    "مقدار ندارد",
    "شامل",
    "حاوی",
    "شروع می شود",
    "شروع می‌شود",
    "پایان می یابد",
    "پایان می‌یابد",
    "الگو",
)

ALTERNATIVE_FILTER_CUES = (
    "or",
    "یا",
    "one of",
    "یکی از",
    "هر کدام از",
    "هرکدام از",
)

FILTER_INTENT_CUES = (
    "where",
    "whose",
    "with",
    "که",
    "دارای",
    "با",
)

ROW_COUNT_TARGET_CUES = (
    "row",
    "rows",
    "record",
    "records",
    "item",
    "items",
    "ردیف",
    "ردیف ها",
    "ردیف‌ها",
    "رکورد",
    "رکوردها",
    "سطر",
    "سطرها",
    "مورد",
    "موارد",
)

DATE_LITERAL_PATTERN = r"(?<!\d)\d{4}\s*[/-]\s*\d{1,2}\s*[/-]\s*\d{1,2}(?!\d)"
LIMIT_TARGET_PATTERN = (
    r"(?:rows?|records?|items?|results?|نفر|تراکنش|مورد|موارد|رکورد|"
    r"رکوردها|ردیف|ردیف ها|سطر|سطرها|محصول|قطعه)"
)
LIMIT_PREFIX_PATTERN = r"(?:top|limit|first|اولین|برتر)"


@dataclass(frozen=True, slots=True)
class PlannerCues:
    """Immutable, normalized view of the planner cue resource."""

    grammar_particles: frozenset[str]
    common_plurals: Mapping[str, str]
    list_terms: tuple[str, ...]
    profile_terms: tuple[str, ...]
    group_markers: tuple[str, ...]
    argmax_terms: tuple[str, ...]
    argmin_terms: tuple[str, ...]
    ascending_terms: tuple[str, ...]
    descending_terms: tuple[str, ...]
    combine_all_terms: tuple[str, ...]
    aggregate_terms: Mapping[str, tuple[str, ...]]
    computation_terms: tuple[tuple[str, tuple[str, ...]], ...]
    comparison_operators: tuple[tuple[str, tuple[str, ...]], ...]


@lru_cache(maxsize=1)
def get_planner_cues() -> PlannerCues:
    """Load and type the declarative cue resource once per process."""
    raw = load_cue_definitions()
    argmax_terms = tuple(raw.get("argmax_terms", ()))
    argmin_terms = tuple(raw.get("argmin_terms", ()))
    aggregate_raw = raw.get("aggregate_terms", {})
    computation_terms = tuple(
        (item["operation"], tuple(item["terms"]))
        for item in raw.get("computation_terms", ())
        if "operation" in item and "terms" in item
    )
    comparison_operators = tuple(
        (item["operator"], tuple(item["terms"]))
        for item in raw.get("comparison_operators", ())
        if "operator" in item and "terms" in item
    )
    return PlannerCues(
        grammar_particles=frozenset(raw.get("grammar_particles", ())),
        common_plurals=MappingProxyType(dict(raw.get("common_plurals", {}))),
        list_terms=tuple(raw.get("list_terms", ())),
        profile_terms=tuple(raw.get("profile_terms", ())),
        group_markers=tuple(raw.get("group_markers", ())),
        argmax_terms=argmax_terms,
        argmin_terms=argmin_terms,
        ascending_terms=tuple(raw.get("ascending_terms", ())),
        descending_terms=tuple(raw.get("descending_terms", ())),
        combine_all_terms=tuple(raw.get("combine_all_terms", ())),
        aggregate_terms=MappingProxyType(
            {
                "count": tuple(aggregate_raw.get("count", ())),
                "sum": tuple(aggregate_raw.get("sum", ())),
                "avg": tuple(aggregate_raw.get("avg", ())),
                "max": argmax_terms,
                "min": argmin_terms,
            }
        ),
        computation_terms=computation_terms,
        comparison_operators=comparison_operators,
    )
