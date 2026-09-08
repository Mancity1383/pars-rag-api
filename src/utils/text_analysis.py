from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

import hazm

from src.utils.lexical_resources import TEXT_ANALYSIS_ENGLISH_STOPWORDS
from src.utils.persian_normalizer import normalize_persian_text

_PUNCTUATION_RE = re.compile(r"^[^\w\u200c]+$", re.UNICODE)


@lru_cache(maxsize=50_000)
def _cached_canonical_forms(clean: str, lemma: str) -> tuple[str, ...]:
    """Deterministic, cached extraction of canonical token forms."""
    candidates = [clean, lemma]
    if "#" in lemma:
        candidates.extend(part for part in lemma.split("#") if part)
    if "\u200c" in clean:
        candidates.extend(part for part in clean.split("\u200c") if part)

    result = []
    seen = set()
    for candidate in candidates:
        candidate_clean = candidate.strip()
        if len(candidate_clean) >= 2 and candidate_clean not in seen:
            seen.add(candidate_clean)
            result.append(candidate_clean)

    return tuple(result)


class PersianTextAnalyzer:
    """Thread-safe, singleton NLP pipeline leveraging Hazm for Persian text processing."""

    def __init__(self):
        self.normalizer = hazm.Normalizer()
        self.tokenizer = hazm.WordTokenizer()
        self.lemmatizer = hazm.Lemmatizer()

        # Structural terms protected specifically for relational queries
        self.domain_protected_terms = {
            # 1. زمان و تاریخ (Time & Date)
            "سال",
            "ماه",
            "روز",
            "تاریخ",
            "زمان",
            "ساعت",
            "دقیقه",
            "ثانیه",
            "فصل",
            "دوره",
            "هفته",
            "شمسی",
            "میلادی",
            "فروردین",
            "اردیبهشت",
            "خرداد",
            "تیر",
            "مرداد",
            "شهریور",
            "مهر",
            "آبان",
            "آذر",
            "دی",
            "بهمن",
            "اسفند",
            # 2. شناسه‌ها، کدها و عناوین (Identifiers & Metadata)
            "شماره",
            "کد",
            "شناسه",
            "سریال",
            "بارکد",
            "ردیف",
            "اندیس",
            "آیدی",
            "نوع",
            "دسته",
            "گروه",
            "کلاس",
            "عنوان",
            "نام",
            "شرح",
            "توضیح",
            "توضیحات",
            "وضعیت",
            "حالت",
            # 3. مقادیر مالی، عددی و کمیتی (Financial & Quantitative Metrics)
            "قیمت",
            "مبلغ",
            "هزینه",
            "بودجه",
            "ارزش",
            "درآمد",
            "سود",
            "زیان",
            "خسارت",
            "تومان",
            "ریال",
            "دلار",
            "یورو",
            "درصد",
            "تعداد",
            "حجم",
            "مقدار",
            "وزن",
            "متراژ",
            "مساحت",
            "تخفیف",
            "بدهکار",
            "بستانکار",
            "مانده",
            "موجودی",
            "نرخ",
            "تعرفه",
            "میلیون",
            "میلیارد",
            # 4. عملگرهای مقایسه‌ای و منطقی (Comparison & Range Operators)
            "از",
            "تا",
            "بین",
            "بازه",
            "محدوده",
            "برابر",
            "معادل",
            "مساوی",
            "بزرگتر",
            "کوچکتر",
            "کمتر",
            "بیشتر",
            "حداکثر",
            "حداقل",
            "اقل",
            "اکثر",
            "بالاتر",
            "پایین‌تر",
            "کمترین",
            "بیشترین",
            "نزدیکتر",
            "دورتر",
            "شامل",
            "غیر",
            "بدون",
            # 5. عملگرهای آماری و تجمیعی (Aggregation & Statistical Operators)
            "کل",
            "مجموع",
            "جمع",
            "میانگین",
            "متوسط",
            "شمارش",
            "تنوع",
            "یکتا",
            "متمایز",
            "بخش",
            "سهم",
            "نسبت",
            "تفاضل",
            "اختلاف",
            "رشد",
            "افت",
            "تغییر",
            # 6. عناصر ساختاری اسناد و جداول (Structural Elements)
            "جدول",
            "ستون",
            "سطر",
            "شیت",
            "ورقه",
            "فایل",
            "سند",
            "پروژه",
            "گزارش",
            "منبع",
            "ماتریس",
            "فیلد",
            "داده",
            # 7. اصطلاحات ساختاری انگلیسی (English Structural Terms)
            "year",
            "month",
            "day",
            "date",
            "time",
            "hour",
            "price",
            "amount",
            "cost",
            "sum",
            "total",
            "avg",
            "average",
            "min",
            "minimum",
            "max",
            "maximum",
            "count",
            "num",
            "number",
            "id",
            "code",
            "type",
            "category",
            "group",
            "status",
            "row",
            "col",
            "column",
            "table",
            "sheet",
            "file",
            "diff",
            "difference",
            "rate",
            "percent",
        }
        raw_hazm_stopwords = set(hazm.stopwords_list())
        self.general_stopwords = raw_hazm_stopwords | TEXT_ANALYSIS_ENGLISH_STOPWORDS
        self.relational_stopwords = self.general_stopwords - self.domain_protected_terms
        self.stopwords = self.relational_stopwords  # Backward compatibility attribute

    def normalize(self, text: str) -> str:
        """Apply Unicode normalization followed by Hazm normalization."""
        if not text:
            return ""
        return self.normalizer.normalize(normalize_persian_text(text))

    def canonical_forms(self, token: str) -> tuple[str, ...]:
        """Extract root forms deterministically."""
        clean = token.strip().lower()
        if not clean:
            return ()
        lemma = self.lemmatizer.lemmatize(clean)
        return _cached_canonical_forms(clean, lemma)

    def analyze(
        self,
        text: str,
        *,
        remove_stopwords: bool = True,
        profile: Literal["general", "relational"] = "general",
        expand_forms: bool = False,
    ) -> list[str]:
        """Analyze text into canonical tokens for indexing or query intent matching.

        When expand_forms=False (default for BM25), returns a single canonical token per word
        so document length is not artificially inflated.
        """
        if not text:
            return []
        norm = self.normalize(text)
        raw_tokens = self.tokenizer.tokenize(norm)

        active_stopwords = (
            self.relational_stopwords
            if profile == "relational"
            else self.general_stopwords
        )

        tokens: list[str] = []
        for raw in raw_tokens:
            clean = raw.strip().lower()
            if not clean or _PUNCTUATION_RE.match(clean):
                continue

            forms = self.canonical_forms(clean)
            if not forms:
                continue

            if expand_forms:
                for form in forms:
                    if not remove_stopwords or form not in active_stopwords:
                        tokens.append(form)
            else:
                # Single canonical token per surface word
                canonical = forms[0]
                if not remove_stopwords or canonical not in active_stopwords:
                    tokens.append(canonical)

        return tokens


TEXT_ANALYZER = PersianTextAnalyzer()
