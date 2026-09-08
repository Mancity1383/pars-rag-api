import math

import pytest

from src.rag.retrieval.bm25 import BM25Okapi, tokenize_for_bm25

pytestmark = pytest.mark.unit


def test_bm25_ranks_relevant_persian_document_first():
    documents = [
        "شرایط بازپرداخت وام بانکی شامل تعداد اقساط و نرخ سود است",
        "راهنمای نصب نرم‌افزار حسابداری روی ویندوز",
        "شیوه آبیاری و نگهداری گیاهان آپارتمانی",
    ]
    index = BM25Okapi(documents)

    ranked = index.rank("اقساط و بازپرداخت وام چگونه است؟")

    assert ranked[0][0] == 0
    assert ranked[0][1] > ranked[1][1]


def test_bm25_tokenizer_normalizes_arabic_persian_variants():
    assert tokenize_for_bm25("شرايط بازپرداخت") == tokenize_for_bm25("شرایط بازپرداخت")


def test_bm25_empty_corpus_returns_empty_scores_and_ranking():
    index = BM25Okapi([])

    assert index.get_scores("وام") == []
    assert index.rank("وام") == []


def test_bm25_empty_query_returns_zero_for_every_document():
    index = BM25Okapi(["وام بانکی", "نصب نرم افزار"])

    assert index.get_scores("   ") == [0.0, 0.0]


def test_bm25_unknown_terms_do_not_create_false_positive_scores():
    index = BM25Okapi(["راهنمای نگهداری موتور", "برنامه بازرسی تجهیزات"])

    assert index.get_scores("زیست‌فناوری") == [0.0, 0.0]


def test_bm25_preserves_identifiers_and_normalizes_persian_digits():
    index = BM25Okapi(
        [
            "وضعیت سفارش ORD-X9A2048 ثبت شده است",
            "وضعیت سفارش ORD-X9A9999 ثبت شده است",
        ]
    )

    ranked = index.rank("پیگیری ORD-X9A۲۰۴۸")

    assert ranked[0][0] == 0
    assert ranked[0][1] > ranked[1][1]


def test_bm25_full_length_normalization_penalizes_longer_document():
    index = BM25Okapi(
        [
            "توربین",
            "توربین سامانه کنترل فشار دما جریان نگهداری بازرسی",
        ],
        b=1.0,
    )

    short_score, long_score = index.get_scores("توربین")

    assert short_score > long_score > 0.0


def test_bm25_b_zero_disables_document_length_normalization():
    index = BM25Okapi(
        [
            "توربین",
            "توربین سامانه کنترل فشار دما جریان نگهداری بازرسی",
        ],
        b=0.0,
    )

    short_score, long_score = index.get_scores("توربین")

    assert short_score == pytest.approx(long_score)


def test_bm25_document_term_frequency_saturates():
    index = BM25Okapi(
        ["موتور", "موتور موتور موتور موتور"],
        b=0.0,
    )

    single_score, repeated_score = index.get_scores("موتور")

    assert repeated_score > single_score
    assert repeated_score < single_score * 4


def test_bm25_rare_term_has_more_weight_than_ubiquitous_term():
    index = BM25Okapi(
        [
            "مشترک نایاب",
            "مشترک جایگزین",
            "مشترک عمومی",
        ]
    )

    rare_score = index.get_scores("نایاب")[0]
    common_score = index.get_scores("مشترک")[0]

    assert rare_score > common_score > 0.0


def test_bm25_rank_keeps_input_order_for_ties_and_honors_limit():
    index = BM25Okapi(["الف", "ب", "ج"])

    assert index.rank("عبارت ناشناخته", limit=2) == [(0, 0.0), (1, 0.0)]


def test_bm25_k3_disabled_applies_linear_query_term_frequency():
    index = BM25Okapi(["موتور"], k3=0.0)

    single_score = index.get_scores("موتور")[0]
    repeated_score = index.get_scores("موتور موتور موتور")[0]

    assert repeated_score == pytest.approx(single_score * 3)


def test_bm25_identifier_channel_deduplicates_canonical_aliases():
    aliases = tokenize_for_bm25(
        "قرارداد AB-1403-125 و ab-1403-125 و AB-۱۴۰۳-۱۲۵"
    )

    assert aliases.count("ab-1403-125") == 1
    # Partial analyzer evidence remains available at natural occurrence count.
    assert aliases.count("۱۴۰۳") == 3
    assert aliases.count("۱۲۵") == 3


def test_bm25_identifier_dual_granularity_has_no_full_token_duplication():
    tokens = tokenize_for_bm25("قرارداد AB-1403-125")

    assert tokens.count("ab-1403-125") == 1
    assert "۱۴۰۳" in tokens
    assert "۱۲۵" in tokens


def test_bm25_identifier_ignores_trailing_sentence_punctuation():
    plain = tokenize_for_bm25("اطلاعات قرارداد CTR-1400-00000")
    punctuated = tokenize_for_bm25("اطلاعات قرارداد CTR-1400-00000.")

    assert plain == punctuated
    assert punctuated.count("ctr-1400-00000") == 1


def test_bm25_identifier_keeps_internal_dots_but_drops_sentence_dot():
    assert tokenize_for_bm25("نسخه v1.2.3.").count("v1.2.3") == 1


def test_bm25_skips_full_identifier_if_analyzer_also_emits_it(monkeypatch):
    from src.rag.retrieval import text_signals

    monkeypatch.setattr(
        type(text_signals.TEXT_ANALYZER),
        "analyze",
        lambda _self, *_args, **_kwargs: ["قرارداد", "ab-۱۴۰۳-۱۲۵"],
    )

    tokens = text_signals.tokenize_preserving_identifiers("قرارداد AB-1403-125")

    assert tokens == ["ab-1403-125", "قرارداد"]


def test_bm25_exact_identifier_outranks_partial_and_near_match():
    index = BM25Okapi(
        [
            "قرارداد AB-1403-125",
            "قرارداد AB 1403 125",
            "قرارداد AB-1403-999",
        ]
    )

    exact, partial, near_match = index.get_scores("AB-1403-125")

    assert exact > partial > 0.0
    assert exact > near_match > 0.0


def test_bm25_matches_reference_formula_exactly():
    index = BM25Okapi(
        ["موتور", "موتور موتور", "توربین"],
        k1=1.5,
        b=0.75,
        k3=8.0,
    )

    actual = index.get_scores("موتور موتور")
    document_count = 3
    document_frequency = 2
    idf = math.log(
        1.0
        + (document_count - document_frequency + 0.5)
        / (document_frequency + 0.5)
    )
    average_length = 4.0 / 3.0
    query_weight = (2.0 * (8.0 + 1.0)) / (2.0 + 8.0)
    expected = []
    for term_frequency, document_length in ((1, 1), (2, 2), (0, 1)):
        length_normalization = 1.0 - 0.75 + 0.75 * (
            document_length / average_length
        )
        expected.append(
            query_weight
            * idf
            * (term_frequency * (1.5 + 1.0))
            / (term_frequency + 1.5 * length_normalization)
            if term_frequency
            else 0.0
        )

    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"k1": -0.01}, "k1"),
        ({"k1": float("nan")}, "k1"),
        ({"k1": float("inf")}, "k1"),
        ({"b": -0.01}, "b"),
        ({"b": 1.01}, "b"),
        ({"b": float("nan")}, "b"),
        ({"k3": -0.01}, "k3"),
        ({"k3": float("inf")}, "k3"),
    ],
)
def test_bm25_rejects_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        BM25Okapi(["موتور"], **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k1": 0.0},
        {"b": 0.0},
        {"b": 1.0},
        {"k3": 0.0},
    ],
)
def test_bm25_accepts_valid_boundary_parameters(kwargs):
    scores = BM25Okapi(["موتور"], **kwargs).get_scores("موتور")

    assert len(scores) == 1
    assert math.isfinite(scores[0])
    assert scores[0] > 0.0


def test_bm25_negative_limit_returns_no_results():
    index = BM25Okapi(["الف", "ب", "ج"])

    assert index.rank("الف", limit=-1) == []


@pytest.mark.parametrize(
    "limit",
    [float("nan"), float("inf"), 1.5, "2", "invalid"],
)
def test_bm25_rejects_invalid_limit(limit):
    index = BM25Okapi(["الف"])

    with pytest.raises(ValueError, match="limit"):
        index.rank("الف", limit=limit)


@pytest.mark.parametrize("documents", ["یک سند", b"one document", None])
def test_bm25_rejects_non_corpus_document_input(documents):
    with pytest.raises(TypeError, match="documents"):
        BM25Okapi(documents)


def test_bm25_rejects_non_string_corpus_members():
    with pytest.raises(TypeError, match="every document"):
        BM25Okapi(["سند معتبر", None])
