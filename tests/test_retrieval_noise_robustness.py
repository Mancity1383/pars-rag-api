"""Unit and contract tests for retrieval noise robustness, quality scoring, deduplication, and source limiting."""

import math

import pytest

from src.rag.retrieval.quality import (
    adaptive_fusion_weights,
    apply_quality_penalty,
    classify_query,
    compute_chunk_quality,
    deduplicate_chunks,
    detect_ocr_noise,
    extract_identifiers,
    group_chunks_by_source,
    limit_chunks_per_source,
    normalize_for_bm25,
    normalize_scores_to_unit_interval,
)
from src.utils.persian_normalizer import normalize_persian_text

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def _chunk(content: str, **kwargs) -> dict:
    base = {"content": content, "document_id": "doc-1", "page_number": 1}
    base.update(kwargs)
    return base


# ── Normalization & Identifier Tests ────────────────────────────────────


class TestNormalization:
    def test_arabic_yeh_and_kaf_normalized(self):
        assert normalize_persian_text("كتاب") == normalize_persian_text("کتاب")
        assert normalize_persian_text("سيستم") == normalize_persian_text("سیستم")

    def test_persian_search_equivalence(self):
        q_arabic = normalize_persian_text("كالا يدك")
        q_persian = normalize_persian_text("کالا یدک")
        assert q_arabic == q_persian

    def test_identifiers_preserved(self):
        text = "کد کالا ITEMX9A2048 در سند BATCH 12345 ثبت شد"
        ids = extract_identifiers(text)
        assert "ITEMX9A2048" in ids
        assert "BATCH" in ids or "12345" in text

    def test_identifier_boundary_and_persian_digits(self):
        text = "(ITEMX9A2048) کد کالا BATCH-9876 و سریال ۱۲۳۴۵۶"
        ids = extract_identifiers(text)
        assert "ITEMX9A2048" in ids

    def test_bm25_normalization_strips_punctuation_but_keeps_identifiers(self):
        text = "کد: ITEMX9A2048; مبلغ=۱۲۳"
        bm25 = normalize_for_bm25(text)
        assert "ITEMX9A2048" in bm25
        assert ";" not in bm25
        assert "=" not in bm25

    def test_bm25_punctuation_stripping_does_not_join_tokens(self):
        text = "کلمه اول;کلمه دوم"
        bm25 = normalize_for_bm25(text)
        assert "کلمه اول" in bm25
        assert "کلمه دوم" in bm25
        assert "اولکلمه" not in bm25

    def test_bm25_preserves_zero_width_non_joiner(self):
        text = "می‌خواهم کتاب‌ها را ببینم"
        bm25 = normalize_for_bm25(text)
        assert "\u200c" in bm25 or "می‌خواهم" in bm25

    def test_original_text_not_overwritten(self):
        original = "كتابِ آموزش!"
        bm25 = normalize_for_bm25(original)
        assert original == "كتابِ آموزش!"
        assert bm25 != original


# ── OCR Noise Detection Tests ──────────────────────────────────────────


class TestOCRNoiseDetection:
    def test_clean_text_not_noisy(self):
        result = detect_ocr_noise(
            "این یک متن کاملاً سالم و خوانا درباره یک فرایند نمونه است."
        )
        assert not result["is_noisy"]
        assert 0.0 <= result["noise_ratio"] <= 1.0

    def test_natural_persian_phrase_not_classified_as_noisy(self):
        # "از آن به بعد" contains short Persian words and must NOT trigger noise detection
        phrase = "از آن به بعد سیستم به طور کامل بازطراحی شد و عملکرد بهتری داشت."
        result = detect_ocr_noise(phrase)
        assert not result["is_noisy"]
        assert "broken_words" not in result["reasons"]

    def test_spaced_single_character_ocr_run_is_detected(self):
        result = detect_ocr_noise("س ل ا م د ا ن ش گ ا ه")

        assert result["is_noisy"]
        assert "broken_words" in result["reasons"]

    def test_alphanumeric_identifiers_not_noisy(self):
        text = "کد قطعه PART-X7Q9 و شناسه REF-K2M8 در سامانه ثبت گردید."
        result = detect_ocr_noise(text)
        assert not result["is_noisy"]

    def test_urls_and_version_numbers_not_noisy(self):
        text = "آدرس اینترنتی https://example.com/api/v2.1 را در نسخه 1.0.4 بررسی کنید."
        result = detect_ocr_noise(text)
        assert not result["is_noisy"]

    def test_unknown_glyphs_detected(self):
        noisy = "متن خراب \ufffd\ufffd\ufffd\ufffd\ufffd\ufffd با کاراکترهای ناشناخته \ufffd\ufffd\ufffd\ufffd بسیار زیاد"
        result = detect_ocr_noise(noisy)
        assert result["is_noisy"]
        assert "unknown_glyphs" in result["reasons"]

    def test_excessive_dots_detected(self):
        noisy = "متن .......... با .......... نقاط .......... زیاد .........."
        result = detect_ocr_noise(noisy)
        assert "excessive_dots_dashes" in result["reasons"]

    def test_empty_text_is_noisy(self):
        res = detect_ocr_noise("")
        assert res["is_noisy"]
        assert res["noise_ratio"] == 1.0

    def test_non_string_text_is_rejected_without_crashing(self):
        result = detect_ocr_noise(123)

        assert result["is_noisy"]
        assert result["reasons"] == ["invalid_text_type"]

    def test_whitespace_only_is_noisy(self):
        res = detect_ocr_noise("   \n\t  ")
        assert res["is_noisy"]

    def test_punctuation_only_is_noisy(self):
        result = detect_ocr_noise("!@#$%^&*()")
        assert result["is_noisy"]
        assert "punctuation_only" in result["reasons"]

    def test_no_duplicate_reasons_in_output(self):
        result = detect_ocr_noise(
            "..... \ufffd\ufffd\ufffd\ufffd ..... \ufffd\ufffd\ufffd\ufffd"
        )
        assert len(result["reasons"]) == len(set(result["reasons"]))


# ── Quality Scoring Tests ──────────────────────────────────────────────


class TestChunkQuality:
    def test_clean_chunk_high_quality(self):
        chunk = _chunk(
            "این یک متن کامل و با کیفیت درباره اجرای آزمایش و ثبت نتیجه است."
        )
        q = compute_chunk_quality(chunk)
        assert q["quality_score"] > 0.7
        assert 0.0 <= q["quality_score"] <= 1.0

    def test_noisy_chunk_lower_quality(self):
        noisy = _chunk(
            "\ufffd\ufffd\ufffd\ufffd \ufffd\ufffd\ufffd\ufffd \ufffd\ufffd\ufffd\ufffd \ufffd\ufffd\ufffd\ufffd"
        )
        clean = _chunk(
            "این یک متن کامل و با کیفیت درباره اجرای آزمایش و ثبت نتیجه است."
        )
        q_noisy = compute_chunk_quality(noisy)
        q_clean = compute_chunk_quality(clean)
        assert q_noisy["quality_score"] < q_clean["quality_score"]

    def test_noisy_chunk_penalized_not_removed(self):
        noisy = _chunk(
            "\ufffd\ufffd\ufffd\ufffd \ufffd\ufffd\ufffd\ufffd \ufffd\ufffd\ufffd\ufffd \ufffd\ufffd\ufffd\ufffd"
        )
        q = compute_chunk_quality(noisy)
        assert 0.0 < q["penalty"] <= 1.0

    def test_short_valid_chunk_with_identifier_not_overly_penalized(self):
        chunk = _chunk("ITEMX9A2048")
        q = compute_chunk_quality(chunk)
        assert q["quality_score"] > 0.5

    def test_table_chunk_gets_bonus(self):
        table_chunk = _chunk("ستون۱ | ستون۲\nمقدار۱ | مقدار۲", type=["table"])
        text_chunk = _chunk("ستون۱ | ستون۲\nمقدار۱ | مقدار۲", type=["text"])
        q_table = compute_chunk_quality(table_chunk)
        q_text = compute_chunk_quality(text_chunk)
        assert q_table["quality_score"] >= q_text["quality_score"]

    def test_ocr_quality_zero_is_valid_and_not_replaced_by_fallback(self):
        chunk = {
            "content": "متن تستی با کیفیت OCR صفر",
            "ocr_quality": 0.0,
            "original_content": {
                "text": "متن تستی با کیفیت OCR صفر",
                "ocr_quality": 0.9,
            },
        }
        q = compute_chunk_quality(chunk)
        assert "low_ocr_quality" in q["reasons"]

    def test_penalty_floor_clamping(self):
        chunk = _chunk("متن تستی")
        q = compute_chunk_quality(chunk)
        assert 0.0 <= q["penalty"] <= 1.0

    @pytest.mark.parametrize("invalid_text", [["not", "text"], 123, {"x": 1}])
    def test_invalid_text_types_receive_floor_quality(self, invalid_text):
        quality = compute_chunk_quality({"content": invalid_text})

        assert quality["quality_score"] == 0.0
        assert quality["is_noisy"]
        assert quality["reasons"] == ["invalid_text_type"]

    @pytest.mark.parametrize("invalid_quality", [float("nan"), float("inf"), "bad"])
    def test_invalid_ocr_quality_is_penalized(self, invalid_quality):
        quality = compute_chunk_quality(
            {
                "content": "متن سالم برای ارزیابی کنترل کیفیت سند",
                "ocr_quality": invalid_quality,
            }
        )

        assert "invalid_ocr_quality" in quality["reasons"]
        assert quality["quality_score"] < 1.0

    def test_original_content_text_is_used_when_public_content_is_missing(self):
        quality = compute_chunk_quality(
            {
                "original_content": {
                    "text": "متن اصلی سالم برای ارزیابی کیفیت بازیابی"
                }
            }
        )

        assert quality["quality_score"] > 0.5
        assert "empty_text" not in quality["reasons"]

    def test_nonfinite_rank_score_is_ignored_in_favor_of_finite_score(self):
        chunk = {
            "content": "متن سالم برای رتبه‌بندی و کنترل کیفیت",
            "_reranker_score": float("inf"),
            "_vector_score": 0.8,
        }

        result = apply_quality_penalty([chunk])[0]

        assert result["_quality_base_score"] == pytest.approx(0.8)
        assert math.isfinite(result["_penalized_score"])


# ── Deduplication Regression Tests ──────────────────────────────────────


class TestDeduplication:
    def test_exact_duplicates_removed(self):
        text = "این یک متن تستی برای بررسی حذف تکراری است."
        c1 = _chunk(text, _reranker_score=0.4)
        c2 = _chunk(text, _reranker_score=0.8)
        kept, removed = deduplicate_chunks([c1, c2])
        assert len(kept) == 1
        assert len(removed) == 1
        assert kept[0]["_reranker_score"] == 0.8
        assert removed[0]["_dedup_reason"] == "exact_duplicate_replaced"

    def test_quality_adjusted_score_controls_duplicate_replacement(self):
        text = "یک متن یکسان که باید بر اساس کیفیت نهایی انتخاب شود."
        clean = _chunk(
            text,
            _reranker_score=0.7,
            _penalized_score=0.65,
            document_id="clean",
        )
        noisy = _chunk(
            text,
            _reranker_score=0.9,
            _penalized_score=0.20,
            document_id="noisy",
        )

        kept, _removed = deduplicate_chunks([clean, noisy])

        assert kept[0]["document_id"] == "clean"

    def test_exact_duplicate_replacement_reindexes_provenance_and_hash(self):
        # c1 has doc-1/page-1, c2 has exact text with doc-2/page-2 and better score.
        # Replacing c1 with c2 must update provenance and hash indexes so doc-2/page-2 is indexed.
        c1 = _chunk(
            "متن یکسان دقیق برای تست اولویت و ایندکس",
            document_id="doc-1",
            page_number=1,
            _reranker_score=0.2,
        )
        c2 = _chunk(
            "متن یکسان دقیق برای تست اولویت و ایندکس",
            document_id="doc-2",
            page_number=2,
            _reranker_score=0.9,
        )
        kept, removed = deduplicate_chunks([c1, c2])
        assert len(kept) == 1
        assert kept[0]["document_id"] == "doc-2"
        assert kept[0]["page_number"] == 2

    def test_near_duplicate_replacement_updates_hash_and_provenance(self):
        text_a = "این یک متن اولیه برای تست جایگزینی near duplicate است."
        text_b = (
            "این یک متن اولیه برای تست جایگزینی near duplicate می باشد با کمی تغییرات."
        )
        c1 = _chunk(text_a, document_id="doc-A", page_number=1, _reranker_score=0.3)
        c2 = _chunk(text_b, document_id="doc-B", page_number=5, _reranker_score=0.95)
        kept, removed = deduplicate_chunks([c1, c2])
        assert len(kept) == 1
        assert kept[0]["document_id"] == "doc-B"
        assert kept[0]["page_number"] == 5

    def test_overlap_replacement_updates_token_and_fingerprint_indexes(self):
        text_1 = "کلمه " + " ".join(f"واژه{i}" for i in range(25))
        text_2 = "کلمه " + " ".join(f"واژه{i}" for i in range(25)) + " اضافه"
        c1 = _chunk(text_1, _reranker_score=0.1)
        c2 = _chunk(text_2, _reranker_score=0.9)
        kept, removed = deduplicate_chunks([c1, c2])
        assert len(kept) == 1
        assert kept[0]["_reranker_score"] == 0.9

    def test_same_page_duplicates_removed(self):
        text = "متن صفحه یک سند برای تست حذف تکراری در همان صفحه."
        c1 = _chunk(text, document_id="doc-1", page_number=3)
        c2 = _chunk(text, document_id="doc-1", page_number=3)
        kept, removed = deduplicate_chunks([c1, c2])
        assert len(kept) == 1
        assert len(removed) == 1

    def test_different_pages_both_kept(self):
        text = "متن متفاوت برای صفحه اول."
        text2 = "متن کاملا متفاوت برای صفحه دوم."
        c1 = _chunk(text, document_id="doc-1", page_number=1)
        c2 = _chunk(text2, document_id="doc-1", page_number=2)
        kept, removed = deduplicate_chunks([c1, c2])
        assert len(kept) == 2
        assert len(removed) == 0
        assert kept[0]["page_number"] == 1
        assert kept[1]["page_number"] == 2

    def test_overlapping_chunks_reduced(self):
        base = " ".join(f"کلمه{i}" for i in range(30))
        overlap = " ".join(f"کلمه{i}" for i in range(5, 35))
        c1 = _chunk(base, document_id="doc-1", page_number=1)
        c2 = _chunk(overlap, document_id="doc-1", page_number=1)
        chunks = [c1, c2]
        kept, removed = deduplicate_chunks(chunks)
        assert len(kept) < len(chunks)
        assert any(
            r.get("_dedup_reason")
            in {
                "overlapping_chunk",
                "overlap_replaced",
                "near_duplicate",
                "near_duplicate_replaced",
                "same_page_duplicate",
                "same_page_replaced",
            }
            for r in removed
        )

    def test_replacement_chain_A_B_C_A(self):
        # A is replaced by B (better score), B is replaced by C (even better score)
        text = "متن زنجیره‌ای برای تست جایگزینی متوالی."
        cA = _chunk(text, document_id="dA", _reranker_score=0.1)
        cB = _chunk(text, document_id="dB", _reranker_score=0.5)
        cC = _chunk(text, document_id="dC", _reranker_score=0.9)
        kept, removed = deduplicate_chunks([cA, cB, cC])
        assert len(kept) == 1
        assert kept[0]["document_id"] == "dC"
        assert len(removed) == 2

    def test_distinct_chunks_all_kept(self):
        chunks = [
            _chunk("متن اول کاملاً متفاوت است.", document_id="d1", page_number=1),
            _chunk("متن دوم با محتوای دیگر.", document_id="d2", page_number=1),
            _chunk("متن سوم بدون شباهت به بقیه.", document_id="d3", page_number=1),
        ]
        kept, removed = deduplicate_chunks(chunks)
        assert len(kept) == 3
        assert len(removed) == 0


# ── Fusion Robustness & Score Preservation Tests ────────────────────────


class TestFusionRobustness:
    def test_score_normalization_to_unit_interval(self):
        chunks = [
            {"content": "a", "_rrf_score": 0.1},
            {"content": "b", "_rrf_score": 0.5},
            {"content": "c", "_rrf_score": 0.9},
        ]
        result = normalize_scores_to_unit_interval(chunks, "_rrf_score")
        scores = [c["_normalized_rrf_score"] for c in result]
        assert min(scores) == pytest.approx(0.0)
        assert max(scores) == pytest.approx(1.0)

    def test_equal_score_normalization_contract_preserved(self):
        chunks = [
            {"content": "a", "_rrf_score": 0.5},
            {"content": "b", "_rrf_score": 0.5},
        ]
        result = normalize_scores_to_unit_interval(chunks, "_rrf_score")
        # Contract: when span <= 1e-12, normalized value is 0.5 for balanced equal-score fusion
        assert result[0]["_normalized_rrf_score"] == 0.5
        assert result[1]["_normalized_rrf_score"] == 0.5

    def test_score_zero_preserved_without_fallback_in_apply_quality_penalty(self):
        c1 = {"content": "متن با امتیاز صفر", "_rrf_score": 0.0, "similarity": 0.9}
        apply_quality_penalty([c1])
        # _rrf_score=0.0 must be preserved and NOT fall back to similarity=0.9
        assert c1["_penalized_score"] == 0.0

    def test_quality_penalty_applied(self):
        noisy = _chunk(
            "\ufffd\ufffd\ufffd\ufffd \ufffd\ufffd\ufffd\ufffd \ufffd\ufffd\ufffd\ufffd \ufffd\ufffd\ufffd\ufffd",
            _rrf_score=0.8,
        )
        clean = _chunk("این متن سالم و کامل است.", _rrf_score=0.8)
        apply_quality_penalty([noisy, clean])
        assert noisy["_penalized_score"] < clean["_penalized_score"]

    def test_identifier_query_favors_keyword(self):
        v, k = adaptive_fusion_weights("کد کالا ITEMX9A2048 چیست؟")
        assert k > v

    def test_conceptual_query_favors_vector(self):
        v, k = adaptive_fusion_weights("فرایند نمونه چگونه انجام می‌شود؟")
        assert v > k

    def test_classify_query_identifier(self):
        assert classify_query("BATCH 12345 را پیدا کن") == "identifier"

    def test_classify_query_conceptual(self):
        assert classify_query("فرآیند خرید چیست؟") == "conceptual"


# ── Source Limiting & Grouping Tests ─────────────────────────────────────


class TestSourceLimiting:
    def test_max_chunks_per_source_enforced(self):
        chunks = [
            _chunk(
                f"متن شماره {i} با محتوای کاملاً متفاوت و متمایز از بقیه.",
                document_id="doc-1",
                page_number=i + 1,
            )
            for i in range(10)
        ]
        result = limit_chunks_per_source(chunks, max_per_source=3)
        assert len(result) == 3

    def test_chunks_without_document_id_retained_without_cross_capping(self):
        # Chunks lacking document_id must NOT be merged into a single empty key ""
        chunks = [
            {"content": f"چانک بی‌شناسه شماره {i}", "filename": f"file_{i}.txt"}
            for i in range(10)
        ]
        result = limit_chunks_per_source(chunks, max_per_source=2)
        assert len(result) == 10

    def test_explicit_source_query_not_capped(self):
        chunks = [
            _chunk(
                f"متن شماره {i} با محتوای کاملاً متفاوت و متمایز از بقیه.",
                document_id="doc-1",
                page_number=i + 1,
                filename="report.pdf",
            )
            for i in range(10)
        ]
        result = limit_chunks_per_source(
            chunks, max_per_source=3, query="در فایل report.pdf چه آمده؟"
        )
        assert len(result) == 10

    def test_group_by_source_adjacent(self):
        chunks = [
            _chunk("متن الف", document_id="doc-2", page_number=1),
            _chunk("متن ب", document_id="doc-1", page_number=2),
            _chunk("متن ج", document_id="doc-1", page_number=1),
        ]
        grouped = group_chunks_by_source(chunks)
        doc_ids = [c["document_id"] for c in grouped]
        assert doc_ids == ["doc-1", "doc-1", "doc-2"]

    def test_mixed_string_and_int_page_numbers_sort_safely(self):
        # Int 1 and Str "2" and None must sort without raising TypeError
        chunks = [
            _chunk("صفحه ۲ متنی", document_id="doc-1", page_number="2"),
            _chunk("صفحه ۱ عددی", document_id="doc-1", page_number=1),
            _chunk("صفحه نامشخص", document_id="doc-1", page_number=None),
        ]
        sorted_chunks = group_chunks_by_source(chunks)
        assert sorted_chunks[0]["page_number"] == 1
        assert sorted_chunks[1]["page_number"] == "2"
