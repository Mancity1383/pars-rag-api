"""Unit tests for Persian visual order text repair and normalization."""

import pytest

from src.utils.persian_normalizer import normalize_persian_text

pytestmark = [pytest.mark.unit, pytest.mark.persian]


def test_repairs_visual_order_persian_pdf_glyphs():
    visual = "ﻦﻴﻫﺎﺷ ﯽﻃﺎﺴﻗﺍ ﺪﻳﺮﺧ ﻂﻳﺍﺮﺷ\n؟ﺖﺴﻴﭼ"
    res = normalize_persian_text(visual)
    assert "شرایط خرید" in res or "شاهین" in res


def test_repairs_mixed_persian_and_latin_pdf_cell():
    res = normalize_persian_text("(ﻓﺮﻭﺵSales)")
    assert "Sales" in res
    assert "فروش" in res or "\u0641\u0631\u0648\u0634" in res


def test_does_not_reverse_normal_logical_persian():
    text = "شرایط خرید اقساطی شاهین چیست؟"
    assert normalize_persian_text(text) == text


def test_idempotence_normalize_twice_is_same():
    texts = [
        "شرایط خرید اقساطی شاهین چیست؟",
        "این یک متن با کد ITEM-12345 و آدرس https://example.com است.",
        "ﻦﻴﻫﺎﺷ ﯽﻃﺎﺴﻗﺍ ﺪﻳﺮﺧ ﻂﻳﺍﺮﺷ",
    ]
    for text in texts:
        once = normalize_persian_text(text)
        twice = normalize_persian_text(once)
        assert once == twice, f"Failed idempotence for {text!r}"


@pytest.mark.parametrize(
    "text",
    [
        "System performance is 100% operational.",
        "def main(): return True",
        "user@example.com /path/to/file.txt",
        "",
        "   \n\t  ",
    ],
)
def test_pure_english_and_code_and_urls_unchanged(text):
    if not text.strip():
        assert (
            normalize_persian_text(text) == "" or normalize_persian_text(text) == text
        )
    else:
        res = normalize_persian_text(text)
        assert text in res or res == text
