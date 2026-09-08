from src.rag.ingestion.pdf_rtl import (
    logical_words_from_visual_order,
    spatial_blocks_to_logical_text,
)
from src.utils.persian_normalizer import normalize_persian_text


def _word(x0, text, block=0, line=0, word=0):
    return (x0, 10.0, x0 + 20.0, 20.0, text, block, line, word)


def test_spatial_rtl_repair_reverses_persian_words():
    words = [
        _word(10, "نمایید", word=0),
        _word(40, "مراجعه", word=1),
        _word(80, "سامانه", word=2),
        _word(120, "به", word=3),
    ]

    assert spatial_blocks_to_logical_text(words) == ["به سامانه مراجعه نمایید"]


def test_spatial_rtl_repair_preserves_embedded_ltr_run():
    visual = ["شد.", "پردازش", "United", "Nations", "در"]

    assert logical_words_from_visual_order(visual) == [
        "در",
        "United",
        "Nations",
        "پردازش",
        "شد.",
    ]


def test_presentation_form_repair_restores_logical_word_and_character_order():
    visual = "ﻦﻴﻫﺎﺷ ﯽﻃﺎﺴﻗﺍ ﺪﻳﺮﺧ ﻂﻳﺍﺮﺷ"

    assert normalize_persian_text(visual) == "شرایط خرید اقساطی شاهین"


def test_presentation_form_repair_keeps_mixed_latin_readable():
    assert normalize_persian_text("(ﻓﺮﻭﺵSales)") == "فروش (Sales)"


def test_spatial_rtl_repair_does_not_double_reverse_presentation_form_words():
    words = [
        _word(10, "ﺷﺎﻫﯿﻦ", word=0),
        _word(60, "ﺍﻗﺴﺎﻃﯽ", word=1),
        _word(120, "ﺧﺮﯾﺪ", word=2),
        _word(170, "ﺷﺮﺍﯾﻂ", word=3),
    ]

    assert spatial_blocks_to_logical_text(words) == ["شرایط خرید اقساطی شاهین"]
