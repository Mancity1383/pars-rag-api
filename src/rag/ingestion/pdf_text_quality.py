"""Text and page-coverage quality gates shared by PDF parsers."""

import re
import unicodedata
from collections import defaultdict

from src.utils.persian_normalizer import normalize_persian_text

CRITICAL_NATIVE_TEXT_REASONS = frozenset(
    {
        "fragmented_rtl_words",
        "invalid_or_mojibake_glyphs",
        "spaced_latin_words",
    }
)

_PRIVATE_USE = re.compile("[\ue000-\uf8ff\U000f0000-\U000ffffd]")
_MOJIBAKE = re.compile(r"(?:Ã.|Â.|â€|ï¿½|\ufffd)")
_CID_PLACEHOLDER = re.compile(r"\(cid\s*:\s*\d+\s*\)", re.IGNORECASE)
_REPEATED_NOISE = re.compile(r"([^\w\s])\1{4,}", re.UNICODE)
_CODE_SIGNAL = re.compile(
    r"(?m)^\s*(?:def |class |from |import |return |if |for |while |"
    r"SELECT |INSERT |UPDATE |CREATE |```)|[{};]{2,}"
)
_SPACED_LATIN_WORD = re.compile(r"(?<![A-Za-z])(?:[A-Za-z]\s+){3,}[A-Za-z](?![A-Za-z])")


def evaluate_text_quality(text):
    """Score extracted text without assuming a particular language or domain."""
    normalized = normalize_persian_text(text or "")
    if not normalized:
        return {
            "score": 0.0,
            "characters": 0,
            "reasons": ["empty_text"],
        }

    characters = len(normalized)
    alpha_tokens = re.findall(
        r"[^\W\d_]+(?:\u200c[^\W\d_]+)*", normalized, flags=re.UNICODE
    )
    alpha_characters = max(1, sum(len(token) for token in alpha_tokens))
    long_token_ratio = (
        sum(len(token) for token in alpha_tokens if len(token) >= 16) / alpha_characters
    )
    isolated_alpha_ratio = (
        sum(len(token) == 1 for token in alpha_tokens) / len(alpha_tokens)
        if alpha_tokens
        else 0.0
    )
    rtl_alpha_tokens = [
        token
        for token in alpha_tokens
        if sum(
            ("\u0600" <= character <= "\u06ff" or character == "\u200c")
            for character in token
        )
        >= max(1, len(token) * 0.6)
    ]
    rtl_token_ratio = len(rtl_alpha_tokens) / max(1, len(alpha_tokens))
    short_rtl_token_ratio = (
        sum(len(token) <= 2 for token in rtl_alpha_tokens) / len(rtl_alpha_tokens)
        if rtl_alpha_tokens
        else 0.0
    )
    mean_rtl_token_length = (
        sum(len(token) for token in rtl_alpha_tokens) / len(rtl_alpha_tokens)
        if rtl_alpha_tokens
        else 0.0
    )
    spaced_latin_ratio = (
        sum(len(match.group(0)) for match in _SPACED_LATIN_WORD.finditer(normalized))
        / characters
    )
    whitespace_ratio = sum(character.isspace() for character in normalized) / characters
    printable_ratio = (
        sum(
            character.isprintable()
            or character in "\n\t\u200c"
            or unicodedata.category(character).startswith("Z")
            for character in normalized
        )
        / characters
    )
    invalid_ratio = (
        len(_PRIVATE_USE.findall(normalized))
        + len(_MOJIBAKE.findall(normalized))
        + len(_CID_PLACEHOLDER.findall(normalized))
    ) / characters
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    single_character_line_ratio = (
        sum(len(line) == 1 and line.isalpha() for line in lines) / len(lines)
        if lines
        else 0.0
    )
    repeated_noise_ratio = (
        sum(len(match.group(0)) for match in _REPEATED_NOISE.finditer(normalized))
        / characters
    )

    is_code = bool(_CODE_SIGNAL.search(normalized))
    score = 1.0
    reasons = []
    if invalid_ratio:
        score -= min(0.7, invalid_ratio * 30)
        reasons.append("invalid_or_mojibake_glyphs")
    if printable_ratio < 0.97:
        score -= min(0.4, (0.97 - printable_ratio) * 5)
        reasons.append("non_printable_characters")
    if alpha_characters >= 80:
        # Identifiers normally contain underscores/dots, which already split
        # tokens. Long alphabetic runs inside code-heavy pages are therefore
        # usually joined prose from a broken PDF text map.
        joined_threshold = 0.06 if is_code else 0.12
        if long_token_ratio > joined_threshold:
            score -= min(
                0.65,
                (long_token_ratio - joined_threshold) * 1.5,
            )
            reasons.append("suspicious_joined_words")
        if not is_code and whitespace_ratio < 0.055:
            score -= min(0.35, (0.055 - whitespace_ratio) * 6)
            reasons.append("too_few_word_boundaries")
        if isolated_alpha_ratio > 0.22 and len(alpha_tokens) >= 30:
            score -= min(0.55, (isolated_alpha_ratio - 0.22) * 1.1)
            reasons.append("artificial_character_spacing")
        if spaced_latin_ratio > 0.02:
            score -= min(0.55, spaced_latin_ratio * 1.8)
            reasons.append("spaced_latin_words")
        # Broken ToUnicode/font maps in RTL PDFs often yield valid Unicode
        # letters, so mojibake checks alone rate the output as perfect. The
        # resulting prose is instead characterized by an unusually dense run
        # of one/two-letter Arabic-script fragments. Keep this conservative
        # and script-aware so normal short Persian/Arabic function words do
        # not trigger it by themselves.
        if (
            len(rtl_alpha_tokens) >= 20
            and rtl_token_ratio >= 0.55
            and short_rtl_token_ratio > 0.44
            and mean_rtl_token_length < 3.2
        ):
            score -= min(
                0.55,
                (short_rtl_token_ratio - 0.34) * 1.8
                + (3.2 - mean_rtl_token_length) * 0.1,
            )
            reasons.append("fragmented_rtl_words")
    if single_character_line_ratio > 0.12:
        score -= min(0.35, single_character_line_ratio * 0.8)
        reasons.append("fragmented_lines")
    if repeated_noise_ratio > 0.015:
        score -= min(0.25, repeated_noise_ratio * 2)
        reasons.append("repeated_punctuation_noise")

    return {
        "score": round(max(0.0, min(1.0, score)), 4),
        "characters": characters,
        "long_token_ratio": round(long_token_ratio, 4),
        "isolated_alpha_ratio": round(isolated_alpha_ratio, 4),
        "rtl_token_ratio": round(rtl_token_ratio, 4),
        "short_rtl_token_ratio": round(short_rtl_token_ratio, 4),
        "mean_rtl_token_length": round(mean_rtl_token_length, 4),
        "spaced_latin_ratio": round(spaced_latin_ratio, 4),
        "whitespace_ratio": round(whitespace_ratio, 4),
        "printable_ratio": round(printable_ratio, 4),
        "invalid_ratio": round(invalid_ratio, 4),
        "reasons": reasons,
    }


def elements_by_page(elements):
    pages = defaultdict(list)
    for element in elements or []:
        metadata = getattr(element, "metadata", None)
        raw_page_number = getattr(metadata, "page_number", None) or 1
        try:
            page_number = int(raw_page_number)
        except (TypeError, ValueError):
            page_number = 1
        pages[max(1, page_number)].append(element)
    return dict(pages)


def evaluate_page_elements(elements):
    texts = [
        getattr(element, "text", "") or ""
        for element in elements
        if type(element).__name__ not in {"Image", "Table"}
    ]
    text = "\n".join(texts).strip()
    text_quality = evaluate_text_quality(text)
    table_text = "\n".join(
        getattr(element, "text", "") or ""
        for element in elements
        if type(element).__name__ == "Table"
    ).strip()
    table_quality = evaluate_text_quality(table_text) if table_text else None
    table_count = sum(type(element).__name__ == "Table" for element in elements)
    image_count = sum(type(element).__name__ == "Image" for element in elements)
    if text_quality["characters"] and table_quality:
        score = (text_quality["score"] * 0.7) + (table_quality["score"] * 0.3)
    elif table_quality:
        score = table_quality["score"]
    elif text_quality["characters"]:
        score = text_quality["score"]
    elif table_count or image_count:
        score = 0.72
    else:
        score = 0.0
    combined_reasons = list(text_quality["reasons"])
    if (table_count or image_count) and "empty_text" in combined_reasons:
        combined_reasons = [r for r in combined_reasons if r != "empty_text"]
    if table_quality:
        combined_reasons.extend(
            f"table:{reason}" for reason in table_quality["reasons"]
        )
    return {
        **text_quality,
        "score": round(score, 4),
        "characters": text_quality["characters"]
        + (table_quality["characters"] if table_quality else 0),
        "reasons": combined_reasons,
        "table_quality": (table_quality["score"] if table_quality else None),
        "tables": table_count,
        "images": image_count,
        "element_count": len(elements),
    }


def evaluate_partition(
    elements,
    total_pages=None,
    minimum_page_quality=0.62,
    ignored_pages=None,
):
    """Evaluate content coverage without penalizing known navigation pages."""
    ignored = {int(page) for page in (ignored_pages or set())}
    grouped = {
        page_number: page_elements
        for page_number, page_elements in elements_by_page(elements).items()
        if page_number not in ignored
    }
    page_scores = {
        page_number: evaluate_page_elements(page_elements)
        for page_number, page_elements in grouped.items()
    }
    content_pages = sum(
        page["characters"] > 0 or page["tables"] > 0 or page["images"] > 0
        for page in page_scores.values()
    )
    denominator = max(
        1,
        (total_pages - len(ignored))
        if total_pages is not None
        else (len(page_scores) or 1),
    )
    coverage = min(1.0, content_pages / denominator)
    weighted_characters = sum(page["characters"] for page in page_scores.values())
    if weighted_characters:
        text_score = (
            sum(page["score"] * page["characters"] for page in page_scores.values())
            / weighted_characters
        )
    elif content_pages:
        text_score = sum(page["score"] for page in page_scores.values()) / content_pages
    else:
        text_score = 0.0
    score = (text_score * 0.82) + (coverage * 0.18)
    missing_pages = (
        set(range(1, total_pages + 1)) - ignored - set(page_scores)
        if total_pages
        else set()
    )
    return {
        "score": round(score, 4),
        "coverage": round(coverage, 4),
        "text_score": round(text_score, 4),
        "pages_with_content": content_pages,
        "total_pages": total_pages or len(page_scores),
        "bad_pages": sorted(
            {
                page_number
                for page_number, page in page_scores.items()
                if page["score"] < minimum_page_quality
            }
            | missing_pages
        ),
        "pages": page_scores,
        "ignored_pages": sorted(ignored),
    }


def page_has_material_content(page) -> bool:
    """Return whether a source PDF page contains evidence worth preserving."""
    try:
        if (page.get_text("text") or "").strip():
            return True
    except Exception:
        # A broken text layer is itself material and must not be silently lost.
        return True
    try:
        if page.get_images(full=True):
            return True
    except Exception:
        return True
    try:
        if page.get_drawings():
            return True
    except Exception:
        return True
    try:
        if list(page.widgets() or []):
            return True
    except Exception:
        return True
    try:
        if list(page.annots() or []):
            return True
    except Exception:
        return True
    return False


def inspect_material_pdf_pages(filename) -> set[int]:
    """Return one-based nonblank/material page numbers for coverage gates."""
    import fitz

    with fitz.open(filename) as document:
        return {page.number + 1 for page in document if page_has_material_content(page)}
