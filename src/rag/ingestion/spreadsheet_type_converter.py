"""Type conversion utilities, number format detectors, and text/term constants for spreadsheet relational indexing."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from src.config.logging import get_logger
from src.utils.persian_normalizer import (
    normalize_persian_text,
    to_ascii_digits,
)
from src.utils.text_analysis import TEXT_ANALYZER

logger = get_logger(__name__)

SPREADSHEET_EXTENSIONS = {
    "xlsx",
    "xlsm",
    "xltx",
    "xltm",
    "xls",
    "csv",
    "tsv",
}

__all__ = [
    "SPREADSHEET_EXTENSIONS",
    "_column_letter",
    "_extract_decimal_scale",
    "_is_accounting_format",
    "_is_currency_format",
    "_is_date_time_format",
    "_is_percentage_format",
    "_is_scientific_format",
    "_load_vocabulary_config",
    "_parse_typed_value",
    "_percentage_display",
    "detect_number_format_metadata",
    "lemmatize_text",
]


def _load_vocabulary_config(
    config_path: Path | None = None,
) -> dict[str, Any]:
    path = config_path or (
        Path(__file__).resolve().parents[2]
        / "config"
        / "data"
        / "spreadsheet_vocabulary.json"
    )
    if not path.exists():
        logger.info("spreadsheet_vocabulary_config_not_found", path=str(path))
        return {}
    try:
        with path.open("r", encoding="utf-8") as file:
            config = json.load(file)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        logger.warning(
            "spreadsheet_vocabulary_config_load_failed",
            path=str(path),
            error=str(exc),
        )
        return {}
    if not isinstance(config, dict):
        logger.warning(
            "spreadsheet_vocabulary_config_invalid_root",
            path=str(path),
            root_type=type(config).__name__,
        )
        return {}
    return config


def lemmatize_text(text: str) -> str:
    """Normalize Persian text and apply Hazm lemmatization to reduce words to canonical roots."""
    normalized = normalize_persian_text(text)
    if not normalized:
        return ""
    try:
        lemmatized_words = [
            TEXT_ANALYZER.lemmatize(word) for word in normalized.split()
        ]
        return " ".join(lemmatized_words)
    except Exception:
        return normalized


def _is_percentage_format(number_format: str | None) -> bool:
    if not number_format:
        return False
    fmt = re.sub(r"\\[%٪]", "", str(number_format))
    return bool(re.search(r"[%٪]", fmt))


def _is_currency_format(number_format: str | None) -> bool:
    if not number_format:
        return False
    fmt = re.sub(r"\\[$€£¥﷼]", "", str(number_format))
    return bool(re.search(r"[$€£¥﷼]|\[\$", fmt))


def _is_accounting_format(number_format: str | None) -> bool:
    if not number_format:
        return False
    return bool(re.search(r"_\(\$|_\(|\*\s*\(", str(number_format)))


def _is_scientific_format(number_format: str | None) -> bool:
    if not number_format:
        return False
    return bool(re.search(r"E[+-]\d+", str(number_format), re.IGNORECASE))


def _is_date_time_format(number_format: str | None) -> bool:
    if not number_format:
        return False
    try:
        from openpyxl.styles.numbers import (
            is_date_format,
            is_timedelta_format,
        )

        return bool(
            is_date_format(str(number_format))
            or is_timedelta_format(str(number_format))
        )
    except Exception:
        fmt = str(number_format).lower()
        return bool(re.search(r"(yyyy|yy|mm|dd|hh|ss|am/pm)", fmt))


def _extract_decimal_scale(number_format: str | None) -> int | None:
    if not number_format:
        return None
    match = re.search(r"\.([0#]+)", str(number_format))
    if match:
        return len(match.group(1))
    if re.search(r"\b0\b", str(number_format)):
        return 0
    return None


def detect_number_format_metadata(
    number_format: str | None,
    raw_value: Any,
) -> dict[str, Any]:
    """Extract language- and column-agnostic numeric format metadata."""
    is_pct = _is_percentage_format(number_format)
    is_curr = _is_currency_format(number_format)
    is_acct = _is_accounting_format(number_format)
    is_sci = _is_scientific_format(number_format)
    is_dt = _is_date_time_format(number_format)
    scale = _extract_decimal_scale(number_format)

    raw_str, typed_val, dt_val, val_type = _parse_typed_value(raw_value)

    display_val = None
    if is_pct and number_format:
        display_val = _percentage_display(raw_value, number_format)
    elif raw_value is not None:
        display_val = str(raw_value)

    return {
        "raw_value": raw_value,
        "typed_value": (
            typed_val
            if val_type == "number"
            else (dt_val if val_type == "date" else raw_str)
        ),
        "display_value": display_val,
        "is_percentage": is_pct,
        "is_currency": is_curr,
        "is_accounting": is_acct,
        "is_scientific": is_sci,
        "is_date_time": is_dt,
        "decimal_scale": scale,
    }


def _percentage_display(value: Any, number_format: str) -> str | None:
    if not _is_percentage_format(number_format):
        return None
    text = normalize_persian_text(str(value or "")).strip()
    if not text or text.endswith(("%", "٪")):
        return text or None
    numeric = (
        to_ascii_digits(text)
        .replace(",", "")
        .replace("٬", "")
        .replace("٫", ".")
    )
    try:
        percentage = Decimal(numeric) * Decimal("100")
    except InvalidOperation:
        return None
    decimal_match = re.search(r"0\.([0#]+)\s*[%٪]", number_format)
    decimals = len(decimal_match.group(1)) if decimal_match else 0
    return f"{percentage:.{decimals}f}%"


def _parse_typed_value(
    value: Any,
) -> tuple[str | None, Decimal | None, datetime | None, str]:
    if value is None:
        return None, None, None, "empty"
    if isinstance(value, datetime):
        return str(value), None, value, "date"
    if isinstance(value, date):
        dt_val = datetime.combine(value, datetime.min.time())
        return str(value), None, dt_val, "date"

    text = normalize_persian_text(str(value)).strip()
    if not text:
        return None, None, None, "empty"
    normalized = to_ascii_digits(text).strip()
    numeric = normalized.replace(",", "").replace("٬", "").replace("٫", ".")
    percent = numeric.endswith(("%", "٪"))
    if percent:
        numeric = numeric[:-1].strip()
    if numeric.startswith("(") and numeric.endswith(")"):
        numeric = f"-{numeric[1:-1]}"

    # Preserve leading zeros on identifiers/codes (e.g. National IDs, Phone numbers, Postal codes)
    has_leading_zero = (
        numeric.startswith("0")
        and len(numeric) >= 2
        and "." not in numeric
        and not percent
    )
    if not has_leading_zero:
        try:
            number = Decimal(numeric)
            if percent:
                number /= Decimal("100")
            significant_digits = len(number.as_tuple().digits)
            adjusted_exponent = number.adjusted() if number else 0
            if (
                number.is_finite()
                and significant_digits <= 38
                and -130 <= adjusted_exponent <= 125
            ):
                return text, number, None, "number"
        except (InvalidOperation, ValueError):
            pass

    # Try Jalali (Shamsi) date parsing for Iranian calendar years 1300..1499
    jalali_match = re.match(
        r"^(\d{4})[./-](\d{1,2})[./-](\d{1,2})(?:\s+(\d{1,2}):(\d{1,2})(?::(\d{1,2}))?)?$",
        normalized,
    )
    if jalali_match:
        jy, jm, jd = (
            int(jalali_match.group(1)),
            int(jalali_match.group(2)),
            int(jalali_match.group(3)),
        )
        if 1300 <= jy <= 1499 and 1 <= jm <= 12 and 1 <= jd <= 31:
            try:
                import jdatetime

                hour = int(jalali_match.group(4) or 0)
                minute = int(jalali_match.group(5) or 0)
                second = int(jalali_match.group(6) or 0)
                jdt = jdatetime.datetime(jy, jm, jd, hour, minute, second)
                gdt = jdt.togregorian()
                return text, None, gdt, "date"
            except Exception:
                pass

    try:
        iso_str = normalized.replace("Z", "+00:00")
        return text, None, datetime.fromisoformat(iso_str), "date"
    except (ValueError, TypeError):
        pass

    for date_format in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y.%m.%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d.%m.%Y",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return text, None, datetime.strptime(normalized, date_format), "date"
        except ValueError:
            continue
    return text, None, None, "text"


def _column_letter(index: int) -> str:
    value = index
    result = ""
    while value:
        value, remainder = divmod(value - 1, 26)
        result = chr(65 + remainder) + result
    return result
