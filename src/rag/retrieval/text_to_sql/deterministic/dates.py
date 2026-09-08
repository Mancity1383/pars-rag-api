"""Explicit Gregorian, Jalali, and relative date-range recognition."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import dateparser
import regex
from dateparser.calendars.jalali import JalaliCalendar

from src.rag.retrieval.text_to_sql.deterministic.cues import DATE_LITERAL_PATTERN

_PERSIAN_MONTHS = (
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
)
_MONTH_PATTERN = "(?:" + "|".join(_PERSIAN_MONTHS) + ")"
_RELATIVE_PATTERN = (
    r"(?:امروز|دیروز|فردا|پریروز|پس ?فردا|"
    r"(?:هفته|ماه|سال)\s+(?:قبل|پیش|گذشته|آینده|بعد)|"
    r"\d+\s*(?:روز|هفته|ماه|سال)\s*(?:قبل|پیش|گذشته|آینده|بعد)|"
    r"today|yesterday|tomorrow|last\s+(?:week|month|year)|"
    r"next\s+(?:week|month|year)|"
    r"\d+\s+(?:days?|weeks?|months?|years?)\s+(?:ago|later))"
)
_DATE_EXPRESSION = regex.compile(
    rf"(?P<numeric>{DATE_LITERAL_PATTERN})|"
    rf"(?P<jalali>\d{{1,2}}\s+{_MONTH_PATTERN}\s+\d{{4}})|"
    rf"(?P<relative>{_RELATIVE_PATTERN})",
    regex.IGNORECASE,
)
_RANGE_PREFIX = regex.compile(
    r"(?:\bbetween\b|\bfrom\b|(?<!\p{L})(?:بین|مابین|از)(?!\p{L}))", regex.IGNORECASE
)
_RANGE_MIDDLE = regex.compile(
    r"(?:\bto\b|\band\b|(?<!\p{L})(?:تا|الی|و)(?!\p{L}))", regex.IGNORECASE
)
_STRONG_MIDDLE = regex.compile(
    r"(?:\bto\b|(?<!\p{L})(?:تا|الی)(?!\p{L}))", regex.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class DateExpression:
    value: str
    span: tuple[int, int]
    literal: str


def _canonical_numeric(value: str) -> str:
    return regex.sub(r"\s*([/-])\s*", r"\1", value)


def _relative_english(value: str) -> str:
    units = {
        "روز": "days",
        "هفته": "weeks",
        "ماه": "months",
        "سال": "years",
    }
    match = regex.fullmatch(
        r"(\d+)\s*(روز|هفته|ماه|سال)\s*(قبل|پیش|گذشته|آینده|بعد)",
        value,
    )
    if not match:
        return value
    direction = "ago" if match.group(3) in {"قبل", "پیش", "گذشته"} else "later"
    return f"{match.group(1)} {units[match.group(2)]} {direction}"


def _parse_expression(value: str, kind: str, reference: datetime) -> str | None:
    if kind == "numeric":
        return _canonical_numeric(value)
    if kind == "jalali":
        result = JalaliCalendar(value).get_date()
        return result.date_obj.date().isoformat() if result.date_obj else None
    parsed = dateparser.parse(
        _relative_english(value),
        languages=["fa", "en"],
        settings={
            "DATE_ORDER": "YMD",
            "PREFER_DATES_FROM": "past",
            "RELATIVE_BASE": reference,
            "RETURN_AS_TIMEZONE_AWARE": False,
        },
    )
    return parsed.date().isoformat() if parsed else None


def date_expressions(
    text: str, *, reference: datetime | None = None
) -> tuple[DateExpression, ...]:
    """Return recognized date expressions without guessing free-form dates."""
    base = reference or datetime.now()
    results: list[DateExpression] = []
    for match in _DATE_EXPRESSION.finditer(text):
        kind = next(
            name for name in ("numeric", "jalali", "relative") if match.group(name)
        )
        literal = match.group(0)
        try:
            value = _parse_expression(literal, kind, base)
        except (ValueError, OverflowError):
            value = None
        if value is not None:
            results.append(
                DateExpression(value=value, span=match.span(), literal=literal)
            )
    return tuple(results)


def explicit_date_range(
    text: str, *, reference: datetime | None = None
) -> tuple[str, str] | None:
    """Resolve exactly two dates only when explicit range syntax connects them."""
    expressions = date_expressions(text, reference=reference)
    if len(expressions) != 2:
        return None
    first, second = expressions
    prefix = text[max(0, first.span[0] - 120) : first.span[0]]
    middle = text[first.span[1] : second.span[0]]
    prefixed = _RANGE_PREFIX.search(prefix) is not None
    if _STRONG_MIDDLE.search(middle) is None and not (
        prefixed and _RANGE_MIDDLE.search(middle) is not None
    ):
        return None
    return first.value, second.value


def strip_date_expressions(text: str) -> str:
    """Blank recognized dates while preserving offsets for marker proximity."""
    output = text
    for expression in reversed(date_expressions(text)):
        start, end = expression.span
        output = output[:start] + " " * (end - start) + output[end:]
    return output
