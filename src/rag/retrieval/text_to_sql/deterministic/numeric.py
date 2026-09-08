"""Conservative Persian/English number parsing for deterministic planning."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from functools import lru_cache
from itertools import pairwise

import regex
from lark import Lark, UnexpectedInput
from persiantools import characters, digits
from pint import UnitRegistry

_VALUES: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "صفر": 0,
    "یک": 1,
    "یه": 1,
    "دو": 2,
    "سه": 3,
    "چهار": 4,
    "پنج": 5,
    "شش": 6,
    "هفت": 7,
    "هشت": 8,
    "نه": 9,
    "ده": 10,
    "یازده": 11,
    "دوازده": 12,
    "سیزده": 13,
    "چهارده": 14,
    "پانزده": 15,
    "شانزده": 16,
    "هفده": 17,
    "هجده": 18,
    "نوزده": 19,
    "بیست": 20,
    "سی": 30,
    "چهل": 40,
    "پنجاه": 50,
    "شصت": 60,
    "هفتاد": 70,
    "هشتاد": 80,
    "نود": 90,
    "صد": 100,
    "یکصد": 100,
    "دویست": 200,
    "سیصد": 300,
    "چهارصد": 400,
    "پانصد": 500,
    "ششصد": 600,
    "هفتصد": 700,
    "هشتصد": 800,
    "نهصد": 900,
}
_HUNDREDS = frozenset({"hundred"})
_SCALES = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "هزار": 1_000,
    "میلیون": 1_000_000,
    "میلیارد": 1_000_000_000,
}
_CONNECTORS = frozenset({"and", "و"})
_PERCENT_TERMS = frozenset({"percent", "percentage", "درصد", "%", "٪"})
_WORD_TERMS = frozenset(_VALUES) | _HUNDREDS | frozenset(_SCALES)
_ALLOWED_TERMS = _WORD_TERMS | _CONNECTORS | _PERCENT_TERMS
_TOKEN_PATTERN = regex.compile(r"-?\d+(?:\.\d+)?|[\p{L}\u200c]+|[%٪]")
_NUMBER_PATTERN = regex.compile(r"-?\d+(?:\.\d+)?")

_GRAMMAR = r"""
    start: sign? atom (AND? atom)* percent?
    sign: MINUS
    atom: NUMBER | WORD
    percent: PERCENT
    AND: "and"i | "و"
    MINUS: "-"
    PERCENT: "%" | "٪" | "percent"i | "percentage"i | "درصد"
    NUMBER: /\d+(?:\.\d+)?/
    WORD: /[\p{L}\u200c]+/
    %import common.WS
    %ignore WS
"""


@lru_cache(maxsize=1)
def _number_parser() -> Lark:
    return Lark(_GRAMMAR, parser="lalr", lexer="contextual", regex=True, strict=True)


@lru_cache(maxsize=1)
def _unit_registry() -> UnitRegistry:
    return UnitRegistry()


def _canonical_text(text: str) -> str:
    value = characters.ar_to_fa(str(text)).lower()
    value = digits.ar_to_fa(value)
    value = digits.fa_to_en(value)
    return value.replace("\u200c", " ")


def _format_decimal(value: Decimal) -> str:
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def _validated_percent(value: Decimal) -> str:
    """Validate percent as a dimensionless Pint quantity, preserving SQL syntax."""
    quantity = _unit_registry().Quantity(float(value), "percent")
    if not quantity.dimensionless:
        raise ValueError("percentage must be dimensionless")
    return f"{_format_decimal(value)}%"


def parse_number_phrase(text: str) -> str | None:
    """Parse a complete number phrase, rejecting unknown or malformed tokens."""
    canonical = _canonical_text(text).strip()
    if not canonical:
        return None
    canonical = canonical.replace("\u200c", " ")
    canonical = regex.sub(r"\s+", " ", canonical)
    try:
        _number_parser().parse(canonical)
    except UnexpectedInput:
        return None

    tokens = [match.group(0).lower() for match in _TOKEN_PATTERN.finditer(canonical)]
    percent = bool(tokens and tokens[-1] in _PERCENT_TERMS)
    if percent:
        tokens.pop()
    if not tokens or any(
        token not in _ALLOWED_TERMS and not _NUMBER_PATTERN.fullmatch(token)
        for token in tokens
    ):
        return None
    if tokens[0] in _CONNECTORS or tokens[-1] in _CONNECTORS:
        return None
    if any(
        left in _CONNECTORS and right in _CONNECTORS
        for left, right in pairwise(tokens)
    ):
        return None

    total = Decimal(0)
    current = Decimal(0)
    last_scale: int | None = None
    last_component: Decimal | None = None
    saw_value = False
    try:
        for token in tokens:
            if token in _CONNECTORS:
                continue
            if _NUMBER_PATTERN.fullmatch(token):
                component = Decimal(token)
                if last_component is not None and component >= last_component:
                    return None
                current += component
                last_component = component
                saw_value = True
                continue
            if token in _VALUES:
                component = Decimal(_VALUES[token])
                if last_component is not None and component >= last_component:
                    return None
                current += component
                last_component = component
                saw_value = True
                continue
            if token in _HUNDREDS:
                if last_component not in {
                    None,
                    Decimal(1),
                    Decimal(2),
                    Decimal(3),
                    Decimal(4),
                    Decimal(5),
                    Decimal(6),
                    Decimal(7),
                    Decimal(8),
                    Decimal(9),
                }:
                    return None
                current = max(current, Decimal(1)) * 100
                last_component = Decimal(100)
                saw_value = True
                continue
            scale = _SCALES[token]
            if last_scale is not None and scale >= last_scale:
                return None
            total += max(current, Decimal(1)) * scale
            current = Decimal(0)
            last_scale = scale
            last_component = None
            saw_value = True
    except (InvalidOperation, KeyError):
        return None
    if not saw_value:
        return None
    value = total + current
    return _validated_percent(value) if percent else _format_decimal(value)


def normalize_number_phrases(text: str) -> str:
    """Replace only recognized number-word runs with canonical ASCII numbers."""
    canonical = _canonical_text(text)
    matches = list(_TOKEN_PATTERN.finditer(canonical))
    replacements: list[tuple[int, int, str]] = []
    index = 0
    while index < len(matches):
        token = matches[index].group(0).lower().replace("\u200c", "")
        is_number = bool(_NUMBER_PATTERN.fullmatch(token))
        if token not in _ALLOWED_TERMS and not is_number:
            index += 1
            continue

        end_index = index
        saw_word = token in _WORD_TERMS
        while end_index + 1 < len(matches):
            current = matches[end_index]
            following = matches[end_index + 1]
            gap = canonical[current.end() : following.start()]
            following_token = following.group(0).lower().replace("\u200c", "")
            if regex.fullmatch(r"[\s\u200c]*", gap) is None or (
                following_token not in _ALLOWED_TERMS
                and _NUMBER_PATTERN.fullmatch(following_token) is None
            ):
                break
            end_index += 1
            saw_word = saw_word or following_token in _WORD_TERMS

        if saw_word:
            start = matches[index].start()
            end = matches[end_index].end()
            parsed = parse_number_phrase(canonical[start:end])
            if parsed is not None:
                replacements.append((start, end, parsed))
                index = end_index + 1
                continue
        index += 1

    for start, end, replacement in reversed(replacements):
        canonical = canonical[:start] + replacement + canonical[end:]
    return canonical
