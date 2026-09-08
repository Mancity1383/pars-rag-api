"""SQL policy, normalization, typed literal conversion, and read-only validation."""

from __future__ import annotations

import html
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable

from src.utils.persian_normalizer import normalize_relational_text

try:
    import sqlglot
    from sqlglot import exp
except ImportError:  # pragma: no cover - production should install sqlglot
    sqlglot = None
    exp = None


_NUMBER_WORDS: dict[str, int] = {
    "یک": 1,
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
    "هزار": 1000,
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
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "hundred": 100,
    "thousand": 1000,
}


def _normalize(text: Any) -> str:
    if text is None:
        return ""
    value = html.unescape(str(text))
    value = value.replace("’", "'").replace("‘", "'").replace("`", "'")
    return normalize_relational_text(value)


def _quote_ident(identifier: str) -> str:
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("SQL identifier cannot be empty")
    if re.search(r"[\x00-\x1f\x7f]", identifier):
        raise ValueError("SQL identifier contains control characters")
    return '"' + identifier.replace('"', '""') + '"'


def _oracle_date_literal(dt: datetime) -> str:
    return (
        "TO_TIMESTAMP('"
        + dt.strftime("%Y-%m-%d %H:%M:%S")
        + "', 'YYYY-MM-DD HH24:MI:SS')"
    )


def _decimal(value: Any) -> Decimal:
    raw = str(value if value is not None else "").strip()
    is_percent = "%" in raw or "٪" in raw
    normalized = (
        _normalize(raw)
        .replace(",", "")
        .replace("٬", "")
        .replace("٫", ".")
        .replace("%", "")
        .replace("٪", "")
        .strip()
    )
    try:
        result = Decimal(normalized)
    except InvalidOperation as exc:
        raise ValueError(f"Expected a numeric value, received {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"Expected a finite numeric value, received {value!r}")
    return result / Decimal("100") if is_percent else result


def _date(value: Any) -> datetime:
    normalized = _normalize(value).replace("٫", ".").strip()
    jalali_match = re.match(
        r"^(\d{4})[./-](\d{1,2})[./-](\d{1,2})(?:[T\s]+(\d{1,2}):(\d{1,2})(?::(\d{1,2}))?)?$",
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
                return jdt.togregorian()
            except Exception:
                pass

    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y.%m.%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d.%m.%Y",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(normalized, fmt)
        except ValueError:
            continue
    raise ValueError(f"Expected a date value, received {value!r}")


def _format_compiled_value(value: Any, value_type: str | None = None) -> str:
    if value is None:
        return ""
    if value_type == "percent":
        try:
            number = Decimal(str(value)) * Decimal("100")
            rendered = format(number.normalize(), "f")
            return f"{rendered}%"
        except Exception:
            return str(value)
    if value_type == "percent_points":
        try:
            rendered = format(Decimal(str(value)).normalize(), "f")
            return f"{rendered}%"
        except Exception:
            return str(value)
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _contains_term(haystack: str, needle: str) -> bool:
    normalized_haystack = _normalize(haystack)
    normalized_needle = _normalize(needle)
    if not normalized_haystack or not normalized_needle:
        return False
    return bool(
        re.search(
            r"(?<!\w)" + re.escape(normalized_needle) + r"(?!\w)",
            normalized_haystack,
        )
    )


def _literal_span(haystack: str, literal: str) -> tuple[int, int] | None:
    normalized_haystack = _normalize(haystack)
    normalized_literal = _normalize(literal)
    if not normalized_haystack or not normalized_literal:
        return None
    match = re.search(
        r"(?<!\w)" + re.escape(normalized_literal) + r"(?!\w)",
        normalized_haystack,
    )
    return match.span() if match else None


def validate_oracle_read_only_sql(
    sql: str,
    *,
    allowed_tables: Iterable[str] | None = None,
) -> None:
    """Validate one Oracle SELECT statement against an explicit table allowlist.

    CTE names are allowed automatically. Bind values are never inspected because
    they are not executable SQL text.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL cannot be empty")

    allowed = {
        item.casefold()
        for item in (
            allowed_tables
            or {
                "spreadsheet_rows",
                "spreadsheet_cells",
                "project_documents",
            }
        )
    }
    if sqlglot is not None:
        try:
            statements = sqlglot.parse(sql, read="oracle")
        except Exception as exc:
            raise ValueError(f"SQL parsing failed: {exc}") from exc
        if len(statements) != 1:
            raise ValueError("Exactly one SQL statement is allowed")
        tree = statements[0]
        forbidden_types = (
            exp.Insert,
            exp.Update,
            exp.Delete,
            exp.Create,
            exp.Drop,
            exp.Alter,
            exp.Command,
            exp.Merge,
            exp.Transaction,
        )
        if any(tree.find(node_type) is not None for node_type in forbidden_types):
            raise ValueError("Only read-only SELECT statements are allowed")
        if tree.find(exp.Select) is None:
            raise ValueError("SQL must contain a SELECT statement")
        cte_names = {
            cte.alias_or_name.casefold()
            for cte in tree.find_all(exp.CTE)
            if cte.alias_or_name
        }
        for table in tree.find_all(exp.Table):
            name = table.name.casefold()
            if name in cte_names:
                continue
            if name not in allowed:
                raise ValueError(f"Query accesses unauthorized table: {table.name}")
            if table.catalog or table.db:
                raise ValueError("Cross-schema table references are forbidden")
    else:
        # Conservative fallback for test/minimal environments. Production should
        # install sqlglot so the AST branch above is used.
        normalized_fallback = _normalize(sql)
        if ";" in normalized_fallback.rstrip(";"):
            raise ValueError("Exactly one SQL statement is allowed")
        if not (
            normalized_fallback.startswith("select ")
            or normalized_fallback.startswith("with ")
        ):
            raise ValueError("SQL must be a SELECT or WITH query")
        forbidden = (
            "insert",
            "update",
            "delete",
            "merge",
            "drop",
            "alter",
            "create",
            "truncate",
        )
        if any(
            re.search(rf"(?<!\w){verb}(?!\w)", normalized_fallback)
            for verb in forbidden
        ):
            raise ValueError("Only read-only SELECT statements are allowed")
        cte_names = set(
            re.findall(
                r"(?:with|,)\s*([a-z_][a-z0-9_]*)\s+as\s*\(", normalized_fallback
            )
        )
        referenced = set(
            re.findall(r"(?:from|join)\s+([a-z_][a-z0-9_]*)", normalized_fallback)
        )
        unauthorized = referenced - allowed - cte_names
        if unauthorized:
            raise ValueError(
                "Query accesses unauthorized tables: " + ", ".join(sorted(unauthorized))
            )

    normalized = _normalize(sql)
    if "for update" in normalized:
        raise ValueError("FOR UPDATE is forbidden")
    system_calls = set(re.findall(r"\b(?:utl_|dbms_)\w+(?:\.\w+)?", normalized))
    # The compiler uses this read-only conversion at the CLOB-to-relational
    # boundary. Keep the exception exact: no other DBMS/UTL package or
    # DBMS_LOB operation is accepted from generated/ad-hoc SQL.
    allowed_system_calls = {"dbms_lob.substr"}
    if system_calls - allowed_system_calls:
        raise ValueError("Oracle system package calls are forbidden")
