"""Bilingual, schema-grounded routing benchmark for deterministic Text-to-SQL.

The suite is deliberately synthetic: it exercises realistic user phrasing
without embedding private company data.  Expected plans are hand-specified at
the capability level and are never derived from planner output.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from evaluation.text_to_sql_benchmark import (
    schema_from_record,
    score_plan,
    sources_from_record,
)
from src.rag.retrieval.text_to_sql import (
    _deterministic_plan,
    validate_text_to_sql_plan,
)
from src.rag.retrieval.text_to_sql.router import (
    RouteDisposition,
    route_text_to_sql_query,
)

ExpectedPath = Literal["deterministic", "llm", "reject"]


@dataclass(frozen=True)
class DomainSpec:
    key: str
    language: Literal["fa", "en"]
    identifier: str
    identifier_samples: tuple[str, str]
    entity: str
    entity_samples: tuple[str, str]
    group: str
    group_samples: tuple[str, str]
    metric: str
    secondary_metric: str
    date: str
    status: str
    status_samples: tuple[str, str]


ENGLISH_DOMAINS = (
    DomainSpec(
        "sales",
        "en",
        "Order ID",
        ("ORD-1001", "ORD-1002"),
        "Customer",
        ("Alpha Retail", "Beta Market"),
        "Region",
        ("North", "South"),
        "Revenue",
        "Cost",
        "Order Date",
        "Status",
        ("Paid", "Pending"),
    ),
    DomainSpec(
        "inventory",
        "en",
        "Item Code",
        ("ITM-2001", "ITM-2002"),
        "Item Name",
        ("Sample Valve", "Demo Pump"),
        "Warehouse",
        ("Central", "West"),
        "Stock Value",
        "Reserved Value",
        "Last Updated",
        "Status",
        ("Available", "Reserved"),
    ),
    DomainSpec(
        "support",
        "en",
        "Ticket ID",
        ("TKT-3001", "TKT-3002"),
        "Agent",
        ("Agent One", "Agent Two"),
        "Priority",
        ("High", "Low"),
        "Resolution Hours",
        "Waiting Hours",
        "Created Date",
        "Status",
        ("Closed", "Open"),
    ),
    DomainSpec(
        "hr",
        "en",
        "Employee ID",
        ("EMP-4001", "EMP-4002"),
        "Employee Name",
        ("Example Person", "Sample User"),
        "Department",
        ("Engineering", "Operations"),
        "Salary",
        "Bonus",
        "Hire Date",
        "Status",
        ("Active", "Inactive"),
    ),
    DomainSpec(
        "logistics",
        "en",
        "Shipment ID",
        ("SHP-5001", "SHP-5002"),
        "Carrier",
        ("Carrier One", "Carrier Two"),
        "Destination",
        ("Zone A", "Zone B"),
        "Weight",
        "Freight Cost",
        "Ship Date",
        "Status",
        ("Delivered", "In Transit"),
    ),
)


PERSIAN_DOMAINS = (
    DomainSpec(
        "فروش",
        "fa",
        "شماره سفارش",
        ("ORD-6001", "ORD-6002"),
        "نام مشتری",
        ("مشتری نمونه یک", "مشتری نمونه دو"),
        "منطقه",
        ("شمال", "جنوب"),
        "مبلغ فروش",
        "هزینه فروش",
        "تاریخ سفارش",
        "وضعیت",
        ("پرداخت شده", "در انتظار"),
    ),
    DomainSpec(
        "انبار",
        "fa",
        "کد کالا",
        ("ITM-7001", "ITM-7002"),
        "نام کالا",
        ("کالای نمونه یک", "کالای نمونه دو"),
        "انبار",
        ("مرکزی", "غرب"),
        "ارزش موجودی",
        "ارزش رزرو",
        "تاریخ بروزرسانی",
        "وضعیت",
        ("موجود", "رزرو شده"),
    ),
    DomainSpec(
        "پشتیبانی",
        "fa",
        "شماره تیکت",
        ("TKT-8001", "TKT-8002"),
        "نام کارشناس",
        ("کارشناس نمونه یک", "کارشناس نمونه دو"),
        "اولویت",
        ("بالا", "پایین"),
        "زمان پاسخ",
        "زمان انتظار",
        "تاریخ ثبت",
        "وضعیت",
        ("بسته", "باز"),
    ),
    DomainSpec(
        "پروژه",
        "fa",
        "کد پروژه",
        ("PRJ-9001", "PRJ-9002"),
        "نام پروژه",
        ("پروژه نمونه یک", "پروژه نمونه دو"),
        "واحد",
        ("فنی", "عملیات"),
        "بودجه",
        "هزینه",
        "تاریخ شروع",
        "وضعیت",
        ("فعال", "متوقف"),
    ),
    DomainSpec(
        "آموزش",
        "fa",
        "کد دوره",
        ("CRS-1101", "CRS-1102"),
        "نام دوره",
        ("دوره نمونه یک", "دوره نمونه دو"),
        "گروه آموزشی",
        ("داده", "مدیریت"),
        "امتیاز دوره",
        "هزینه دوره",
        "تاریخ برگزاری",
        "وضعیت",
        ("برگزار شده", "برنامه ریزی شده"),
    ),
)


def _schema(domain: DomainSpec) -> list[dict[str, Any]]:
    return [
        {
            "name": domain.identifier,
            "type": "text",
            "samples": list(domain.identifier_samples),
            "uniqueness": 1.0,
        },
        {
            "name": domain.entity,
            "type": "text",
            "samples": list(domain.entity_samples),
            "uniqueness": 0.8,
        },
        {
            "name": domain.group,
            "type": "text",
            "samples": list(domain.group_samples),
            "uniqueness": 0.1,
        },
        {"name": domain.metric, "type": "number", "uniqueness": 0.7},
        {
            "name": domain.secondary_metric,
            "type": "number",
            "uniqueness": 0.7,
        },
        {"name": domain.date, "type": "date", "uniqueness": 0.8},
        {
            "name": domain.status,
            "type": "text",
            "samples": list(domain.status_samples),
            "uniqueness": 0.1,
        },
    ]


def _record(
    *,
    case_id: str,
    domain: DomainSpec,
    capability: str,
    query: str,
    expected_path: ExpectedPath,
    expected: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_key = f"synthetic-{domain.language}-{domain.key}"
    return {
        "id": case_id,
        "language": domain.language,
        "domain": domain.key,
        "capability": capability,
        "query": query,
        "schema": _schema(domain),
        "sources": [
            {
                "key": source_key,
                "filename": f"{source_key}.xlsx",
                "sheet": "Data",
                "table": "Data:1",
                "columns": [item["name"] for item in _schema(domain)],
            }
        ],
        "expected_path": expected_path,
        "expected": expected or {},
    }


def _filters(*items: tuple[str, str, Any, Any]) -> list[list[Any]]:
    return [list(item) for item in items]


def _english_deterministic(domain: DomainSpec) -> list[tuple[str, str, dict[str, Any]]]:
    identifier_value = domain.identifier_samples[0]
    profile_value = domain.identifier_samples[1]
    status_value = domain.status_samples[0]
    return [
        ("list", f"Show {domain.entity}", {"intent": "list", "select_columns": [domain.entity]}),
        (
            "list",
            f"List {domain.identifier} and {domain.metric}",
            {"intent": "list", "select_columns": [domain.identifier, domain.metric]},
        ),
        (
            "lookup",
            f"What is {domain.metric} for {domain.identifier} {identifier_value}?",
            {
                "intent": "lookup",
                "select_columns": [domain.metric],
                "filters": _filters((domain.identifier, "eq", identifier_value, None)),
            },
        ),
        (
            "profile_lookup",
            f"Show full details for {domain.identifier} {profile_value}",
            {
                "intent": "lookup",
                "select_columns": [],
                "filters": _filters((domain.identifier, "eq", profile_value, None)),
            },
        ),
        (
            "aggregate",
            f"Sum {domain.metric}",
            {"intent": "aggregate", "metrics": [["sum", domain.metric]]},
        ),
        (
            "aggregate",
            f"Average {domain.metric}",
            {"intent": "aggregate", "metrics": [["avg", domain.metric]]},
        ),
        (
            "filtered_count",
            f"Count rows for {status_value}",
            {
                "intent": "aggregate",
                "metrics": [["count", None]],
                "filters": _filters((domain.status, "eq", status_value, None)),
            },
        ),
        (
            "grouped_aggregate",
            f"Total {domain.metric} by {domain.group}",
            {
                "intent": "aggregate",
                "metrics": [["sum", domain.metric]],
                "group_by": [domain.group],
            },
        ),
        (
            "grouped_aggregate",
            f"Average {domain.metric} by {domain.group}",
            {
                "intent": "aggregate",
                "metrics": [["avg", domain.metric]],
                "group_by": [domain.group],
            },
        ),
        (
            "numeric_filter",
            f"Show {domain.identifier} with {domain.metric} greater than 1000",
            {
                "intent": "comparison",
                "select_columns": [domain.identifier, domain.metric],
                "filters": _filters((domain.metric, "gt", "1000", None)),
            },
        ),
        (
            "date_range",
            f"Show {domain.identifier} with {domain.date} between 2025-01-01 and 2025-12-31",
            {
                "intent": "comparison",
                "select_columns": [domain.identifier, domain.date],
                "filters": _filters(
                    (domain.date, "between", "2025-01-01", "2025-12-31")
                ),
            },
        ),
        (
            "ranking",
            f"Show top 3 {domain.identifier} with highest {domain.metric}",
            {
                "intent": "list",
                "select_columns": [domain.identifier, domain.metric],
                "order_by": [[domain.metric, "desc"]],
                "limit": 3,
            },
        ),
        (
            "ranking",
            f"Show 2 {domain.identifier} with lowest {domain.metric}",
            {
                "intent": "list",
                "select_columns": [domain.identifier, domain.metric],
                "order_by": [[domain.metric, "asc"]],
                "limit": 2,
            },
        ),
        (
            "computed_field",
            f"Show {domain.metric} minus {domain.secondary_metric}",
            {
                "intent": "comparison",
                "computed_fields": [
                    [
                        "calculated_value",
                        "subtract",
                        domain.metric,
                        domain.secondary_metric,
                    ]
                ],
            },
        ),
    ]


def _persian_deterministic(domain: DomainSpec) -> list[tuple[str, str, dict[str, Any]]]:
    identifier_value = domain.identifier_samples[0]
    profile_value = domain.identifier_samples[1]
    status_value = domain.status_samples[0]
    return [
        ("list", f"{domain.entity} را نشان بده", {"intent": "list", "select_columns": [domain.entity]}),
        (
            "list",
            f"فهرست {domain.identifier} و {domain.metric}",
            {"intent": "list", "select_columns": [domain.identifier, domain.metric]},
        ),
        (
            "lookup",
            f"{domain.metric} برای {domain.identifier} {identifier_value} چیست؟",
            {
                "intent": "lookup",
                "select_columns": [domain.metric],
                "filters": _filters((domain.identifier, "eq", identifier_value, None)),
            },
        ),
        (
            "profile_lookup",
            f"مشخصات کامل {domain.identifier} {profile_value} را نشان بده",
            {
                "intent": "lookup",
                "select_columns": [],
                "filters": _filters((domain.identifier, "eq", profile_value, None)),
            },
        ),
        (
            "aggregate",
            f"مجموع {domain.metric}",
            {"intent": "aggregate", "metrics": [["sum", domain.metric]]},
        ),
        (
            "aggregate",
            f"میانگین {domain.metric}",
            {"intent": "aggregate", "metrics": [["avg", domain.metric]]},
        ),
        (
            "filtered_count",
            f"تعداد ردیف های {status_value}",
            {
                "intent": "aggregate",
                "metrics": [["count", None]],
                "filters": _filters((domain.status, "eq", status_value, None)),
            },
        ),
        (
            "grouped_aggregate",
            f"مجموع {domain.metric} به تفکیک {domain.group}",
            {
                "intent": "aggregate",
                "metrics": [["sum", domain.metric]],
                "group_by": [domain.group],
            },
        ),
        (
            "grouped_aggregate",
            f"میانگین {domain.metric} بر اساس {domain.group}",
            {
                "intent": "aggregate",
                "metrics": [["avg", domain.metric]],
                "group_by": [domain.group],
            },
        ),
        (
            "numeric_filter",
            f"{domain.identifier} با {domain.metric} بیشتر از 1000 را نشان بده",
            {
                "intent": "comparison",
                "select_columns": [domain.identifier, domain.metric],
                "filters": _filters((domain.metric, "gt", "1000", None)),
            },
        ),
        (
            "date_range",
            f"{domain.identifier} با {domain.date} بین 2025-01-01 و 2025-12-31 را نشان بده",
            {
                "intent": "comparison",
                "select_columns": [domain.identifier, domain.date],
                "filters": _filters(
                    (domain.date, "between", "2025-01-01", "2025-12-31")
                ),
            },
        ),
        (
            "ranking",
            f"۳ {domain.identifier} با بیشترین {domain.metric} را نشان بده",
            {
                "intent": "list",
                "select_columns": [domain.identifier, domain.metric],
                "order_by": [[domain.metric, "desc"]],
                "limit": 3,
            },
        ),
        (
            "ranking",
            f"۲ {domain.identifier} با کمترین {domain.metric} را نشان بده",
            {
                "intent": "list",
                "select_columns": [domain.identifier, domain.metric],
                "order_by": [[domain.metric, "asc"]],
                "limit": 2,
            },
        ),
        (
            "computed_field",
            f"تفاضل {domain.metric} و {domain.secondary_metric} را نشان بده",
            {
                "intent": "comparison",
                "computed_fields": [
                    [
                        "calculated_value",
                        "difference",
                        domain.metric,
                        domain.secondary_metric,
                    ]
                ],
            },
        ),
    ]


def _english_llm_queries(domain: DomainSpec) -> list[tuple[str, str]]:
    unknown_status = "Archived"
    return [
        ("causal", f"Why is {domain.metric} low?"),
        ("forecast", f"Forecast {domain.metric} for next month"),
        ("correlation", f"Find the correlation between {domain.metric} and {domain.secondary_metric}"),
        ("unsupported_statistic", f"What is the median {domain.metric}?"),
        ("unsupported_statistic", f"Show the 95th percentile of {domain.metric}"),
        ("multiple_aggregates", f"Show total and average {domain.metric}"),
        ("ambiguous_metric", f"Sum {domain.metric} and {domain.secondary_metric}"),
        ("computed_ranking", f"Rank {domain.entity} by {domain.metric} minus {domain.secondary_metric}"),
        ("period_comparison", f"Compare {domain.metric} with last year"),
        ("trend", f"Show the trend of {domain.metric} over time"),
        ("negation", f"Show rows where {domain.status} is not {domain.status_samples[0]}"),
        ("ungrounded_filter", f"Show rows where {domain.status} is {unknown_status}"),
        (
            "cross_column_or",
            f"Show rows for {domain.group_samples[0]} or {domain.status_samples[0]}",
        ),
        (
            "mixed_ranges",
            f"Show {domain.metric} above 100 and {domain.date} between 2025-01-01 and 2025-12-31",
        ),
        ("subjective", f"Which {domain.entity} is most important?"),
        ("explanation", f"Explain the anomaly in {domain.metric}"),
        ("recommendation", f"What should we do to improve {domain.metric}?"),
        ("ungrounded_aggregate", "Show the total"),
        ("ungrounded_count", "How many are there?"),
        ("pronoun", "Show it"),
        ("underspecified_sort", f"Sort {domain.metric}"),
        ("unsupported_filter", f"Show rows where {domain.identifier} contains 100"),
        ("relative_period", f"Show month-over-month {domain.metric}"),
        ("schema_ambiguity", f"Compare {domain.metric} and {domain.secondary_metric}"),
        ("non_tabular", "Summarize the policy described in the uploaded document"),
    ]


def _persian_llm_queries(domain: DomainSpec) -> list[tuple[str, str]]:
    return [
        ("causal", f"چرا {domain.metric} کم شده است؟"),
        ("forecast", f"{domain.metric} ماه آینده را پیش بینی کن"),
        ("correlation", f"همبستگی {domain.metric} و {domain.secondary_metric} را پیدا کن"),
        ("unsupported_statistic", f"میانه {domain.metric} چقدر است؟"),
        ("unsupported_statistic", f"صدک ۹۵ {domain.metric} را نشان بده"),
        ("multiple_aggregates", f"مجموع و میانگین {domain.metric} را نشان بده"),
        ("ambiguous_metric", f"مجموع {domain.metric} و {domain.secondary_metric}"),
        ("computed_ranking", f"{domain.entity} را بر اساس تفاضل {domain.metric} و {domain.secondary_metric} رتبه بندی کن"),
        ("period_comparison", f"{domain.metric} را با سال قبل مقایسه کن"),
        ("trend", f"روند {domain.metric} در طول زمان را نشان بده"),
        ("negation", f"ردیف هایی که {domain.status} آنها {domain.status_samples[0]} نیست را نشان بده"),
        ("ungrounded_filter", f"ردیف های با {domain.status} بایگانی شده را نشان بده"),
        (
            "cross_column_or",
            f"ردیف های {domain.group_samples[0]} یا {domain.status_samples[0]} را نشان بده",
        ),
        (
            "mixed_ranges",
            f"{domain.metric} بالای ۱۰۰ و {domain.date} بین 2025-01-01 و 2025-12-31 را نشان بده",
        ),
        ("subjective", f"مهم ترین {domain.entity} کدام است؟"),
        ("explanation", f"ناهنجاری {domain.metric} را توضیح بده"),
        ("recommendation", f"برای بهتر شدن {domain.metric} چه کار کنیم؟"),
        ("ungrounded_aggregate", "مجموع را نشان بده"),
        ("ungrounded_count", "چند تا داریم؟"),
        ("pronoun", "همان را نشان بده"),
        ("underspecified_sort", f"{domain.metric} را مرتب کن"),
        ("unsupported_filter", f"ردیف هایی که {domain.identifier} شامل ۱۰۰ است را نشان بده"),
        ("relative_period", f"تغییر ماه به ماه {domain.metric} را نشان بده"),
        ("schema_ambiguity", f"{domain.metric} و {domain.secondary_metric} را مقایسه کن"),
        ("non_tabular", "سیاست نوشته شده در سند بارگذاری شده را خلاصه کن"),
    ]


def build_routing_benchmark() -> list[dict[str, Any]]:
    """Build exactly 200 balanced, unique, synthetic benchmark records."""
    records: list[dict[str, Any]] = []

    for domain in (*ENGLISH_DOMAINS, *PERSIAN_DOMAINS):
        cases = (
            _english_deterministic(domain)
            if domain.language == "en"
            else _persian_deterministic(domain)
        )
        for index, (capability, query, expected) in enumerate(cases, start=1):
            records.append(
                _record(
                    case_id=f"{domain.language}-{domain.key}-det-{index:02d}",
                    domain=domain,
                    capability=capability,
                    query=query,
                    expected_path="deterministic",
                    expected=expected,
                )
            )

    for language, domains in (("en", ENGLISH_DOMAINS), ("fa", PERSIAN_DOMAINS)):
        for index in range(25):
            domain = domains[index % len(domains)]
            capability, query = (
                _english_llm_queries(domain)[index]
                if language == "en"
                else _persian_llm_queries(domain)[index]
            )
            records.append(
                _record(
                    case_id=f"{language}-llm-{index + 1:02d}",
                    domain=domain,
                    capability=capability,
                    query=query,
                    expected_path="llm",
                )
            )

    reject_queries = (
        (ENGLISH_DOMAINS[0], "Show Revenue but do not use SQL"),
        (ENGLISH_DOMAINS[1], "Use standard RAG for this answer"),
        (ENGLISH_DOMAINS[2], "Skip database and answer from text"),
        (ENGLISH_DOMAINS[3], "Vector search only"),
        (ENGLISH_DOMAINS[4], ""),
        (PERSIAN_DOMAINS[0], "مبلغ فروش را نشان بده ولی از SQL استفاده نکن"),
        (PERSIAN_DOMAINS[1], "برای این پاسخ از راگ عادی استفاده کن"),
        (PERSIAN_DOMAINS[2], "سمت دیتابیس نرو و از متن جواب بده"),
        (PERSIAN_DOMAINS[3], "فقط جستجوی متنی"),
        (PERSIAN_DOMAINS[4], ""),
    )
    for index, (domain, query) in enumerate(reject_queries, start=1):
        records.append(
            _record(
                case_id=f"{domain.language}-reject-{index:02d}",
                domain=domain,
                capability="route_rejection",
                query=query,
                expected_path="reject",
            )
        )

    assert len(records) == 200
    assert len({item["id"] for item in records}) == 200
    assert len({item["query"] for item in records if item["query"]}) == 198
    return records


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def run_routing_benchmark(
    records: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the production route gate and deterministic planner offline."""
    cases = records or build_routing_benchmark()
    results: list[dict[str, Any]] = []
    expected_counts: Counter[str] = Counter()
    observed_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    by_language: dict[str, list[bool]] = defaultdict(list)
    by_capability: dict[str, list[bool]] = defaultdict(list)

    for record in cases:
        columns = schema_from_record(record)
        sources = sources_from_record(record, columns)
        expected_path = record["expected_path"]
        decision = route_text_to_sql_query(record["query"], columns)
        plan = None
        error = None
        valid = False
        try:
            if decision.disposition != RouteDisposition.REJECT:
                plan = _deterministic_plan(record["query"], columns, sources)
                if plan is not None:
                    validate_text_to_sql_plan(plan, columns, sources)
                    valid = True
        except Exception as exc:  # Benchmark must surface planner regressions.
            error = f"{type(exc).__name__}: {exc}"

        if decision.disposition == RouteDisposition.REJECT:
            observed_path: ExpectedPath = "reject"
        elif plan is not None and valid and error is None:
            observed_path = "deterministic"
        else:
            observed_path = "llm"

        scored = score_plan(plan if valid else None, record["expected"])
        path_correct = observed_path == expected_path
        semantic_exact = expected_path != "deterministic" or scored["exact"]
        passed = path_correct and semantic_exact and error is None

        expected_counts[expected_path] += 1
        observed_counts[observed_path] += 1
        language_counts[record["language"]] += 1
        by_language[record["language"]].append(passed)
        by_capability[record["capability"]].append(passed)
        results.append(
            {
                "id": record["id"],
                "language": record["language"],
                "domain": record["domain"],
                "capability": record["capability"],
                "query": record["query"],
                "expected_path": expected_path,
                "observed_path": observed_path,
                "route_reason": decision.reason,
                "path_correct": path_correct,
                "semantic_exact": semantic_exact,
                "passed": passed,
                "capabilities": scored["capabilities"],
                "error": error,
                "plan": plan.model_dump() if plan is not None else None,
            }
        )

    deterministic_expected = expected_counts["deterministic"]
    deterministic_observed = observed_counts["deterministic"]
    deterministic_true = sum(
        item["expected_path"] == item["observed_path"] == "deterministic"
        for item in results
    )
    delegation_expected = expected_counts["llm"]
    delegation_true = sum(
        item["expected_path"] == item["observed_path"] == "llm"
        for item in results
    )
    non_deterministic_expected = len(results) - deterministic_expected
    unsafe_guesses = sum(
        item["expected_path"] != "deterministic"
        and item["observed_path"] == "deterministic"
        for item in results
    )
    deterministic_results = [
        item for item in results if item["expected_path"] == "deterministic"
    ]
    aggregate = {
        "record_count": len(results),
        "language_counts": dict(language_counts),
        "expected_path_counts": dict(expected_counts),
        "observed_path_counts": dict(observed_counts),
        "path_accuracy": _ratio(
            sum(item["path_correct"] for item in results), len(results)
        ),
        "end_to_end_accuracy": _ratio(
            sum(item["passed"] for item in results), len(results)
        ),
        "deterministic_precision": _ratio(
            deterministic_true, deterministic_observed
        ),
        "deterministic_recall": _ratio(
            deterministic_true, deterministic_expected
        ),
        "deterministic_semantic_exact_accuracy": _ratio(
            sum(item["semantic_exact"] for item in deterministic_results),
            len(deterministic_results),
        ),
        "llm_delegation_recall": _ratio(delegation_true, delegation_expected),
        "unsafe_guess_rate": _ratio(unsafe_guesses, non_deterministic_expected),
        "rejection_accuracy": _ratio(
            sum(
                item["expected_path"] == item["observed_path"] == "reject"
                for item in results
            ),
            expected_counts["reject"],
        ),
        "by_language": {
            key: _ratio(sum(values), len(values))
            for key, values in sorted(by_language.items())
        },
        "by_capability": {
            key: _ratio(sum(values), len(values))
            for key, values in sorted(by_capability.items())
        },
        "failure_count": sum(not item["passed"] for item in results),
    }
    return results, aggregate
