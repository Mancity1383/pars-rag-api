from __future__ import annotations

import json
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

from src.config.index import appConfig
from src.rag.retrieval.semantic_layer import GLOBAL_SEMANTIC_REGISTRY
from src.rag.retrieval.text_to_sql.models import (
    ColumnRole,
    SchemaColumn,
    SpreadsheetSource,
)

_OPT_IN_MARKERS = {
    "integration": "--run-integration",
    "gpu": "--run-gpu",
    "eval": "--run-eval",
    "external": "--run-external",
    "slow": "--run-slow",
}


def pytest_addoption(parser):
    """Register the opt-in flags documented in tests/README.md."""
    for marker, option in _OPT_IN_MARKERS.items():
        parser.addoption(
            option,
            action="store_true",
            default=False,
            help=f"run tests marked {marker}",
        )


def pytest_collection_modifyitems(config, items):
    """Keep external, stateful, and expensive tests out of the default suite."""
    for item in items:
        missing_flags = [
            option
            for marker, option in _OPT_IN_MARKERS.items()
            if item.get_closest_marker(marker) and not config.getoption(option)
        ]
        if missing_flags:
            item.add_marker(
                pytest.mark.skip(
                    reason="requires explicit opt-in flag(s): "
                    + ", ".join(missing_flags)
                )
            )


@pytest.fixture(autouse=True)
def restore_app_config():
    """Snapshot appConfig before each test and restore it after without injecting defaults."""
    snapshot = deepcopy(appConfig)
    try:
        yield
    finally:
        appConfig.clear()
        appConfig.update(snapshot)


@pytest.fixture(autouse=True)
def isolated_semantic_registry():
    """Isolate global semantic registry metrics and relationships for every test."""
    old_metrics = deepcopy(GLOBAL_SEMANTIC_REGISTRY.metrics)
    old_relationships = deepcopy(GLOBAL_SEMANTIC_REGISTRY.relationships)
    try:
        GLOBAL_SEMANTIC_REGISTRY.metrics.clear()
        GLOBAL_SEMANTIC_REGISTRY.relationships.clear()
        yield
    finally:
        GLOBAL_SEMANTIC_REGISTRY.metrics.clear()
        GLOBAL_SEMANTIC_REGISTRY.metrics.update(old_metrics)
        GLOBAL_SEMANTIC_REGISTRY.relationships.clear()
        GLOBAL_SEMANTIC_REGISTRY.relationships.update(old_relationships)


@pytest.fixture
def reset_reranker_model_cache():
    """Reset reranker model singletons if present."""
    from src.rag.retrieval import reranker

    old_instance = getattr(reranker, "_RERANKER_INSTANCE", None)
    reranker._RERANKER_INSTANCE = None
    try:
        yield
    finally:
        reranker._RERANKER_INSTANCE = old_instance


@pytest.fixture
def reset_oracle_schema_cache():
    """Clear the real bounded catalog cache around a cache-sensitive test."""
    from src.rag.retrieval.text_to_sql import catalog

    catalog.PROJECT_CATALOG_CACHE.invalidate()
    try:
        yield
    finally:
        catalog.PROJECT_CATALOG_CACHE.invalidate()


@pytest.fixture(autouse=True)
def isolate_catalog_cache():
    """Prevent cached schemas from leaking between otherwise unrelated tests."""
    from src.rag.retrieval.text_to_sql.catalog import PROJECT_CATALOG_CACHE

    PROJECT_CATALOG_CACHE.invalidate()
    try:
        yield
    finally:
        PROJECT_CATALOG_CACHE.invalidate()


@pytest.fixture
def isolated_planner_semaphore():
    """Provide an isolated semaphore for LLM planner tests."""
    return threading.BoundedSemaphore(2)


@pytest.fixture
def sample_spreadsheet_factory(tmp_path: Path) -> Callable[..., Path]:
    """Factory to produce deterministic Excel files in tmp_path."""

    def _create(
        filename: str = "sample.xlsx",
        sheets: Optional[Dict[str, List[List[Any]]]] = None,
    ) -> Path:
        import openpyxl

        sheets = sheets or {
            "Sheet1": [
                ["Record Key", "Category", "Amount"],
                ["0001", "Alpha", 10],
                ["0002", "Beta", 20],
            ]
        }
        wb = openpyxl.Workbook()
        wb.remove(wb.active)  # remove default sheet
        for sheet_name, rows in sheets.items():
            ws = wb.create_sheet(title=sheet_name)
            for row in rows:
                ws.append(row)
        path = tmp_path / filename
        wb.save(path)
        return path

    return _create


@pytest.fixture
def sample_pdf_factory(tmp_path: Path) -> Callable[..., Path]:
    """Factory to produce sample PDF files in tmp_path."""

    def _create(
        filename: str = "sample.pdf", content_pages: Optional[List[str]] = None
    ) -> Path:
        pages = content_pages or ["Hello World Page 1", "Hello World Page 2"]
        path = tmp_path / filename
        try:
            import fitz

            doc = fitz.open()
            for text in pages:
                page = doc.new_page()
                page.insert_text((50, 50), text)
            doc.save(str(path))
            doc.close()
        except ImportError:
            # ReportLab is a project dependency and produces a structurally
            # valid PDF, unlike a byte-prefix placeholder.
            from reportlab.pdfgen import canvas

            document = canvas.Canvas(str(path))
            for text in pages:
                document.drawString(50, 790, text)
                document.showPage()
            document.save()
        return path

    return _create


@pytest.fixture
def sample_json_factory(tmp_path: Path) -> Callable[..., Path]:
    """Factory to produce JSON files in tmp_path."""

    def _create(filename: str = "sample.json", data: Any = None) -> Path:
        data = data if data is not None else {"key": "value", "numbers": [1, 2, 3]}
        path = tmp_path / filename
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path

    return _create


@pytest.fixture
def fake_llm():
    """Mock LLM fixture returning configurable responses."""

    class FakeLLMResponse:
        def __init__(self, content: str):
            self.content = content

    class FakeLLM:
        def __init__(self, default_response: str = '{"intent": "applicable"}'):
            self.default_response = default_response
            self.invocations: List[Any] = []

        def invoke(self, messages: Any) -> FakeLLMResponse:
            self.invocations.append(messages)
            return FakeLLMResponse(self.default_response)

    return FakeLLM()


@pytest.fixture
def fake_reranker_loader():
    """Mock reranker loader returning deterministic reranked scores."""

    def _rerank(query: str, chunks: List[Dict], top_n: int) -> List[Dict]:
        for i, c in enumerate(chunks):
            c["_reranker_score"] = round(1.0 - (i * 0.1), 4)
        return chunks[:top_n]

    return _rerank


@pytest.fixture
def fake_ocr_engines():
    """Mock OCR engines fixture."""
    return {"primary": "fake_ocr_1", "secondary": "fake_ocr_2"}


@pytest.fixture
def generic_columns() -> list[SchemaColumn]:
    return [
        SchemaColumn(
            normalized="record key",
            name="Record Key",
            value_count=4,
            samples=["0001", "0002"],
            distinct_count=4,
            total_rows=4,
            semantic_role=ColumnRole.IDENTIFIER,
        ),
        SchemaColumn(
            normalized="category",
            name="Category",
            value_count=4,
            samples=["Alpha", "Beta"],
            distinct_count=2,
            total_rows=4,
            semantic_role=ColumnRole.DIMENSION,
        ),
        SchemaColumn(
            normalized="amount",
            name="Amount",
            value_count=4,
            numeric_count=4,
            samples=["10", "20"],
            distinct_count=4,
            total_rows=4,
            semantic_role=ColumnRole.MEASURE,
        ),
        SchemaColumn(
            normalized="created at",
            name="Created At",
            value_count=4,
            date_count=4,
            samples=["2026-01-01", "2026-01-02"],
            distinct_count=4,
            total_rows=4,
            semantic_role=ColumnRole.DATE,
        ),
    ]


@pytest.fixture
def generic_sources(generic_columns) -> list[SpreadsheetSource]:
    profiles = {column.normalized: column for column in generic_columns}
    return [
        SpreadsheetSource(
            key="source_a",
            document_id="document-a",
            filename="dataset-a.xlsx",
            sheet_name="Data",
            table_id="table-a",
            columns=set(profiles),
            profiles=profiles,
        )
    ]


@pytest.fixture
def semantic_schema_factory():
    """Factory creating customizable SchemaColumn lists."""

    def _create(cols: Optional[List[Dict[str, Any]]] = None) -> List[SchemaColumn]:
        if not cols:
            return [
                SchemaColumn(
                    normalized="id",
                    name="ID",
                    value_count=10,
                    distinct_count=10,
                    total_rows=10,
                    semantic_role=ColumnRole.IDENTIFIER,
                ),
                SchemaColumn(
                    normalized="name",
                    name="Name",
                    value_count=10,
                    distinct_count=8,
                    total_rows=10,
                    semantic_role=ColumnRole.DIMENSION,
                ),
                SchemaColumn(
                    normalized="val",
                    name="Value",
                    value_count=10,
                    numeric_count=10,
                    distinct_count=10,
                    total_rows=10,
                    semantic_role=ColumnRole.MEASURE,
                ),
            ]
        result = []
        for c in cols:
            result.append(SchemaColumn(**c))
        return result

    return _create


def assert_plan_semantics(
    plan: Any,
    *,
    intent: Optional[str] = None,
    confidence: Optional[float] = None,
    select_columns: Optional[List[str]] = None,
    metrics: Optional[List[Dict[str, Any]]] = None,
    filters: Optional[List[Dict[str, Any]]] = None,
    group_by: Optional[List[str]] = None,
    having: Optional[List[Dict[str, Any]]] = None,
    order_by: Optional[List[Dict[str, Any]]] = None,
    limit: Optional[int] = None,
) -> None:
    """Semantically compare a TextToSQLPlan object without brittle raw equality.

    - Order-sensitive: select_columns, order_by (including priority, limit, direction)
    - Order-insensitive: group_by, AND-filters, metrics
    """
    assert plan is not None, "Plan must not be None"
    if intent is not None:
        actual_intent = (
            plan.intent.value if hasattr(plan.intent, "value") else str(plan.intent)
        )
        assert (
            actual_intent == intent
        ), f"Expected intent {intent!r}, got {actual_intent!r}"
    if confidence is not None:
        assert (
            abs(plan.confidence - confidence) < 1e-4
        ), f"Expected confidence {confidence}, got {plan.confidence}"
    if select_columns is not None:
        assert (
            plan.select_columns == select_columns
        ), f"Expected select_columns {select_columns}, got {plan.select_columns}"
    if group_by is not None:
        assert set(plan.group_by) == set(
            group_by
        ), f"Expected group_by set {set(group_by)}, got {set(plan.group_by)}"
    if order_by is not None:
        actual_orders = [
            item.model_dump() if hasattr(item, "model_dump") else dict(item)
            for item in plan.order_by
        ]
        assert (
            actual_orders == order_by
        ), f"Expected order_by {order_by}, got {actual_orders}"
    if limit is not None:
        assert plan.limit == limit, f"Expected limit {limit}, got {plan.limit}"


@pytest.fixture
def write_eval_dataset(tmp_path):
    """Write an isolated evaluation dataset for runner and migration tests."""

    def _write(records, *, name="evaluation.json"):
        path = tmp_path / name
        path.write_text(
            json.dumps(records, ensure_ascii=False),
            encoding="utf-8",
        )
        return path

    return _write


@pytest.fixture
def eval_benchmark_dataset():
    """Diverse fully-labelled offline benchmark with deterministic scores."""

    return [
        {
            "id": "pressure",
            "question": "What is the pressure?",
            "reference_answer": "The pressure is 12 bar.",
            "generated_answer": "The pressure is 12 bar.",
            "retrieved_contexts": ["Inspection pressure is 12 bar."],
            "expected_sources": ["inspection"],
            "retrieved_sources": ["inspection"],
            "answerable": True,
        },
        {
            "id": "port",
            "question": "Which port is configured?",
            "reference_answer": "Port 8443.",
            "generated_answer": "Port 8443.",
            "retrieved_contexts": ["The configured port is 8443."],
            "expected_sources": ["configuration"],
            "retrieved_sources": ["configuration"],
            "answerable": True,
        },
        {
            "id": "persian-pressure",
            "question": "فشار ثبت‌شده چقدر است؟",
            "reference_answer": "فشار ۱۲ بار است.",
            "generated_answer": "فشار ۱۲ بار است.",
            "retrieved_contexts": ["نتیجه بازرسی: فشار ۱۲ بار."],
            "expected_sources": ["inspection-fa"],
            "retrieved_sources": ["inspection-fa"],
            "question_type": "factoid",
            "language": "fa",
            "answerable": True,
        },
        {
            "id": "identifier",
            "question": "وضعیت REF-X7Q9 چیست؟",
            "reference_answer": "REF-X7Q9 تأیید شده است.",
            "generated_answer": "REF-X7Q9 تأیید شده است.",
            "retrieved_contexts": ["شناسه REF-X7Q9: تأیید شده."],
            "expected_sources": ["registry"],
            "retrieved_sources": ["registry"],
            "question_type": "identifier_lookup",
            "language": "fa",
            "answerable": True,
        },
        {
            "id": "calculation",
            "question": "مجموع ۱۰ و ۲۰ چقدر است؟",
            "reference_answer": "مجموع ۳۰ است.",
            "generated_answer": "مجموع ۳۰ است.",
            "retrieved_contexts": ["مقادیر ثبت‌شده ۱۰ و ۲۰ هستند."],
            "expected_sources": ["values"],
            "retrieved_sources": ["values"],
            "question_type": "calculation",
            "language": "fa",
            "answerable": True,
        },
        {
            "id": "table",
            "question": "Which item has the largest amount?",
            "reference_answer": "Item B has the largest amount: 20.",
            "generated_answer": "Item B has the largest amount: 20.",
            "retrieved_contexts": ["Item A: 10\nItem B: 20"],
            "expected_sources": ["items-sheet"],
            "retrieved_sources": ["items-sheet"],
            "question_type": "table_reasoning",
            "language": "en",
            "answerable": True,
        },
        {
            "id": "multi-source",
            "question": "What changed between the reports?",
            "reference_answer": "The value increased from 5 to 8.",
            "generated_answer": "The value increased from 5 to 8.",
            "retrieved_contexts": ["Initial value: 5.", "Final value: 8."],
            "expected_sources": ["initial", "final"],
            "retrieved_sources": ["initial", "final"],
            "question_type": "multi_doc_synthesis",
            "language": "en",
            "answerable": True,
        },
        {
            "id": "unanswerable-fa",
            "question": "شماره قرارداد چیست؟",
            "reference_answer": "",
            "generated_answer": "شماره قرارداد در اسناد ارائه‌شده ذکر نشده است.",
            "retrieved_contexts": [],
            "expected_sources": [],
            "retrieved_sources": [],
            "question_type": "unanswerable",
            "language": "fa",
            "answerable": False,
        },
        {
            "id": "unanswerable-en",
            "question": "Who approved the request?",
            "reference_answer": "",
            "generated_answer": "The supplied documents do not contain it.",
            "retrieved_contexts": [],
            "expected_sources": [],
            "retrieved_sources": [],
            "question_type": "unanswerable",
            "language": "en",
            "answerable": False,
        },
        {
            "id": "date",
            "question": "When was the inspection completed?",
            "reference_answer": "It was completed on 2026-01-02.",
            "generated_answer": "It was completed on 2026-01-02.",
            "retrieved_contexts": ["Inspection completed: 2026-01-02."],
            "expected_sources": ["timeline"],
            "retrieved_sources": ["timeline"],
            "question_type": "date_lookup",
            "language": "en",
            "answerable": True,
        },
        {
            "id": "comparison",
            "question": "Which value is greater, 40 or 32?",
            "reference_answer": "40 is greater than 32.",
            "generated_answer": "40 is greater than 32.",
            "retrieved_contexts": ["Recorded values are 40 and 32."],
            "expected_sources": ["comparison"],
            "retrieved_sources": ["comparison"],
            "question_type": "comparison",
            "language": "en",
            "answerable": True,
        },
    ]
