from __future__ import annotations

import pytest

from evaluation.code_chunking_benchmark import BenchmarkCase, run_benchmark

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_code_chunking_benchmark_reports_hard_budget_and_structural_metadata():
    cases = [
        BenchmarkCase(
            "sample.py",
            "import math\n\ndef area(radius):\n    return math.pi * radius ** 2\n",
            "python",
        ),
        BenchmarkCase(
            "sample.sql",
            "SELECT customer_id, SUM(amount) FROM orders GROUP BY customer_id;",
            "sql",
        ),
    ]

    report = run_benchmark(cases, budget=20)

    python_metrics = report["cases"]["sample.py"]["structural"]
    sql_metrics = report["cases"]["sample.sql"]["structural"]
    assert python_metrics["budget_violations"] == 0
    assert python_metrics["definition_recall"] == 1.0
    assert sql_metrics["budget_violations"] == 0
    assert sql_metrics["sql_table_recall"] == 1.0
