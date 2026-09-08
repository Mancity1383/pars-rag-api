"""Deterministic engineering benchmark for structural Python/SQL chunking.

This is a fast regression benchmark, not a substitute for downstream retrieval
evaluation.  It checks the properties the ingestion layer owns directly: hard
token ceilings, parser success, declaration metadata, and SQL dependencies.

Run:
    python -m evaluation.code_chunking_benchmark --budget 96
    python -m evaluation.code_chunking_benchmark path/to/file.py query.sql
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp

from src.rag.ingestion.code_chunk_utils import make_fallback_segments
from src.rag.ingestion.code_chunking import chunk_code

_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

_PYTHON_SAMPLE = '''import decimal

DEFAULT_RATE = decimal.Decimal("0.20")

class Invoice:
    @classmethod
    def calculate(cls, amount, discount=0):
        taxable = amount - discount
        tax = taxable * DEFAULT_RATE
        return taxable + tax

def normalize_batch(records):
    normalized = []
    for record in records:
        if record is None:
            continue
        normalized.append(str(record).strip().casefold())
    return normalized
'''

_SQL_SAMPLE = '''CREATE VIEW customer_revenue AS
WITH paid_orders AS (
    SELECT customer_id, amount, paid_at
    FROM orders
    WHERE status = 'paid'
), totals AS (
    SELECT customer_id, SUM(amount) AS revenue
    FROM paid_orders
    GROUP BY customer_id
)
SELECT c.customer_id, c.name, t.revenue
FROM customers c
JOIN totals t ON t.customer_id = c.customer_id;

UPDATE customer_summary s
SET s.last_seen_at = (SELECT MAX(o.paid_at) FROM orders o WHERE o.customer_id = s.customer_id)
WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = s.customer_id);
'''


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    source: str
    hint: str


@dataclass
class StrategyMetrics:
    chunks: int = 0
    elapsed_ms: float = 0.0
    budget_violations: int = 0
    fallback_chunks: int = 0
    expected_definitions: int = 0
    captured_definitions: int = 0
    expected_sql_tables: int = 0
    captured_sql_tables: int = 0

    @property
    def definition_recall(self) -> float | None:
        if not self.expected_definitions:
            return None
        return round(self.captured_definitions / self.expected_definitions, 4)

    @property
    def sql_table_recall(self) -> float | None:
        if not self.expected_sql_tables:
            return None
        return round(self.captured_sql_tables / self.expected_sql_tables, 4)

    def report(self) -> dict[str, object]:
        result = asdict(self)
        result["elapsed_ms"] = round(self.elapsed_ms, 3)
        result["definition_recall"] = self.definition_recall
        result["sql_table_recall"] = self.sql_table_recall
        return result


def count_tokens(value: str) -> int:
    """Cheap deterministic tokenizer used only by this regression benchmark."""

    return len(_TOKEN.findall(value))


def _expected_python_definitions(source: str) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _expected_sql_tables(source: str) -> set[str]:
    try:
        trees = sqlglot.parse(source)
    except sqlglot.errors.SqlglotError:
        return set()
    ctes = {
        cte.alias_or_name.casefold()
        for tree in trees
        for cte in tree.find_all(exp.CTE)
        if cte.alias_or_name
    }
    targets = {
        tree.this.name.casefold()
        for tree in trees
        if isinstance(tree, (exp.Create, exp.Insert, exp.Update, exp.Delete, exp.Merge))
        and isinstance(tree.this, exp.Table)
        and tree.this.name
    }
    return {
        table.name.casefold()
        for tree in trees
        for table in tree.find_all(exp.Table)
        if table.name
        and table.name.casefold() not in ctes
        and table.name.casefold() not in targets
    }


def _baseline_definitions(chunks) -> set[str]:
    definitions: set[str] = set()
    for chunk in chunks:
        try:
            tree = ast.parse(chunk.code)
        except (SyntaxError, ValueError):
            continue
        definitions.update(
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        )
    return definitions


def _measure(case: BenchmarkCase, budget: int, *, structural: bool) -> StrategyMetrics:
    expected_defs = _expected_python_definitions(case.source) if case.hint == "python" else set()
    expected_tables = _expected_sql_tables(case.source) if case.hint == "sql" else set()
    started = time.perf_counter()
    if structural:
        chunks = chunk_code(
            case.source,
            budget,
            count_tokens,
            language_hint=case.hint,
            source_name=case.name,
        )
        captured_defs = {
            value
            for chunk in chunks
            for value in [*chunk.definitions, chunk.symbol.rsplit(".", 1)[-1]]
        }
        captured_tables = {
            table.split(".")[-1].strip('"`[]').casefold()
            for chunk in chunks
            for table in chunk.sql_tables
        }
    else:
        chunks = make_fallback_segments(
            case.source,
            language=case.hint,
            symbol="<fixed-window>",
            max_tokens=budget,
            count_tokens=count_tokens,
        )
        captured_defs = _baseline_definitions(chunks) if case.hint == "python" else set()
        captured_tables = set()
    elapsed = (time.perf_counter() - started) * 1000
    return StrategyMetrics(
        chunks=len(chunks),
        elapsed_ms=elapsed,
        budget_violations=sum(count_tokens(chunk.code) > budget for chunk in chunks),
        fallback_chunks=sum(chunk.is_fallback for chunk in chunks),
        expected_definitions=len(expected_defs),
        captured_definitions=len(expected_defs & captured_defs),
        expected_sql_tables=len(expected_tables),
        captured_sql_tables=len(expected_tables & captured_tables),
    )


def run_benchmark(cases: list[BenchmarkCase], budget: int) -> dict[str, object]:
    """Run both strategies and return a stable JSON-serializable report."""

    return {
        "budget": budget,
        "cases": {
            case.name: {
                "structural": _measure(case, budget, structural=True).report(),
                "fixed_window": _measure(case, budget, structural=False).report(),
            }
            for case in cases
        },
    }


def _load_cases(paths: list[str]) -> list[BenchmarkCase]:
    if not paths:
        return [
            BenchmarkCase("builtin_python.py", _PYTHON_SAMPLE, "python"),
            BenchmarkCase("builtin_sql.sql", _SQL_SAMPLE, "sql"),
        ]
    cases = []
    for raw_path in paths:
        path = Path(raw_path)
        suffix = path.suffix.casefold()
        if suffix not in {".py", ".pyw", ".sql"}:
            raise ValueError(f"Unsupported benchmark file: {path}")
        cases.append(
            BenchmarkCase(
                str(path),
                path.read_text(encoding="utf-8"),
                "sql" if suffix == ".sql" else "python",
            )
        )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Optional UTF-8 .py/.sql files")
    parser.add_argument("--budget", type=int, default=96)
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be positive")
    print(json.dumps(run_benchmark(_load_cases(args.paths), args.budget), indent=2))


if __name__ == "__main__":
    main()
