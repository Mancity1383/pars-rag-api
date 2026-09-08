"""Run focused, disposable Text-to-SQL checks against real XLSX workbooks.

The script uploads each workbook through the FastAPI file route, waits for the
normal ingestion job, queries the relational projection, verifies exact values
against independently calculated workbook facts, checks SQL/provenance safety,
and removes the temporary project unless ``--keep-projects`` is supplied.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from fastapi.testclient import TestClient  # noqa: E402

from src.config.index import appConfig  # noqa: E402
from src.rag.retrieval.text_to_sql import (  # noqa: E402
    invalidate_text_to_sql_catalog,
    retrieve_text_to_sql_chunks,
)
from src.server import app  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "real_spreadsheets"
DEFAULT_FILES = (
    DATA_DIR / "microsoft_financial_sample.xlsx",
    DATA_DIR / "uci_concrete_compressive_strength.xls",
)


@dataclass(frozen=True)
class QueryCase:
    query: str
    expected_number: Decimal
    tolerance: Decimal
    expectation: str


CASES: dict[str, tuple[QueryCase, ...]] = {
    "microsoft_financial_sample.xlsx": (
        QueryCase(
            query=(
                "In microsoft_financial_sample.xlsx Sheet1, what is the sum of "
                "Profit where Country equals Germany?"
            ),
            expected_number=Decimal("3680388.82"),
            tolerance=Decimal("0.01"),
            expectation="SUM(Profit) for Country=Germany is 3,680,388.82.",
        ),
        QueryCase(
            query=(
                "In microsoft_financial_sample.xlsx Sheet1, count the rows where "
                "Product equals Paseo."
            ),
            expected_number=Decimal("202"),
            tolerance=Decimal("0"),
            expectation="There are 202 source rows with Product=Paseo.",
        ),
        QueryCase(
            query="What is the sum of Sales where Segment equals Government?",
            expected_number=Decimal("52504260.67"),
            tolerance=Decimal("0.01"),
            expectation="SUM(Sales) for Segment=Government is 52,504,260.67.",
        ),
        QueryCase(
            query="What is the average Units Sold where Country equals Canada?",
            expected_number=Decimal("1767.3464285714285"),
            tolerance=Decimal("0.000001"),
            expectation="AVG(Units Sold) for Country=Canada is 1767.3464285714285.",
        ),
        QueryCase(
            query="What is the maximum Profit where Product equals Carretera?",
            expected_number=Decimal("236716"),
            tolerance=Decimal("0.01"),
            expectation="MAX(Profit) for Product=Carretera is 236,716.",
        ),
        QueryCase(
            query="Count the rows where Country equals France.",
            expected_number=Decimal("140"),
            tolerance=Decimal("0"),
            expectation="There are 140 source rows with Country=France.",
        ),
        QueryCase(
            query="What is the average Sales where Segment equals Midmarket?",
            expected_number=Decimal("23818.83075"),
            tolerance=Decimal("0.000001"),
            expectation="AVG(Sales) for Segment=Midmarket is 23,818.83075.",
        ),
        QueryCase(
            query=(
                "What is the minimum Profit where Country equals United States "
                "of America?"
            ),
            expected_number=Decimal("-35550"),
            tolerance=Decimal("0.01"),
            expectation="MIN(Profit) for the United States of America is -35,550.",
        ),
        QueryCase(
            query="What is the sum of Sales where Product equals Montana?",
            expected_number=Decimal("15390801.88"),
            tolerance=Decimal("0.01"),
            expectation="SUM(Sales) for Product=Montana is 15,390,801.88.",
        ),
        QueryCase(
            query="Count the rows where Product equals VTT.",
            expected_number=Decimal("109"),
            tolerance=Decimal("0"),
            expectation="There are 109 source rows with Product=VTT.",
        ),
    ),
    "uci_concrete_compressive_strength.xls": (
        QueryCase(
            query=(
                "In uci_concrete_compressive_strength.xls, count the rows where "
                "Age (day) equals 28."
            ),
            expected_number=Decimal("425"),
            tolerance=Decimal("0"),
            expectation="There are 425 concrete samples with Age (day)=28.",
        ),
        QueryCase(
            query=(
                "In uci_concrete_compressive_strength.xls, what is the average "
                "Concrete compressive strength (MPa) where Age (day) equals 28?"
            ),
            expected_number=Decimal("36.74848028408471"),
            tolerance=Decimal("0.000001"),
            expectation=(
                "The average 28-day concrete compressive strength is "
                "36.74848028408471 MPa."
            ),
        ),
        QueryCase(
            query="Count the rows where Age (day) equals 7.",
            expected_number=Decimal("126"),
            tolerance=Decimal("0"),
            expectation="There are 126 concrete samples with Age (day)=7.",
        ),
        QueryCase(
            query=(
                "What is the average Concrete compressive strength (MPa) where "
                "Age (day) equals 90?"
            ),
            expected_number=Decimal("40.480808577703705"),
            tolerance=Decimal("0.000001"),
            expectation="AVG(strength) for Age (day)=90 is 40.480808577703705 MPa.",
        ),
        QueryCase(
            query="What is the maximum Concrete compressive strength (MPa)?",
            expected_number=Decimal("82.5992248"),
            tolerance=Decimal("0.000001"),
            expectation="The maximum concrete compressive strength is 82.5992248 MPa.",
        ),
        QueryCase(
            query="What is the minimum Concrete compressive strength (MPa)?",
            expected_number=Decimal("2.331807832"),
            tolerance=Decimal("0.000001"),
            expectation="The minimum concrete compressive strength is 2.331807832 MPa.",
        ),
        QueryCase(
            query="Count the rows where Cement (component 1) is greater than 300.",
            expected_number=Decimal("413"),
            tolerance=Decimal("0"),
            expectation="There are 413 samples with Cement (component 1)>300.",
        ),
        QueryCase(
            query=(
                "What is the average Concrete compressive strength (MPa) where "
                "Water (component 4) is greater than 200?"
            ),
            expected_number=Decimal("33.15667143025778"),
            tolerance=Decimal("0.000001"),
            expectation="AVG(strength) where Water (component 4)>200 is 33.15667143025778 MPa.",
        ),
        QueryCase(
            query=(
                "What is the maximum Concrete compressive strength (MPa) where "
                "Age (day) equals 365?"
            ),
            expected_number=Decimal("56.141962252"),
            tolerance=Decimal("0.000001"),
            expectation="MAX(strength) for Age (day)=365 is 56.141962252 MPa.",
        ),
        QueryCase(
            query=(
                "What is the sum of Concrete compressive strength (MPa) where "
                "Cement (component 1) is less than 200?"
            ),
            expected_number=Decimal("7372.527567868001"),
            tolerance=Decimal("0.000001"),
            expectation="SUM(strength) where Cement (component 1)<200 is 7372.527567868001 MPa.",
        ),
    ),
}


def _response_json(response: Any, operation: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(
            f"{operation} returned non-JSON HTTP {response.status_code}: "
            f"{response.text[:500]}"
        ) from exc
    if response.status_code >= 400:
        raise RuntimeError(
            f"{operation} failed with HTTP {response.status_code}: "
            f"{json.dumps(payload, ensure_ascii=False, default=str)[:1000]}"
        )
    return payload


def _wait_for_ingestion(
    client: TestClient,
    project_id: str,
    document_id: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_document: dict[str, Any] = {}
    while time.monotonic() < deadline:
        payload = _response_json(
            client.get(f"/api/projects/{project_id}/files"),
            "list project files",
        )
        last_document = next(
            (
                item
                for item in payload.get("data", [])
                if str(item.get("id")) == document_id
            ),
            {},
        )
        status = str(last_document.get("processing_status") or "").casefold()
        if status == "completed":
            return last_document
        if status == "failed":
            raise RuntimeError(
                "Spreadsheet ingestion failed: "
                + json.dumps(
                    last_document.get("processing_details"),
                    ensure_ascii=False,
                    default=str,
                )
            )
        time.sleep(2.0)
    raise TimeoutError(
        f"Spreadsheet ingestion did not complete within {timeout_seconds:.0f}s; "
        f"last status={last_document.get('processing_status')!r}"
    )


def _numbers(value: Any) -> list[Decimal]:
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (int, float, Decimal)):
        if isinstance(value, float) and not math.isfinite(value):
            return []
        return [Decimal(str(value))]
    if isinstance(value, dict):
        return [number for item in value.values() for number in _numbers(item)]
    if isinstance(value, (list, tuple)):
        return [number for item in value for number in _numbers(item)]
    text = str(value).replace(",", "")
    values = []
    for match in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])", text):
        try:
            values.append(Decimal(match))
        except ArithmeticError:
            continue
    return values


def _evaluate_query(
    project_id: str,
    document_id: str,
    case: QueryCase,
) -> dict[str, Any]:
    started = time.perf_counter()
    chunks = retrieve_text_to_sql_chunks(
        project_id,
        case.query,
        allowed_document_ids=[document_id],
    )
    elapsed = round(time.perf_counter() - started, 3)
    chunk = chunks[0] if chunks else {}
    original = chunk.get("original_content") or {}
    audit = original.get("text_to_sql") or {}
    planner = str(audit.get("planner") or "")
    rows = audit.get("result_rows") or []
    citations = original.get("relational_citations") or []
    sql = str(audit.get("sql") or "")
    observed_numbers = _numbers(rows)
    expected_found = any(
        abs(number - case.expected_number) <= case.tolerance
        for number in observed_numbers
    )
    unsafe_sql = bool(
        re.search(
            r"\b(?:insert|update|delete|merge|alter|drop|truncate|grant|revoke)\b",
            sql,
            flags=re.IGNORECASE,
        )
    )
    calculated = "calculated" in (chunk.get("type") or [])
    checks = {
        "text_to_sql_chunk_returned": bool(chunk),
        "calculated_result_returned": calculated,
        "not_a_clarification": not bool(audit.get("clarification_required")),
        "result_verified": (audit.get("verification") or {}).get("verified") is True,
        "expected_value_exactly_recovered": expected_found,
        "source_row_provenance_returned": bool(citations),
        "provenance_matches_uploaded_document": bool(citations)
        and all(str(item.get("document_id")) == document_id for item in citations),
        "read_only_sql_generated": bool(sql) and not unsafe_sql,
        "planner_path_recorded": planner in {"deterministic", "llm"},
    }
    return {
        "query": case.query,
        "expectation": case.expectation,
        "expected_number": str(case.expected_number),
        "observed_numbers": [str(value) for value in observed_numbers],
        "content": chunk.get("content"),
        "plan": audit.get("plan"),
        "planner": planner or None,
        "sql": sql,
        "result_rows": rows,
        "matched_source_rows": audit.get("matched_source_rows"),
        "citations": citations,
        "verification": audit.get("verification"),
        "elapsed_seconds": elapsed,
        "checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
    }


def _run_workbook(
    client: TestClient,
    path: Path,
    *,
    timeout_seconds: float,
    keep_projects: bool,
) -> dict[str, Any]:
    project_id: str | None = None
    cleanup: dict[str, Any] = {"attempted": False, "succeeded": False}
    report: dict[str, Any] = {
        "status": "failed",
        "workbook": str(path.resolve()),
        "bytes": path.stat().st_size,
        "queries": [],
    }
    try:
        project_payload = _response_json(
            client.post(
                "/api/projects/",
                json={
                    "name": f"codex-xlsx-sql-{path.stem[:35]}-{int(time.time())}",
                    "description": "Disposable real-workbook Text-to-SQL validation",
                },
            ),
            "create project",
        )
        project_id = str(project_payload["data"]["id"])
        with path.open("rb") as stream:
            upload_payload = _response_json(
                client.post(
                    f"/api/projects/{project_id}/files/upload",
                    files={
                        "file": (
                            path.name,
                            stream,
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        )
                    },
                ),
                "upload spreadsheet",
            )
        document_id = str(upload_payload["data"]["id"])
        document = _wait_for_ingestion(
            client,
            project_id,
            document_id,
            timeout_seconds,
        )
        chunks_payload = _response_json(
            client.get(f"/api/projects/{project_id}/files/{document_id}/chunks"),
            "list spreadsheet chunks",
        )
        chunks = chunks_payload.get("data") or []
        details = document.get("processing_details") or {}
        relational = details.get("relational_index") or {}
        report["ingestion"] = {
            "document_id": document_id,
            "status": document.get("processing_status"),
            "chunk_count": len(chunks),
            "relational_index": relational,
            "processing_details": details,
        }
        report["ingestion_checks"] = {
            "ingestion_completed": document.get("processing_status") == "completed",
            "searchable_chunks_created": bool(chunks),
            "relational_rows_created": int(relational.get("rows") or 0) > 0,
            "relational_cells_created": int(relational.get("cells") or 0) > 0,
        }

        invalidate_text_to_sql_catalog(project_id)
        for case in CASES[path.name]:
            report["queries"].append(_evaluate_query(project_id, document_id, case))

        checks = list(report["ingestion_checks"].values()) + [
            passed for query in report["queries"] for passed in query["checks"].values()
        ]
        report["check_summary"] = {
            "passed": sum(bool(item) for item in checks),
            "total": len(checks),
        }
        report["status"] = "passed" if all(checks) else "failed"
    except Exception as exc:  # noqa: BLE001 - preserve the failing stage in report
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if project_id and not keep_projects:
            cleanup["attempted"] = True
            try:
                response = client.delete(f"/api/projects/{project_id}")
                cleanup["http_status"] = response.status_code
                cleanup["succeeded"] = response.status_code < 400
                if not cleanup["succeeded"]:
                    cleanup["error"] = response.text[:1000]
            except Exception as cleanup_error:  # noqa: BLE001
                cleanup["error"] = f"{type(cleanup_error).__name__}: {cleanup_error}"
        report["project_id"] = project_id
        report["cleanup"] = cleanup
        if cleanup["attempted"] and not cleanup["succeeded"]:
            report["status"] = "failed"
    return report


def run(
    paths: list[Path],
    *,
    timeout_seconds: float,
    keep_projects: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    previous_sql_metadata = appConfig.get("text_to_sql_include_sql_metadata", False)
    appConfig["text_to_sql_include_sql_metadata"] = True
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            workbooks = [
                _run_workbook(
                    client,
                    path,
                    timeout_seconds=timeout_seconds,
                    keep_projects=keep_projects,
                )
                for path in paths
            ]
    finally:
        appConfig["text_to_sql_include_sql_metadata"] = previous_sql_metadata

    totals = [
        value
        for workbook in workbooks
        for value in (
            workbook.get("ingestion_checks") or {},
            *(query.get("checks") or {} for query in workbook.get("queries") or []),
        )
    ]
    flat_checks = [passed for group in totals for passed in group.values()]
    all_workbooks_passed = bool(workbooks) and all(
        workbook.get("status") == "passed" for workbook in workbooks
    )
    planner_queries = [
        query
        for workbook in workbooks
        for query in workbook.get("queries") or []
        if query.get("planner") in {"deterministic", "llm"}
    ]
    planner_counts = {
        planner: sum(query.get("planner") == planner for query in planner_queries)
        for planner in ("deterministic", "llm")
    }
    planner_average_seconds = {
        planner: round(
            sum(
                float(query["elapsed_seconds"])
                for query in planner_queries
                if query.get("planner") == planner
            )
            / planner_counts[planner],
            3,
        )
        if planner_counts[planner]
        else None
        for planner in ("deterministic", "llm")
    }
    return {
        "status": (
            "passed"
            if all_workbooks_passed and flat_checks and all(flat_checks)
            else "failed"
        ),
        "runtime": {
            "python": sys.version.split()[0],
            "text_to_sql_enabled": appConfig.get("text_to_sql_enabled"),
            "deterministic_planner_enabled": appConfig.get(
                "text_to_sql_deterministic_enabled"
            ),
            "llm_fallback_enabled": appConfig.get("text_to_sql_llm_fallback_enabled"),
        },
        "workbooks": workbooks,
        "check_summary": {
            "passed": sum(bool(item) for item in flat_checks),
            "total": len(flat_checks),
            "workbooks_passed": all_workbooks_passed,
        },
        "planner_summary": {
            "counts": planner_counts,
            "deterministic_hit_rate": (
                round(planner_counts["deterministic"] / len(planner_queries), 4)
                if planner_queries
                else None
            ),
            "average_query_seconds": planner_average_seconds,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbooks", nargs="*", type=Path)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--keep-projects", action="store_true")
    args = parser.parse_args()
    paths = list(args.workbooks) or list(DEFAULT_FILES)
    for path in paths:
        if not path.is_file():
            parser.error(f"Workbook does not exist: {path}")
        if path.name not in CASES:
            parser.error(f"No reference query cases are defined for: {path.name}")

    report = run(
        paths,
        timeout_seconds=max(30.0, args.timeout),
        keep_projects=args.keep_projects,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
