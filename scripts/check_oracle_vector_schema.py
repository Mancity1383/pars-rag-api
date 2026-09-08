"""Print a non-destructive Oracle VECTOR/HNSW schema health report."""

from __future__ import annotations

import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main() -> int:
    from src.services.oracle_db import inspect_document_chunks_vector_schema

    report = inspect_document_chunks_vector_schema()
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    backend = str(report.get("configured_backend") or "")
    if backend == "oracle_hnsw" and not report.get("hnsw_ready"):
        return 2
    if not report.get("table_exists") or not report.get("vector_column_compatible"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
