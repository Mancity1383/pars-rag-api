"""Reset DOCUMENT_CHUNKS embedding storage to native Oracle VECTOR.

This command is intentionally destructive only for existing embedding values. It keeps
chunk text and metadata, and recreates the native HNSW index when required.
"""

from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def main() -> int:
    from src.services.oracle_db import reset_document_chunks_vector_schema

    parser = argparse.ArgumentParser(
        description="Reset Oracle chunk embeddings to VECTOR(dimension, FLOAT32)."
    )
    parser.add_argument(
        "--yes-drop-existing-embeddings",
        action="store_true",
        help="Confirm that incompatible existing embedding values may be discarded.",
    )
    parser.add_argument(
        "--create-hnsw",
        action="store_true",
        help="Also create the optional HNSW index (requires Oracle Vector Memory).",
    )
    args = parser.parse_args()
    if not args.yes_drop_existing_embeddings:
        parser.error("--yes-drop-existing-embeddings is required")

    result = reset_document_chunks_vector_schema(create_hnsw=args.create_hnsw)
    print(
        "Oracle vector schema ready: "
        f"dimension={result['dimension']} format={result['format']} "
        f"column_reset={result['column_reset']} "
        f"index_created={result['index_created']} "
        f"index_status={result['index_status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
