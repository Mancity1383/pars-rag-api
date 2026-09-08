"""Create/backfill the Oracle Text candidate index used by hybrid retrieval."""

from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main() -> int:
    from src.services.oracle_search_schema import ensure_oracle_text_schema

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-backfill",
        action="store_true",
        help="Create the schema without populating lexical text for existing chunks.",
    )
    parser.add_argument(
        "--rebuild-existing",
        action="store_true",
        help="Rebuild lexical text for every existing chunk, not only NULL rows.",
    )
    args = parser.parse_args()
    result = ensure_oracle_text_schema(
        backfill=not args.skip_backfill,
        rebuild_lexical_content=args.rebuild_existing,
    )
    print(
        "Oracle hybrid search schema ready: "
        f"column_created={result['column_created']} "
        f"preference_created={result['preference_created']} "
        f"index_created={result['index_created']} "
        f"backfilled_rows={result['backfilled_rows']} "
        f"lexer={result['lexer']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
