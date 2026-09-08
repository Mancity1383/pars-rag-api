"""Build a compact local cache from a raw FarsNet export.

Usage:
    python -m src.rag.retrieval.text_to_sql.build_farsnet_cache /path/to/farsnet.xml data/farsnet/farsnet.cache.json

Supported input formats: WN-LMF XML, JSON/JSONL, TSV, CSV.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.rag.retrieval.text_to_sql.farsnet_lexicon import FarsNetLexicon


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile FarsNet export to fast JSON cache")
    parser.add_argument("source", help="Path to FarsNet export file (XML, JSON, TSV, CSV)")
    parser.add_argument(
        "destination",
        nargs="?",
        default="data/farsnet/farsnet.cache.json",
        help="Output destination path for the normalized JSON cache",
    )
    args = parser.parse_args()

    lexicon = FarsNetLexicon.load(args.source)
    stats = lexicon.stats()
    if not stats.words or not stats.synsets:
        raise SystemExit(
            "No FarsNet lexical memberships were detected. "
            "Please check the export format/columns before compiling cache."
        )

    destination = Path(args.destination)
    lexicon.to_cache(destination)
    print(f"source={stats.source}")
    print(f"words={stats.words}")
    print(f"synsets={stats.synsets}")
    print(f"memberships={stats.memberships}")
    print(f"cache_created={destination.resolve()}")


if __name__ == "__main__":
    main()
