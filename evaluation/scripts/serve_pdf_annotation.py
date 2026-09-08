"""Serve one blinded PDF annotation assignment on localhost."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.pdf_annotation_server import (  # noqa: E402
    AnnotationHTTPServer,
    AnnotationStore,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the local parser-blinded PDF annotation UI."
    )
    parser.add_argument("--pack-dir", required=True, type=Path)
    parser.add_argument("--slot", required=True, choices=("A", "B", "a", "b"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost"}:
        parser.error("For annotation privacy, --host must be 127.0.0.1 or localhost")
    if not (1024 <= args.port <= 65535):
        parser.error("--port must be between 1024 and 65535")

    slot = args.slot.casefold()
    assignment = args.pack_dir / f"annotator_{slot}.jsonl"
    store = AnnotationStore(assignment)
    expected_slot = slot.upper()
    if store.slot != expected_slot:
        parser.error(
            f"Assignment slot is {store.slot}, but --slot requested {expected_slot}"
        )
    static_dir = PROJECT_ROOT / "evaluation" / "annotation_ui"
    server = AnnotationHTTPServer((args.host, args.port), store, static_dir)
    url = f"http://{args.host}:{args.port}/"
    print(f"ParsIngest annotation UI - slot {store.slot}")
    print(f"Open: {url}")
    print("Press Ctrl+C to stop. Every save creates an atomic backup.")
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nAnnotation server stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
