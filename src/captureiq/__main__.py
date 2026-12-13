"""Launch CaptureIQ3D locally.

Usage:
    python -m captureiq                 # http://127.0.0.1:8000
    python -m captureiq --port 8080
    python -m captureiq --db path/to/analysis.db --no-browser

The server is intentionally loopback-only because the application reads and
writes local project directories.
"""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from typing import Optional, Sequence

from captureiq import __version__

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="captureiq",
        description=(
            "CaptureIQ3D: local CPU-only image preflight and subset selection "
            "for 3D reconstruction."
        ),
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="TCP port (default: 8000).")
    parser.add_argument(
        "--db",
        default=None,
        help="Path to the SQLite database (default: ./analysis.db).",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window.")
    parser.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug"])
    parser.add_argument("--version", action="version", version=f"CaptureIQ3D {__version__}")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.host not in LOOPBACK_HOSTS:
        print(
            f"Refusing to bind to non-loopback host {args.host!r}.\n"
            "CaptureIQ3D can read and write local project directories and is restricted "
            "to loopback hosts.",
            file=sys.stderr,
        )
        return 2

    import uvicorn

    from captureiq.api.app import create_app

    app = create_app(db_path=args.db)
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"

    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    print(f"CaptureIQ3D {__version__} — {url}")
    print("Press Ctrl+C to stop. All processing stays on this machine.")
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
