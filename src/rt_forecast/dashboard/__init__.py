"""Streamlit dashboard (#42): Kalshi prices vs our forecasts, simulated trades, P&L.

    uv run rt-dashboard                    # data/rt.db (or $RT_DB_PATH), test films hidden
    uv run rt-dashboard --db other.db
    uv run rt-dashboard --show-test        # only for the one final test-set look

That runs `streamlit run src/rt_forecast/dashboard/app.py -- <args>`; the
same command typed by hand works too. The database is opened read-only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).with_name("app.py")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Arguments shared by the launcher and app.py (which reads what follows `--`)."""
    parser = argparse.ArgumentParser(description="Open the rt-forecast dashboard (read-only).")
    parser.add_argument("--db", help="SQLite file (default: $RT_DB_PATH or data/rt.db)")
    parser.add_argument(
        "--show-test",
        action="store_true",
        help="also show test-split films and runs (the test set is looked at once, at the end)",
    )
    parser.add_argument("--port", type=int, help="port for the local web server")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP)]
    if args.port:
        cmd += ["--server.port", str(args.port)]
    cmd.append("--")
    if args.db:
        cmd += ["--db", args.db]
    if args.show_test:
        cmd.append("--show-test")
    raise SystemExit(subprocess.call(cmd))
