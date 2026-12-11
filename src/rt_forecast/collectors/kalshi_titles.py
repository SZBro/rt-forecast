"""Extract event-level Kalshi film titles for later matching to our film table.

Run after the market history backfill:

    uv run rt-kalshi-titles
    uv run rt-kalshi-titles --event KXRT-RES

Kalshi's event subtitle is the clean film title. Its event data does not
include a release date, so release_date is inferred as the Friday three days
before the latest scheduled Monday settlement. Non-Monday settlement dates
are left without an inferred release date and listed for review.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from rt_forecast.collectors.kalshi import SERIES, Event, KalshiClient, RawFetch
from rt_forecast.db.db import (
    default_db_path,
    default_raw_dir,
    get_connection,
    init_db,
    load_settings,
    utc_now_iso,
)

log = logging.getLogger("rt_forecast.kalshi_titles")

_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_RT_TITLE_SUFFIX = re.compile(
    r"(?:\s*[·|:]\s*|\s+)Rotten Tomatoes score\??\s*$",
    re.IGNORECASE,
)
_NUMBERED_TITLE = re.compile(
    r"\b(?:\d{1,2}|II|III|IV|V|VI|VII|VIII|IX|X)\b"
    r"|\b(?:part|chapter|volume|vol\.?)\s+(?:\d+|[ivxlcdm]+)\b",
    re.IGNORECASE,
)


@dataclass
class ExtractionResult:
    """Summary of event rows saved and cases needing manual review."""

    saved: int = 0
    odd_cases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _clean_title(event: Event) -> tuple[str | None, bool]:
    """Use a subtitle only when it occurs in the event title; otherwise clean the title."""
    subtitle = event.sub_title.strip()
    event_title = event.title.strip()
    compact_subtitle = " ".join(subtitle.split()).casefold()
    compact_event_title = " ".join(event_title.split()).casefold()
    if compact_subtitle and compact_subtitle in compact_event_title:
        return subtitle, False

    cleaned = _RT_TITLE_SUFFIX.sub("", event_title).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "\"'“”‘’":
        cleaned = cleaned[1:-1].strip()
    return (cleaned or None), bool(cleaned)


def _title_odd_cases(title: str | None) -> list[str]:
    if not title:
        return ["missing_clean_title"]
    cases = []
    if ":" in title:
        cases.append("title_has_colon")
    if _YEAR.search(title):
        cases.append("title_contains_year")
    if _NUMBERED_TITLE.search(title):
        cases.append("numbered_or_sequel_title")
    return cases


def _refresh_duplicate_title_cases(conn: sqlite3.Connection) -> set[str]:
    """Keep duplicate_title flags accurate across all extracted KXRT events."""
    rows = conn.execute(
        """SELECT event_ticker, clean_title, odd_cases
           FROM kalshi_events
           WHERE series_ticker = ?""",
        (SERIES,),
    ).fetchall()
    by_title: dict[str, list[str]] = {}
    for row in rows:
        title = " ".join((row["clean_title"] or "").split()).casefold()
        if title:
            by_title.setdefault(title, []).append(row["event_ticker"])
    duplicate_tickers = {
        ticker for tickers in by_title.values() if len(tickers) > 1 for ticker in tickers
    }

    now = utc_now_iso()
    for row in rows:
        cases = json.loads(row["odd_cases"])
        cases = [case for case in cases if case != "duplicate_title"]
        if row["event_ticker"] in duplicate_tickers:
            cases.append("duplicate_title")
        if cases != json.loads(row["odd_cases"]):
            conn.execute(
                """UPDATE kalshi_events
                   SET odd_cases = ?, updated_at = ?
                   WHERE event_ticker = ?""",
                (json.dumps(cases), now, row["event_ticker"]),
            )
    conn.commit()
    return duplicate_tickers


def _event_metadata(conn: sqlite3.Connection) -> dict[str, tuple[str | None, int]]:
    rows = conn.execute(
        """
        SELECT event_ticker,
               MAX(settles_at) AS settles_at,
               COUNT(DISTINCT substr(settles_at, 1, 10)) AS settlement_dates
        FROM markets
        WHERE series_ticker = ?
        GROUP BY event_ticker
        ORDER BY event_ticker
        """,
        (SERIES,),
    ).fetchall()
    return {row["event_ticker"]: (row["settles_at"], row["settlement_dates"]) for row in rows}


def _release_date(settles_at: str | None) -> str | None:
    """Infer a Friday wide release only for a scheduled Monday settlement."""
    if not settles_at:
        return None
    settlement_date = date.fromisoformat(settles_at[:10])
    if settlement_date.weekday() != 0:
        return None
    return (settlement_date - timedelta(days=3)).isoformat()


class TitleExtractor:
    """Fetch Kalshi event display names and persist event-level matching data."""

    def __init__(self, conn: sqlite3.Connection, client: KalshiClient):
        self.conn = conn
        self.client = client
        self.client.on_fetch = self._record_fetch
        self._last_fetch_id: int | None = None

    def _record_fetch(self, fetch: RawFetch) -> None:
        cur = self.conn.execute(
            """INSERT INTO raw_fetches
                   (source, url, fetched_at, status_code, file_path, sha256, byte_size)
               VALUES ('kalshi', ?, ?, ?, ?, ?, ?)""",
            (
                fetch.url,
                fetch.fetched_at,
                fetch.status_code,
                fetch.file_path,
                fetch.sha256,
                fetch.byte_size,
            ),
        )
        self.conn.commit()
        self._last_fetch_id = cur.lastrowid

    def extract(self, events: set[str] | None = None) -> ExtractionResult:
        metadata = _event_metadata(self.conn)
        if not metadata:
            return ExtractionResult(errors=["no KXRT markets found; run rt-backfill-kalshi first"])

        selected = sorted(events) if events else sorted(metadata)
        result = ExtractionResult()
        saved_tickers = []
        unknown = set(selected) - metadata.keys()
        if unknown:
            result.errors.append(f"events not found in the backfill: {', '.join(sorted(unknown))}")
            selected = [ticker for ticker in selected if ticker in metadata]

        for ticker in selected:
            settles_at, settlement_dates = metadata[ticker]
            self._last_fetch_id = None
            try:
                event = self.client.get_event(ticker)
                if self._last_fetch_id is None:
                    raise RuntimeError(f"no raw fetch recorded for {ticker}")
                if event.event_ticker != ticker or event.series_ticker != SERIES:
                    raise ValueError(
                        f"unexpected event identity: {event.series_ticker}/{event.event_ticker}"
                    )
                self._save_event(event, settles_at, settlement_dates, self._last_fetch_id)
            except Exception as exc:
                log.warning("title extraction for %s failed: %s", ticker, exc)
                result.errors.append(f"{ticker}: {exc}")
                continue

            result.saved += 1
            saved_tickers.append(ticker)

        if saved_tickers:
            duplicate_tickers = _refresh_duplicate_title_cases(self.conn)
            for ticker in sorted(set(saved_tickers) | duplicate_tickers):
                row = self.conn.execute(
                    "SELECT odd_cases FROM kalshi_events WHERE event_ticker = ?",
                    (ticker,),
                ).fetchone()
                cases = tuple(json.loads(row["odd_cases"]))
                if cases:
                    result.odd_cases[ticker] = cases
        return result

    def _save_event(
        self,
        event: Event,
        settles_at: str | None,
        settlement_dates: int,
        raw_fetch_id: int,
    ) -> None:
        clean_title, used_fallback = _clean_title(event)
        cases = _title_odd_cases(clean_title)
        if used_fallback:
            cases.append("clean_title_from_event_title_fallback")
        if not settles_at:
            cases.append("missing_scheduled_settlement")
        elif date.fromisoformat(settles_at[:10]).weekday() != 0:
            cases.append("settlement_not_monday")
        if settlement_dates > 1:
            cases.append("multiple_scheduled_settlement_dates")

        self.conn.execute(
            """INSERT INTO kalshi_events
                   (event_ticker, series_ticker, kalshi_title, clean_title, settles_at,
                    release_date, release_date_method, odd_cases, raw_fetch_id, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (event_ticker) DO UPDATE SET
                   series_ticker = excluded.series_ticker,
                   kalshi_title = excluded.kalshi_title,
                   clean_title = excluded.clean_title,
                   settles_at = excluded.settles_at,
                   release_date = excluded.release_date,
                   release_date_method = excluded.release_date_method,
                   odd_cases = excluded.odd_cases,
                   raw_fetch_id = excluded.raw_fetch_id,
                   updated_at = excluded.updated_at""",
            (
                event.event_ticker,
                event.series_ticker,
                event.title.strip() or None,
                clean_title,
                settles_at,
                _release_date(settles_at),
                "settles_at_minus_3_days" if _release_date(settles_at) else None,
                json.dumps(cases),
                raw_fetch_id,
                utc_now_iso(),
            ),
        )
        self.conn.commit()


def extract_titles(
    db_path: str | Path | None = None,
    raw_dir: str | Path | None = None,
    events: set[str] | None = None,
    *,
    client_factory: Callable[[Path], KalshiClient] = KalshiClient,
) -> ExtractionResult:
    """Open the database and client, extract selected (or all) KXRT events."""
    db_path = Path(db_path or default_db_path())
    raw_dir = Path(raw_dir or default_raw_dir())
    with closing(get_connection(db_path)) as conn, client_factory(raw_dir) as client:
        return TitleExtractor(conn, client).extract(events)


def main(argv: list[str] | None = None) -> None:
    load_settings()
    parser = argparse.ArgumentParser(
        description="Extract clean titles and inferred release dates for backfilled KXRT events."
    )
    parser.add_argument("--db", type=Path, help="database file (default: $RT_DB_PATH)")
    parser.add_argument("--raw-dir", type=Path, help="raw response folder (default: $RT_RAW_DIR)")
    parser.add_argument(
        "--event",
        action="append",
        metavar="EVENT_TICKER",
        help="only this event (repeatable; default: every backfilled KXRT event)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    db_path = args.db or default_db_path()
    if not db_path.is_file():
        init_db(db_path)
    else:
        with closing(get_connection(db_path)) as conn:
            initialized = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'kalshi_events'"
            ).fetchone()
        if initialized is None:
            init_db(db_path)
    result = extract_titles(db_path, args.raw_dir, set(args.event) if args.event else None)
    print(f"Saved metadata for {result.saved} events.")
    if result.odd_cases:
        print("Odd cases to review:")
        tickers = sorted(result.odd_cases)
        placeholders = ",".join("?" for _ in tickers)
        with closing(get_connection(args.db)) as conn:
            titles = {
                row["event_ticker"]: row["clean_title"]
                for row in conn.execute(
                    f"""SELECT event_ticker, clean_title FROM kalshi_events
                        WHERE event_ticker IN ({placeholders})""",
                    tickers,
                )
            }
        for ticker in tickers:
            title = titles.get(ticker) or "(no title)"
            print(f"  {ticker}: {title} [{', '.join(result.odd_cases[ticker])}]")
    for error in result.errors:
        print(f"ERROR: {error}", file=sys.stderr)
    sys.exit(0 if result.ok else 1)


if __name__ == "__main__":
    main()
