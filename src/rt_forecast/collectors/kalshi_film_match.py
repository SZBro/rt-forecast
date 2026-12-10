"""Match Kalshi events to films already imported from Wikidata and Kaggle."""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import unicodedata
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from rt_forecast.collectors.kalshi import SERIES
from rt_forecast.db.db import (
    default_db_path,
    get_connection,
    load_settings,
)

_YEAR_SUFFIX = re.compile(r"\s*\(\s*(?:19|20)\d{2}\s*\)\s*$")
_ROMAN_NUMERALS = {
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
    "vi": "6",
    "vii": "7",
    "viii": "8",
    "ix": "9",
    "x": "10",
}
_NUMBER_WORDS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
_NUMBER_MARKERS = {"part", "chapter", "volume", "vol"}


@dataclass(frozen=True)
class FilmMatch:
    event_ticker: str
    title: str
    film_id: int
    film_title: str


@dataclass(frozen=True)
class UnmatchedEvent:
    event_ticker: str
    title: str
    reason: str


@dataclass
class MatchResult:
    matched: list[FilmMatch]
    unmatched: list[UnmatchedEvent]

    @property
    def total(self) -> int:
        return len(self.matched) + len(self.unmatched)


def _normalize_title(title: str | None) -> str:
    """Normalize presentation differences without dropping sequel numbers."""
    if not title:
        return ""
    text = _YEAR_SUFFIX.sub("", title)
    text = unicodedata.normalize("NFKD", text).casefold()
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace("&", " and ").replace("\ufffd", " ")
    tokens = re.findall(r"[a-z0-9]+", text)
    if tokens and tokens[-1] in _ROMAN_NUMERALS:
        tokens[-1] = _ROMAN_NUMERALS[tokens[-1]]
    if len(tokens) >= 2 and tokens[-2] in _NUMBER_MARKERS:
        tokens[-1] = _NUMBER_WORDS.get(tokens[-1], tokens[-1])
    return " ".join(tokens)


def _film_year(film: sqlite3.Row) -> int | None:
    if film["release_year"] is not None:
        return int(film["release_year"])
    for column in ("release_date", "original_release_date"):
        value = film[column] if column in film.keys() else None
        if value:
            return int(value[:4])
    return None


def match_kalshi_films(conn: sqlite3.Connection) -> MatchResult:
    """Link confidently matched KXRT events to films and report unresolved ones.

    Titles must normalize to the same words and have a release year within one
    calendar year of the event's inferred release year. Existing non-null
    market links are preserved and treated as already-resolved matches.
    """
    events = conn.execute(
        """SELECT event_ticker, clean_title, release_date
           FROM kalshi_events
           WHERE series_ticker = ?
           ORDER BY event_ticker""",
        (SERIES,),
    ).fetchall()
    if not events:
        return MatchResult([], [])

    film_columns = {row["name"] for row in conn.execute("PRAGMA table_info(films)")}
    date_fields = [
        f"{column} AS {column}" if column in film_columns else f"NULL AS {column}"
        for column in ("release_date", "original_release_date")
    ]
    films = conn.execute(
        f"""SELECT film_id, title, release_year, {", ".join(date_fields)}
            FROM films
            ORDER BY film_id"""
    ).fetchall()
    by_title: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for film in films:
        key = _normalize_title(film["title"])
        if key:
            by_title[key].append(film)

    matches: list[FilmMatch] = []
    unmatched: list[UnmatchedEvent] = []
    pending_updates: list[tuple[int, str]] = []
    for event in events:
        title = event["clean_title"] or ""
        key = _normalize_title(title)
        event_year = int(event["release_date"][:4]) if event["release_date"] else None
        title_candidates = by_title.get(key, [])
        if event_year is None:
            candidates = []
        else:
            candidates = [
                film
                for film in title_candidates
                if _film_year(film) is not None and abs(_film_year(film) - event_year) <= 1
            ]

        if len(candidates) == 1:
            film = candidates[0]
            pending_updates.append((film["film_id"], event["event_ticker"]))
            matches.append(FilmMatch(event["event_ticker"], title, film["film_id"], film["title"]))
            continue

        existing_ids = {
            row["film_id"]
            for row in conn.execute(
                """SELECT DISTINCT film_id FROM markets
                   WHERE series_ticker = ? AND event_ticker = ? AND film_id IS NOT NULL""",
                (SERIES, event["event_ticker"]),
            )
        }
        if len(existing_ids) == 1:
            film_id = next(iter(existing_ids))
            film = next((row for row in films if row["film_id"] == film_id), None)
            if film is not None:
                matches.append(FilmMatch(event["event_ticker"], title, film_id, film["title"]))
                continue
        if len(existing_ids) > 1:
            raise ValueError(
                f"{event['event_ticker']} already links to multiple film IDs: "
                f"{', '.join(str(film_id) for film_id in sorted(existing_ids))}"
            )

        if not title:
            reason = "missing Kalshi title"
        elif not title_candidates:
            reason = "no normalized title match"
        elif event_year is None:
            reason = "release year unavailable for safe matching"
        elif not candidates:
            reason = "title match exists, but no film is within one release year"
        else:
            reason = "multiple films match the title and release year"
        unmatched.append(UnmatchedEvent(event["event_ticker"], title, reason))

    for film_id, event_ticker in pending_updates:
        conflicting_ids = {
            row["film_id"]
            for row in conn.execute(
                """SELECT DISTINCT film_id FROM markets
                   WHERE series_ticker = ? AND event_ticker = ? AND film_id IS NOT NULL""",
                (SERIES, event_ticker),
            )
        }
        if conflicting_ids and conflicting_ids != {film_id}:
            raise ValueError(
                f"{event_ticker} already links to film ID(s) "
                f"{', '.join(str(value) for value in sorted(conflicting_ids))}; "
                f"refusing to replace with {film_id}"
            )

    for film_id, event_ticker in pending_updates:
        conn.execute(
            """UPDATE markets SET film_id = ?
               WHERE series_ticker = ? AND event_ticker = ? AND film_id IS NULL""",
            (film_id, SERIES, event_ticker),
        )
    conn.commit()
    return MatchResult(matches, unmatched)


def main(argv: list[str] | None = None) -> None:
    load_settings()
    parser = argparse.ArgumentParser(
        description="Match Kalshi film events to films imported from Wikidata and Kaggle."
    )
    parser.add_argument("--db", type=Path, help="database file (default: $RT_DB_PATH)")
    args = parser.parse_args(argv)
    db_path = args.db or default_db_path()
    if not db_path.is_file():
        print(f"Database not found: {db_path}", file=sys.stderr)
        sys.exit(1)
    with closing(get_connection(db_path)) as conn:
        result = match_kalshi_films(conn)

    print(f"Matched {len(result.matched)} of {result.total} Kalshi films.")
    if result.matched:
        print("Matched films:")
        for match in result.matched:
            print(
                f"  {match.event_ticker}: {match.title} -> {match.film_title} "
                f"(film_id={match.film_id})"
            )
    if result.unmatched:
        print("Unmatched Kalshi films:")
        for event in result.unmatched:
            print(f"  {event.event_ticker}: {event.title or '(no title)'} [{event.reason}]")
    if not result.total:
        print("No KXRT events found; run rt-kalshi-titles first.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
