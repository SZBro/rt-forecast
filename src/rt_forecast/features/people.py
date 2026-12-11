"""Point-in-time features derived from a film's credited people."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime

_UTC_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


@dataclass(frozen=True)
class TrackRecord:
    """A person's average settled score and number of eligible prior films."""

    average_score: float | None
    film_count: int


def _validate_as_of(as_of: str) -> None:
    if not isinstance(as_of, str) or not _UTC_ISO.fullmatch(as_of):
        raise ValueError(f"expected a UTC timestamp like '2026-08-24T14:00:00Z', got {as_of!r}")
    try:
        datetime.strptime(as_of, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError(f"invalid UTC timestamp {as_of!r}") from exc


def _track_record(conn: sqlite3.Connection, film_id: int, as_of: str, role: str) -> TrackRecord:
    _validate_as_of(as_of)

    target = conn.execute("SELECT release_date FROM films WHERE film_id = ?", (film_id,)).fetchone()
    if target is None:
        raise ValueError(f"unknown film_id {film_id}")
    release_date = target["release_date"]
    if release_date is None:
        return TrackRecord(average_score=None, film_count=0)

    row = conn.execute(
        """
        SELECT AVG(score), COUNT(*)
        FROM (
            SELECT prior_film.film_id, AVG(m.settlement_value) AS score
            FROM film_people AS target_credit
            JOIN film_people AS prior_credit
              ON prior_credit.person_id = target_credit.person_id
             AND prior_credit.role = target_credit.role
            JOIN films AS prior_film
              ON prior_film.film_id = prior_credit.film_id
            JOIN markets AS m ON m.film_id = prior_film.film_id
            WHERE target_credit.film_id = ?
              AND target_credit.role = ?
              AND prior_film.film_id != ?
              AND prior_film.release_date < ?
              AND m.settlement_value IS NOT NULL
              AND m.settled_at IS NOT NULL
              AND m.settled_at <= ?
            GROUP BY prior_film.film_id
        )
        """,
        (film_id, role, film_id, release_date, as_of),
    ).fetchone()
    return TrackRecord(average_score=row[0], film_count=row[1])


def director_track_record(conn: sqlite3.Connection, film_id: int, as_of: str) -> TrackRecord:
    """Return directors' average scores and eligible prior-film count.

    Each film contributes once even if it has multiple markets or shares
    multiple directors with the target. Only films released before the target
    and scores settled by ``as_of`` are included. Stored year-only dates may
    make release ordering approximate.
    """
    return _track_record(conn, film_id, as_of, "director")


def writer_track_record(conn: sqlite3.Connection, film_id: int, as_of: str) -> TrackRecord:
    """Return writers' average scores and eligible prior-film count.

    Each film contributes once even if it has multiple markets or shares
    multiple writers with the target. Only films released before the target
    and scores settled by ``as_of`` are included. Stored year-only dates may
    make release ordering approximate.
    """
    return _track_record(conn, film_id, as_of, "writer")


def director_average(conn: sqlite3.Connection, film_id: int, as_of: str) -> float | None:
    """Return the director track-record average, preserving the original API."""
    return director_track_record(conn, film_id, as_of).average_score
