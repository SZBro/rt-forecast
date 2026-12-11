"""Point-in-time features derived from a film's genres."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime

_UTC_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


def genre_average(conn: sqlite3.Connection, film_id: int, as_of: str) -> float | None:
    """Average settled Tomatometer score for earlier films sharing a target genre.

    Each prior film counts once, even when it shares multiple genres with the
    target or has several threshold markets. Scores are included only after
    their Kalshi settlement was available by ``as_of``.
    """
    if not isinstance(as_of, str) or not _UTC_ISO.fullmatch(as_of):
        raise ValueError(f"expected a UTC timestamp like '2026-08-24T14:00:00Z', got {as_of!r}")
    try:
        datetime.strptime(as_of, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError(f"invalid UTC timestamp {as_of!r}") from exc

    target = conn.execute("SELECT release_date FROM films WHERE film_id = ?", (film_id,)).fetchone()
    if target is None:
        raise ValueError(f"unknown film_id {film_id}")
    release_date = target["release_date"]
    if release_date is None:
        return None

    row = conn.execute(
        """
        SELECT AVG(score)
        FROM (
            SELECT prior_film.film_id, AVG(m.settlement_value) AS score
            FROM film_genres AS target_genre
            JOIN film_genres AS prior_genre
              ON prior_genre.genre = target_genre.genre
            JOIN films AS prior_film
              ON prior_film.film_id = prior_genre.film_id
            JOIN markets AS m ON m.film_id = prior_film.film_id
            WHERE target_genre.film_id = ?
              AND prior_film.film_id != ?
              AND prior_film.release_date < ?
              AND m.result IS NOT NULL
              AND m.settlement_value IS NOT NULL
              AND m.settled_at IS NOT NULL
              AND m.settled_at <= ?
            GROUP BY prior_film.film_id
        )
        """,
        (film_id, film_id, release_date, as_of),
    ).fetchone()
    return row[0]
