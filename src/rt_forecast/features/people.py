"""Point-in-time features derived from a film's credited people."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime

_UTC_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


@dataclass(frozen=True)
class TrackRecord:
    """A person's average prior-film score and number of eligible films."""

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

    target = conn.execute(
        "SELECT release_date, release_year FROM films WHERE film_id = ?", (film_id,)
    ).fetchone()
    if target is None:
        raise ValueError(f"unknown film_id {film_id}")
    if target["release_date"] is None and target["release_year"] is None:
        return TrackRecord(average_score=None, film_count=0)

    row = conn.execute(
        """
        WITH candidates AS (
            SELECT DISTINCT prior_film.film_id
            FROM film_people AS target_credit
            JOIN film_people AS prior_credit
              ON prior_credit.person_id = target_credit.person_id
             AND prior_credit.role = target_credit.role
            JOIN films AS target_film ON target_film.film_id = target_credit.film_id
            JOIN films AS prior_film ON prior_film.film_id = prior_credit.film_id
            WHERE target_credit.film_id = ?
              AND target_credit.role = ?
              AND prior_film.film_id != ?
              AND (
                  (
                      target_film.release_date IS NOT NULL
                      AND prior_film.release_date IS NOT NULL
                      AND prior_film.release_date < target_film.release_date
                  )
                  OR (
                      (target_film.release_date IS NULL OR prior_film.release_date IS NULL)
                      AND COALESCE(
                          prior_film.release_year,
                          CAST(SUBSTR(prior_film.release_date, 1, 4) AS INTEGER)
                      ) < COALESCE(
                          target_film.release_year,
                          CAST(SUBSTR(target_film.release_date, 1, 4) AS INTEGER)
                      )
                  )
              )
        ),
        market_scores AS (
            SELECT film_id, AVG(settlement_value) AS score
            FROM markets
            WHERE film_id IN (SELECT film_id FROM candidates)
              AND settlement_value IS NOT NULL
              AND settled_at IS NOT NULL
              AND settled_at <= ?
            GROUP BY film_id
        ),
        kaggle_scores AS (
            SELECT r.film_id,
                   100.0 * SUM(CASE WHEN r.rt_label = 'fresh' THEN 1 ELSE 0 END)
                       / COUNT(*) AS score
            FROM reviews AS r
            JOIN films AS kaggle_film ON kaggle_film.film_id = r.film_id
            WHERE r.film_id IN (SELECT film_id FROM candidates)
              AND r.source = 'kaggle'
              AND r.rt_label IN ('fresh', 'rotten')
              AND r.published_date < SUBSTR(?, 1, 10)
              AND COALESCE(
                  kaggle_film.release_year,
                  CAST(SUBSTR(kaggle_film.release_date, 1, 4) AS INTEGER)
              ) < 2021
            GROUP BY r.film_id
        ),
        scores AS (
            SELECT candidates.film_id, COALESCE(market_scores.score, kaggle_scores.score) AS score
            FROM candidates
            LEFT JOIN market_scores USING (film_id)
            LEFT JOIN kaggle_scores USING (film_id)
            WHERE market_scores.score IS NOT NULL OR kaggle_scores.score IS NOT NULL
        )
        SELECT AVG(score), COUNT(*) FROM scores
        """,
        (film_id, role, film_id, as_of, as_of),
    ).fetchone()
    return TrackRecord(average_score=row[0], film_count=row[1])


def director_track_record(conn: sqlite3.Connection, film_id: int, as_of: str) -> TrackRecord:
    """Return directors' average scores and eligible prior-film count.

    Each film contributes once even if it has multiple markets or shares
    multiple directors with the target. Kalshi settlements are used when
    available by ``as_of``; otherwise, pre-2021 Kaggle films use their
    Fresh-review fraction published before ``as_of``. Films with exact release
    dates are ordered by date; if either date is missing, only a strictly
    earlier release year establishes order.
    """
    return _track_record(conn, film_id, as_of, "director")


def writer_track_record(conn: sqlite3.Connection, film_id: int, as_of: str) -> TrackRecord:
    """Return writers' average scores and eligible prior-film count.

    Each film contributes once even if it has multiple markets or shares
    multiple writers with the target. Kalshi settlements are used when
    available by ``as_of``; otherwise, pre-2021 Kaggle films use their
    Fresh-review fraction published before ``as_of``. Films with exact release
    dates are ordered by date; if either date is missing, only a strictly
    earlier release year establishes order.
    """
    return _track_record(conn, film_id, as_of, "writer")


def director_average(conn: sqlite3.Connection, film_id: int, as_of: str) -> float | None:
    """Return the director track-record average, preserving the original API."""
    return director_track_record(conn, film_id, as_of).average_score
