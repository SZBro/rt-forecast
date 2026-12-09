"""Tests for point-in-time film features."""

from contextlib import closing

import pytest

from rt_forecast.db.db import get_connection, init_db
from rt_forecast.features.people import director_average

NOW = "2026-12-08T00:00:00Z"


@pytest.fixture
def conn(tmp_path):
    with closing(get_connection(init_db(tmp_path / "rt.db"))) as conn:
        yield conn


def add_film(conn, title, release_date):
    cursor = conn.execute(
        "INSERT INTO films (title, release_date, created_at) VALUES (?, ?, ?)",
        (title, release_date, NOW),
    )
    return cursor.lastrowid


def add_market(conn, film_id, event, settled_at, score, threshold=60):
    conn.execute(
        """
        INSERT INTO markets (
            ticker, event_ticker, series_ticker, film_id, threshold, strike_type,
            settles_at, result, settlement_value, settled_at, first_seen_at, updated_at
        )
        VALUES (?, ?, 'KXRT', ?, ?, 'greater', ?, 'yes', ?, ?, ?, ?)
        """,
        (
            f"KXRT-{event}-{threshold}",
            f"KXRT-{event}",
            film_id,
            threshold,
            settled_at,
            score,
            settled_at,
            NOW,
            NOW,
        ),
    )


def test_director_average_excludes_target_future_releases_and_unavailable_scores(conn):
    director = conn.execute(
        "INSERT INTO people (name, created_at) VALUES ('A Director', ?)",
        (NOW,),
    ).lastrowid

    previous_a = add_film(conn, "Previous A", "2020-03-04")
    previous_b = add_film(conn, "Previous B", "2023-08-01")
    target = add_film(conn, "Target", "2024-06-15")
    future = add_film(conn, "Future", "2024-06-20")
    unavailable = add_film(conn, "Not settled yet", "2023-05-01")

    for film_id in (previous_a, previous_b, target, future, unavailable):
        conn.execute(
            "INSERT INTO film_people (film_id, person_id, role) VALUES (?, ?, 'director')",
            (film_id, director),
        )

    add_market(conn, previous_a, "PREVA", "2020-03-10T00:00:00Z", 80, threshold=60)
    add_market(conn, previous_a, "PREVA", "2020-03-10T00:00:00Z", 80, threshold=70)
    add_market(conn, previous_b, "PREVB", "2023-08-10T00:00:00Z", 60)
    add_market(conn, target, "TARGET", "2024-07-01T00:00:00Z", 0)
    add_market(conn, future, "FUTURE", "2024-07-05T00:00:00Z", 100)
    add_market(conn, unavailable, "LATE", "2024-07-11T00:00:00Z", 100)

    assert director_average(conn, target, "2024-07-10T00:00:00Z") == pytest.approx(70)
