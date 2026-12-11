"""Tests for point-in-time film features."""

from contextlib import closing

import pytest

from rt_forecast.db.db import get_connection, init_db
from rt_forecast.features.genres import genre_average
from rt_forecast.features.people import (
    TrackRecord,
    director_average,
    director_track_record,
    writer_track_record,
)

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

    record = director_track_record(conn, target, "2024-07-10T00:00:00Z")
    assert record.average_score == pytest.approx(70)
    assert record.film_count == 2
    assert director_average(conn, target, "2024-07-10T00:00:00Z") == pytest.approx(70)


def test_director_average_includes_co_directors(conn):
    directors = [
        conn.execute(
            "INSERT INTO people (name, created_at) VALUES (?, ?)",
            (name, NOW),
        ).lastrowid
        for name in ("Director A", "Director B")
    ]
    previous_a = add_film(conn, "Previous A", "2020-03-04")
    previous_b = add_film(conn, "Previous B", "2022-08-01")
    target = add_film(conn, "Target", "2024-06-15")

    for film_id, director in (
        (previous_a, directors[0]),
        (previous_b, directors[1]),
        (target, directors[0]),
        (target, directors[1]),
    ):
        conn.execute(
            "INSERT INTO film_people (film_id, person_id, role) VALUES (?, ?, 'director')",
            (film_id, director),
        )

    add_market(conn, previous_a, "PREVA", "2020-03-10T00:00:00Z", 80)
    add_market(conn, previous_b, "PREVB", "2022-08-10T00:00:00Z", 60)

    assert director_average(conn, target, "2024-07-10T00:00:00Z") == pytest.approx(70)


def test_director_average_ignores_writer_credits(conn):
    director = conn.execute(
        "INSERT INTO people (name, created_at) VALUES ('Director', ?)",
        (NOW,),
    ).lastrowid
    writer = conn.execute(
        "INSERT INTO people (name, created_at) VALUES ('Writer', ?)",
        (NOW,),
    ).lastrowid
    previous = add_film(conn, "Previous", "2020-03-04")
    writer_credit_only = add_film(conn, "Writer credit only", "2021-03-04")
    director_credit_only = add_film(conn, "Director credit only", "2022-03-04")
    target = add_film(conn, "Target", "2024-06-15")

    credits = (
        (previous, director, "director"),
        (writer_credit_only, director, "writer"),
        (director_credit_only, writer, "director"),
        (target, director, "director"),
        (target, writer, "writer"),
    )
    conn.executemany(
        "INSERT INTO film_people (film_id, person_id, role) VALUES (?, ?, ?)",
        credits,
    )

    add_market(conn, previous, "PREV", "2020-03-10T00:00:00Z", 80)
    add_market(conn, writer_credit_only, "WRITER", "2021-03-10T00:00:00Z", 0)
    add_market(conn, director_credit_only, "DIRECTOR", "2022-03-10T00:00:00Z", 0)

    assert director_average(conn, target, "2024-07-10T00:00:00Z") == pytest.approx(80)


def test_writer_track_record_excludes_later_releases(conn):
    writer = conn.execute(
        "INSERT INTO people (name, created_at) VALUES ('A Writer', ?)",
        (NOW,),
    ).lastrowid
    previous_a = add_film(conn, "Previous A", "2020-03-04")
    previous_b = add_film(conn, "Previous B", "2023-08-01")
    target = add_film(conn, "Target", "2024-06-15")
    later = add_film(conn, "Later", "2024-06-20")

    for film_id in (previous_a, previous_b, target, later):
        conn.execute(
            "INSERT INTO film_people (film_id, person_id, role) VALUES (?, ?, 'writer')",
            (film_id, writer),
        )

    add_market(conn, previous_a, "PREVA", "2020-03-10T00:00:00Z", 80)
    add_market(conn, previous_b, "PREVB", "2023-08-10T00:00:00Z", 60)
    add_market(conn, later, "LATER", "2024-07-05T00:00:00Z", 100)

    record = writer_track_record(conn, target, "2024-07-10T00:00:00Z")
    assert record == TrackRecord(average_score=70, film_count=2)


@pytest.mark.parametrize(
    "as_of",
    [None, "2024-07-10", "2024-07-10T00:00:00+00:00", "2024-02-30T00:00:00Z"],
)
def test_director_average_rejects_bad_timestamps(conn, as_of):
    target = add_film(conn, "Target", "2024-06-15")

    with pytest.raises(ValueError):
        director_average(conn, target, as_of)


def test_genre_average_excludes_future_films_and_counts_each_prior_film_once(conn):
    previous_a = add_film(conn, "Previous A", "2020-03-04")
    previous_b = add_film(conn, "Previous B", "2022-08-01")
    target = add_film(conn, "Target", "2024-06-15")
    future = add_film(conn, "Future", "2024-06-20")
    unavailable = add_film(conn, "Not settled yet", "2023-05-01")

    for film_id, genres in (
        (previous_a, ("Drama", "Comedy")),
        (previous_b, ("Comedy",)),
        (target, ("Drama", "Comedy")),
        (future, ("Drama",)),
        (unavailable, ("Comedy",)),
    ):
        conn.executemany(
            "INSERT INTO film_genres (film_id, genre) VALUES (?, ?)",
            [(film_id, genre) for genre in genres],
        )

    add_market(conn, previous_a, "PREVA", "2020-03-10T00:00:00Z", 70, threshold=60)
    add_market(conn, previous_a, "PREVA", "2020-03-10T00:00:00Z", 70, threshold=70)
    add_market(conn, previous_b, "PREVB", "2022-08-10T00:00:00Z", 50)
    add_market(conn, target, "TARGET", "2024-07-01T00:00:00Z", 0)
    add_market(conn, future, "FUTURE", "2024-07-05T00:00:00Z", 100)
    add_market(conn, unavailable, "LATE", "2024-07-11T00:00:00Z", 100)

    assert genre_average(conn, target, "2024-07-10T00:00:00Z") == pytest.approx(60)


@pytest.mark.parametrize(
    "as_of",
    [None, "2024-07-10", "2024-07-10T00:00:00+00:00", "2024-02-30T00:00:00Z"],
)
def test_genre_average_rejects_bad_timestamps(conn, as_of):
    target = add_film(conn, "Target", "2024-06-15")

    with pytest.raises(ValueError):
        genre_average(conn, target, as_of)
