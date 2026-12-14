"""Tests for director, writer, and genre prior forecasts on dev markets."""

from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from rt_forecast.db.db import get_connection, init_db, to_utc_iso
from rt_forecast.models.director_genre_baseline import compare, feature_forecasts
from rt_forecast.models.market_baseline import market_forecasts
from rt_forecast.splits import events_in

NOW = "2026-11-29T00:00:00Z"
SETTLES = "2026-08-24T14:00:00Z"


@pytest.fixture
def conn(tmp_path):
    with closing(get_connection(init_db(tmp_path / "rt.db"))) as conn:
        conn.execute(
            "INSERT INTO raw_fetches (source, url, fetched_at, status_code, file_path, sha256, "
            "byte_size) VALUES ('kalshi', 'test', ?, 200, 'test.json.gz', 'x', 0)",
            (NOW,),
        )
        people = [
            conn.execute(
                "INSERT INTO people (name, created_at) VALUES (?, ?)",
                (f"Person {i}", NOW),
            ).lastrowid
            for i in range(3)
        ]
        train_films = [
            ("Train 1", "2026-01-01", "2026-05-04T14:00:00Z", 30, people[0], "Drama"),
            ("Train 2", "2026-02-01", "2026-05-11T14:00:00Z", 40, people[0], "Drama"),
            ("Train 3", "2026-03-01", "2026-05-18T14:00:00Z", 50, people[0], "Drama"),
            ("Train 4", "2026-04-01", "2026-05-25T14:00:00Z", 60, people[1], "Comedy"),
            ("Train 5", "2026-05-01", "2026-06-01T14:00:00Z", 70, people[1], "Comedy"),
            ("Train 6", "2026-06-01", "2026-06-08T14:00:00Z", 90, people[1], "Comedy"),
            ("Later release", "2026-07-20", "2026-07-27T14:00:00Z", 100, people[0], "Drama"),
        ]
        for i, (title, release, settles, score, person_id, genre) in enumerate(train_films):
            film_id = add_film(conn, title, release)
            add_credit(conn, film_id, person_id)
            add_credit(conn, film_id, people[2], "writer")
            add_genre(conn, film_id, genre)
            add_market(conn, f"KXRT-TR{i}", film_id, settles, score, [50])

        late_film = add_film(conn, "Late settlement", "2026-01-15")
        add_credit(conn, late_film, people[0])
        add_credit(conn, late_film, people[2], "writer")
        add_genre(conn, late_film, "Drama")
        add_market(
            conn,
            "KXRT-LATE",
            late_film,
            "2026-07-13T14:00:00Z",
            100,
            [50],
            settled_at="2026-08-23T15:00:00Z",
        )

        target = add_film(conn, "Target", "2026-07-01")
        add_credit(conn, target, people[0])
        add_credit(conn, target, people[2], "writer")
        add_genre(conn, target, "Comedy")
        add_market(conn, "KXRT-DEV", target, SETTLES, 60, [40, 70])
        add_market(conn, "KXRT-MISSING", None, SETTLES, 60, [60])
        yield conn


def add_film(conn, title, release_date):
    return conn.execute(
        "INSERT INTO films (title, release_date, created_at) VALUES (?, ?, ?)",
        (title, release_date, NOW),
    ).lastrowid


def add_credit(conn, film_id, person_id, role="director"):
    conn.execute(
        "INSERT INTO film_people (film_id, person_id, role) VALUES (?, ?, ?)",
        (film_id, person_id, role),
    )


def add_genre(conn, film_id, genre):
    conn.execute("INSERT INTO film_genres (film_id, genre) VALUES (?, ?)", (film_id, genre))


def add_market(
    conn,
    ticker,
    film_id,
    settles_at,
    score,
    thresholds,
    price=0.5,
    settled_at=None,
):
    event = ticker
    for threshold in thresholds:
        market_ticker = ticker if len(thresholds) == 1 else f"{ticker}-{threshold}"
        conn.execute(
            """
            INSERT INTO markets (
                ticker, event_ticker, series_ticker, film_id, threshold, strike_type,
                close_at, settles_at, result, settlement_value, settled_at,
                first_seen_at, updated_at
            )
            VALUES (?, ?, 'KXRT', ?, ?, 'greater', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                market_ticker,
                event,
                film_id,
                threshold,
                settles_at,
                settles_at,
                "yes" if score > threshold else "no",
                score,
                settled_at or settles_at,
                NOW,
                NOW,
            ),
        )
        candle_at = to_utc_iso(
            datetime.strptime(settles_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
            - timedelta(days=8)
        )
        conn.execute(
            """
            INSERT INTO price_snapshots (ticker, ts, yes_bid, yes_ask, source, raw_fetch_id)
            VALUES (?, ?, ?, ?, 'candlestick', 1)
            """,
            (market_ticker, candle_at, price - 0.02, price + 0.02),
        )


@pytest.mark.parametrize("feature", ["director", "writer", "genre"])
def test_feature_baselines_only_score_markets_with_an_eligible_average(conn, feature):
    forecasts, missing, skipped = feature_forecasts(conn, feature, 24, n_sims=2_000, seed=3)
    market, market_missing = market_forecasts(conn, events_in(conn, "dev"), 24)

    assert missing == market_missing == 0
    assert skipped == ["KXRT-MISSING"]
    assert {f.ticker for f in forecasts} == {f.ticker for f in market if f.event == "KXRT-DEV"}
    assert all(0 <= f.feature_p <= 1 and 0 <= f.prior_p <= 1 for f in forecasts)
    assert all(f.market_p == next(m.p for m in market if m.ticker == f.ticker) for f in forecasts)

    scores = compare(forecasts)
    assert scores.n_markets == 2
    assert scores.n_films == 1
    assert scores.brier_diff_market_ci[0] <= scores.brier_diff_market_ci[1]
    assert scores.brier_diff_prior_ci[0] <= scores.brier_diff_prior_ci[1]


def test_feature_baselines_reject_empty_comparisons():
    with pytest.raises(ValueError, match="no feature forecasts"):
        compare([])
