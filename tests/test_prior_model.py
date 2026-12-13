"""Tests for the Kaggle-trained LightGBM prior model."""

from contextlib import closing
from datetime import date, timedelta

import pytest

from rt_forecast.db.db import get_connection, init_db
from rt_forecast.models.prior_model import (
    kaggle_examples,
    transfer_dev_report,
    walk_forward_report,
)
from rt_forecast.splits import kaggle_settlement_at, walk_forward_kaggle_folds

NOW = "2026-12-10T00:00:00Z"


@pytest.fixture
def conn(tmp_path):
    with closing(get_connection(init_db(tmp_path / "rt.db"))) as conn:
        yield conn


def add_film(conn, title, release_date, index, director_id, writer_id):
    film_id = conn.execute(
        """
        INSERT INTO films (title, release_year, release_date, runtime_min, mpaa_rating,
                           distributor, kaggle_id, created_at)
        VALUES (?, ?, ?, 100, 'PG-13', 'Example Distribution', ?, ?)
        """,
        (title, int(release_date[:4]), release_date, f"m/test-{index}", NOW),
    ).lastrowid
    conn.execute(
        "INSERT INTO film_people (film_id, person_id, role) VALUES (?, ?, 'director')",
        (film_id, director_id),
    )
    conn.execute(
        "INSERT INTO film_people (film_id, person_id, role) VALUES (?, ?, 'writer')",
        (film_id, writer_id),
    )
    conn.execute("INSERT INTO film_genres (film_id, genre) VALUES (?, 'Drama')", (film_id,))
    return film_id


def add_reviews(conn, film_id, fresh_labels, published_date):
    for index, fresh in enumerate(fresh_labels):
        conn.execute(
            """
            INSERT INTO reviews (film_id, critic_name, outlet, rt_label, source,
                                 published_date, first_seen_at)
            VALUES (?, ?, 'Outlet', ?, 'kaggle', ?, ?)
            """,
            (
                film_id,
                f"Critic {index} {published_date}",
                "fresh" if fresh else "rotten",
                published_date,
                NOW,
            ),
        )


def add_kxrt_film(conn, title, release_date):
    return conn.execute(
        """
        INSERT INTO films (title, release_year, release_date, runtime_min, mpaa_rating,
                           distributor, created_at)
        VALUES (?, ?, ?, 100, 'PG-13', 'Example Distribution', ?)
        """,
        (title, int(release_date[:4]), release_date, NOW),
    ).lastrowid


def add_kxrt_market(conn, event, ticker, film_id, settles_at, score, threshold, price_at=None):
    conn.execute(
        """
        INSERT INTO markets (
            ticker, event_ticker, series_ticker, film_id, threshold, strike_type,
            close_at, settles_at, result, settlement_value, settled_at, first_seen_at,
            updated_at
        )
        VALUES (?, ?, 'KXRT', ?, ?, 'greater', ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ticker,
            event,
            film_id,
            threshold,
            settles_at,
            settles_at,
            "yes" if score > threshold else "no",
            score,
            settles_at,
            NOW,
            NOW,
        ),
    )
    if price_at is not None:
        conn.execute(
            """
            INSERT INTO price_snapshots (ticker, ts, yes_bid, yes_ask, source)
            VALUES (?, ?, 0.4, 0.5, 'candlestick')
            """,
            (ticker, price_at),
        )


def test_kaggle_settlement_proxy_uses_next_monday_at_ten_et():
    assert kaggle_settlement_at("2020-01-03") == "2020-01-06T15:00:00Z"
    assert kaggle_settlement_at("2020-03-06") == "2020-03-09T14:00:00Z"
    assert kaggle_settlement_at("2020-01-06") == "2020-01-13T15:00:00Z"
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        kaggle_settlement_at("2020-1-3")


def test_history_uses_only_earlier_settlements_and_excludes_settlement_day(conn):
    people = [
        conn.execute(
            "INSERT INTO people (name, created_at) VALUES (?, ?)",
            (f"Person {index}", NOW),
        ).lastrowid
        for index in range(2)
    ]
    first = add_film(conn, "First", "2020-01-03", 1, *people)
    same_settlement = add_film(conn, "Same settlement", "2020-01-03", 2, *people)
    later = add_film(conn, "Later", "2020-01-10", 3, *people)
    add_reviews(conn, first, [True, False], "2020-01-04")
    add_reviews(conn, first, [True], "2020-01-06")
    add_reviews(conn, same_settlement, [True], "2020-01-04")
    add_reviews(conn, later, [False], "2020-01-11")

    examples = {sample.film_id: sample for sample in kaggle_examples(conn)}

    assert examples[first].n_final == 2
    assert examples[first].p == 0.5
    assert examples[same_settlement].feature_values["director_count"] == 0
    assert examples[same_settlement].feature_values["genre_count"] == 0
    assert examples[later].feature_values["director_count"] == 2
    assert examples[later].feature_values["director_mean_p"] == pytest.approx(0.75)
    assert examples[later].feature_values["director_mean_n"] == pytest.approx(1.5)
    assert examples[later].feature_values["writer_count"] == 2
    assert examples[later].feature_values["genre_count"] == 2

    folds = walk_forward_kaggle_folds(conn, n_folds=1, min_train=1)
    assert folds[0].train == [str(first), str(same_settlement)]
    assert folds[0].validate == [str(later)]


def test_walk_forward_report_fits_models_and_returns_feature_importance(conn):
    people = [
        conn.execute(
            "INSERT INTO people (name, created_at) VALUES (?, ?)",
            (f"Person {index}", NOW),
        ).lastrowid
        for index in range(2)
    ]
    release = date(2019, 1, 4)
    for index in range(32):
        release_day = release + timedelta(weeks=index)
        film_id = add_film(
            conn,
            f"Film {index}",
            release_day.isoformat(),
            index + 10,
            *people,
        )
        published = (release_day + timedelta(days=1)).isoformat()
        add_reviews(conn, film_id, [index % 2 == 0, index % 3 == 0], published)

    report = walk_forward_report(conn, n_folds=4, min_train=20, n_estimators=5)

    assert report.n_examples == 32
    assert len(report.folds) == 4
    assert {row.method for row in report.scores} == {
        "LightGBM",
        "metadata",
        "metadata+genre",
        "metadata+people",
        "global",
        "director",
        "writer",
        "genre",
    }
    for fold_number in range(1, 5):
        fold_scores = {row.method: row.score for row in report.scores if row.fold == fold_number}
        full_n = fold_scores["LightGBM"].n_films
        assert all(
            fold_scores[method].n_films == full_n
            for method in ("metadata", "metadata+genre", "metadata+people")
        )
    assert all(0 <= row.score.p_weighted_mse <= 1 for row in report.scores)
    assert all(row.score.n_mae >= 0 for row in report.scores)
    assert report.p_importance
    assert report.n_importance


def test_transfer_report_uses_dev_only_and_does_not_read_dev_scores(conn):
    kaggle_people = [
        conn.execute(
            "INSERT INTO people (name, created_at) VALUES (?, ?)",
            (f"Kaggle person {index}", NOW),
        ).lastrowid
        for index in range(2)
    ]
    release = date(2019, 1, 4)
    for index in range(32):
        release_day = release + timedelta(weeks=index)
        film_id = add_film(
            conn,
            f"Kaggle film {index}",
            release_day.isoformat(),
            index + 100,
            *kaggle_people,
        )
        add_reviews(
            conn,
            film_id,
            [index % 2 == 0, index % 3 == 0],
            (release_day + timedelta(days=1)).isoformat(),
        )

    scores = [30, 45, 55, 65, 75, 90]
    train_settlements = [
        "2026-05-04T14:00:00Z",
        "2026-05-11T14:00:00Z",
        "2026-05-18T14:00:00Z",
        "2026-05-25T14:00:00Z",
        "2026-06-01T14:00:00Z",
        "2026-06-08T14:00:00Z",
    ]
    for index, (score, settles_at) in enumerate(zip(scores, train_settlements, strict=True)):
        film_id = add_kxrt_film(conn, f"Train film {index}", f"2026-0{index + 1}-01")
        add_kxrt_market(
            conn,
            f"KXRT-TRAIN-{index}",
            f"KXRT-TRAIN-{index}",
            film_id,
            settles_at,
            score,
            50,
        )

    dev_film = add_kxrt_film(conn, "Dev film", "2026-07-01")
    conn.execute("INSERT INTO film_genres (film_id, genre) VALUES (?, 'Drama')", (dev_film,))
    for threshold in (50, 80):
        ticker = f"KXRT-DEV-{threshold}"
        add_kxrt_market(
            conn,
            "KXRT-DEV",
            ticker,
            dev_film,
            "2026-08-24T14:00:00Z",
            70,
            threshold,
            "2026-08-15T14:00:00Z",
        )

    test_film = add_kxrt_film(conn, "Test film", "2026-09-01")
    add_kxrt_market(
        conn,
        "KXRT-TEST",
        "KXRT-TEST",
        test_film,
        "2026-10-19T14:00:00Z",
        90,
        50,
    )

    report = transfer_dev_report(conn, n_estimators=5, n_sims=100)

    assert report.n_kaggle_examples == 32
    assert report.n_dev_films == 1
    assert all(result.comparison is not None for result in report.results)
    assert all(result.comparison.n_films == 1 for result in report.results)
    assert all(result.comparison.n_markets == 2 for result in report.results)
    assert all(
        result.n_missing_prices == result.n_unlinked_markets == 0 for result in report.results
    )
    assert all(
        forecast.event == "KXRT-DEV" for result in report.results for forecast in result.forecasts
    )
    original_predictions = [
        forecast.feature_p for result in report.results for forecast in result.forecasts
    ]

    conn.execute("UPDATE markets SET settlement_value = 10 WHERE event_ticker = 'KXRT-DEV'")
    changed_scores_report = transfer_dev_report(conn, n_estimators=5, n_sims=100)
    changed_predictions = [
        forecast.feature_p
        for result in changed_scores_report.results
        for forecast in result.forecasts
    ]

    assert changed_predictions == original_predictions
