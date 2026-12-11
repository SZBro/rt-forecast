"""Tests for the Kaggle-trained LightGBM prior model."""

from contextlib import closing
from datetime import date, timedelta

import pytest

from rt_forecast.db.db import get_connection, init_db
from rt_forecast.models.prior_model import kaggle_examples, walk_forward_report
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
    assert {row.method for row in report.scores} == {"LightGBM", "global", "director", "genre"}
    assert all(0 <= row.score.p_weighted_mse <= 1 for row in report.scores)
    assert all(row.score.n_mae >= 0 for row in report.scores)
    assert report.p_importance
    assert report.n_importance
