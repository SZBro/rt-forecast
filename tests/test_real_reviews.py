import csv

import pytest

from rt_forecast.models.real_reviews import (
    DriftCorrection,
    DriftEstimate,
    FilmTimeline,
    _points_for_film,
    fit_drift_correction,
    load_replay_dataset,
)
from rt_forecast.models.updater import Prior


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def movie(slug, title, release, score, total, fresh, rotten):
    return {
        "rotten_tomatoes_link": slug,
        "movie_title": title,
        "original_release_date": release,
        "tomatometer_rating": str(score),
        "tomatometer_count": str(total),
        "tomatometer_fresh_critics_count": str(fresh),
        "tomatometer_rotten_critics_count": str(rotten),
    }


def review(slug, critic, label, day, outlet="Outlet"):
    return {
        "rotten_tomatoes_link": slug,
        "critic_name": critic,
        "publisher_name": outlet,
        "review_type": label,
        "review_date": day,
    }


def test_replay_loader_splits_and_requires_complete_rounded_timelines(tmp_path):
    movies = tmp_path / "movies.csv"
    reviews = tmp_path / "reviews.csv"
    write_csv(
        movies,
        [
            "rotten_tomatoes_link",
            "movie_title",
            "original_release_date",
            "tomatometer_rating",
            "tomatometer_count",
            "tomatometer_fresh_critics_count",
            "tomatometer_rotten_critics_count",
        ],
        [
            movie("old", "Old Film", "2015-12-01", 67, 3, 2, 1),
            movie("new", "New Film", "2016-01-01", 100, 2, 2, 0),
            movie("missing", "Missing Review", "2017-01-01", 67, 3, 2, 1),
            movie("bad-rounding", "Wrong Score", "2018-01-01", 66, 3, 2, 1),
        ],
    )
    write_csv(
        reviews,
        ["rotten_tomatoes_link", "critic_name", "publisher_name", "review_type", "review_date"],
        [
            review("old", "Critic 1", "Fresh", "2015-12-02"),
            review("old", "Critic 2", "Rotten", "2015-12-03"),
            review("old", "Critic 3", "Fresh", "2015-12-04"),
            review("new", "Critic 4", "Fresh", "2016-01-02"),
            review("new", "Critic 5", "Fresh", "2016-01-03"),
            review("missing", "Critic 6", "Fresh", "2017-01-02"),
            review("missing", "Critic 7", "Rotten", "2017-01-03"),
            review("bad-rounding", "Critic 8", "Fresh", "2018-01-02"),
            review("bad-rounding", "Critic 9", "Fresh", "2018-01-03"),
            review("bad-rounding", "Critic 10", "Rotten", "2018-01-04"),
        ],
    )

    data = load_replay_dataset(movies, reviews)

    assert [film.slug for film in data.train] == ["old"]
    assert [film.slug for film in data.test] == ["new"]
    assert data.train[0].final_score == 67  # nearest, half-up
    assert data.excluded_unmatched_timeline == 1
    assert data.excluded_rounding_mismatch == 1


def test_drift_correction_shifts_later_reviews_without_changing_strength():
    train = tuple(
        FilmTimeline(
            slug=str(i),
            title=f"Film {i}",
            release_date="2015-01-01",
            final_score=50,
            final_fresh=5,
            final_count=10,
            reviews=tuple((f"2015-01-{day:02d}", day <= 8) for day in range(1, 11)),
        )
        for i in range(25)
    )
    prior = Prior(0.6, 10, 10, 0, "2016-01-01T00:00:00Z")
    drift = fit_drift_correction(train, prior, min_films=5)

    assert [estimate.n_so_far for estimate in drift.estimates] == [1, 5]
    assert drift.estimates[0].mean_offset < 0
    assert drift(6, 4, 0, prior.as_of) == (6, 4)
    shifted = drift(6, 4, 1, prior.as_of)
    assert sum(shifted) == pytest.approx(10)
    assert shifted[0] / sum(shifted) < 0.6


def test_drift_correction_interpolates_between_trained_checkpoints():
    drift = DriftCorrection(
        (
            DriftEstimate(5, -0.1, 0.8, 0.6, 100),
            DriftEstimate(15, 0.1, 0.5, 0.6, 100),
        )
    )

    alpha, beta = drift(5, 5, 10, "2016-01-02T23:59:59Z")

    assert alpha / (alpha + beta) == pytest.approx(0.5)


def test_replay_points_only_include_reviews_available_by_their_date():
    film = FilmTimeline(
        slug="film",
        title="Film",
        release_date="2016-01-01",
        final_score=60,
        final_fresh=6,
        final_count=10,
        reviews=(
            ("2015-12-30", True),
            ("2016-01-01", True),
            ("2016-01-01", False),
            ("2016-01-02", True),
            ("2016-01-03", False),
            ("2016-01-04", True),
            ("2016-01-05", True),
            ("2016-01-06", False),
            ("2016-01-07", True),
            ("2016-01-08", False),
        ),
    )

    points = _points_for_film(film, (1, 5), "2016-01-01")

    assert len(points) == 1
    count, as_of, counts = points[0]
    assert count == counts.total == 5
    assert counts.fresh == 3
    assert as_of == "2016-01-03T23:59:59Z"
