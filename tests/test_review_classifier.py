import csv

import pytest

from rt_forecast.models.review_classifier import (
    ReviewClassifier,
    load_kaggle_reviews,
)


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_kaggle_reviews_are_split_by_film_and_review_date(tmp_path):
    movies = tmp_path / "movies.csv"
    reviews = tmp_path / "reviews.csv"
    write_csv(
        movies,
        ["rotten_tomatoes_link", "original_release_date"],
        [
            {"rotten_tomatoes_link": "m/old", "original_release_date": "2015-12-31"},
            {"rotten_tomatoes_link": "m/new", "original_release_date": "2016-01-01"},
        ],
    )
    write_csv(
        reviews,
        ["rotten_tomatoes_link", "review_type", "review_content", "review_date"],
        [
            {
                "rotten_tomatoes_link": "m/old",
                "review_type": "Fresh",
                "review_content": "A delight",
                "review_date": "2015-12-30",
            },
            {
                "rotten_tomatoes_link": "m/old",
                "review_type": "Rotten",
                "review_content": "A letdown",
                "review_date": "2016-01-02",
            },
            {
                "rotten_tomatoes_link": "m/new",
                "review_type": "Fresh",
                "review_content": "A triumph",
                "review_date": "2015-12-30",
            },
            {
                "rotten_tomatoes_link": "m/new",
                "review_type": "Rotten",
                "review_content": "A failure",
                "review_date": "2016-01-02",
            },
        ],
    )

    data = load_kaggle_reviews(movies, reviews)

    assert data.train.films == {"m/old"}
    assert data.dev.films == {"m/new"}
    assert len(data.train.texts) == len(data.dev.texts) == 1
    assert data.train.labels == [1]
    assert data.dev.labels == [0]
    assert data.skipped_cross_cutoff_review_date == 2


def test_classifier_predicts_fresh_probability_and_round_trips(tmp_path):
    texts = [
        "wonderful delightful film",
        "wonderful charming story",
        "delightful excellent movie",
        "awful boring film",
        "boring dreadful story",
        "awful terrible movie",
    ]
    labels = [1, 1, 1, 0, 0, 0]
    classifier = ReviewClassifier.fit(texts, labels)
    review = "wonderful delightful story"
    probability = classifier.predict_fresh_probability(review)

    assert 0 <= probability <= 1
    assert classifier.predict_label(review) == ("fresh", probability)

    path = classifier.save(tmp_path / "review-classifier.joblib")
    loaded = ReviewClassifier.load(path)
    assert loaded.predict_fresh_probability(review) == probability


def test_classifier_rejects_blank_review_text(tmp_path):
    classifier = ReviewClassifier.fit(
        ["good wonderful film", "good delightful story", "bad awful film", "bad terrible story"],
        [1, 1, 0, 0],
    )

    with pytest.raises(ValueError, match="non-blank"):
        classifier.predict_fresh_probability(" ")
