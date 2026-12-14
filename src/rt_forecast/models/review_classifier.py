"""TF-IDF + logistic regression baseline for Fresh/Rotten review labels."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from rt_forecast.collectors.kaggle import normalize_date, normalize_label
from rt_forecast.evaluation import CalibrationBin, brier_score, calibration_table, log_loss

MODEL_VERSION = "tfidf-logreg-v1"
DEV_START = "2016-01-01"
DEFAULT_OUTPUT = Path("data/models/review_classifier.joblib")


@dataclass
class ReviewExamples:
    texts: list[str] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    films: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class KaggleReviewData:
    train: ReviewExamples
    dev: ReviewExamples
    skipped_missing_text: int
    skipped_invalid_label: int
    skipped_missing_release_date: int
    skipped_missing_review_date: int
    skipped_cross_cutoff_review_date: int


@dataclass(frozen=True)
class ClassifierMetrics:
    n_reviews: int
    n_films: int
    accuracy: float
    brier: float
    log_loss: float


def load_kaggle_reviews(
    movies_csv: Path, reviews_csv: Path, dev_start: str = DEV_START
) -> KaggleReviewData:
    """Split by film release date and review date; never split a film across cohorts."""
    if normalize_date(dev_start) != dev_start:
        raise ValueError(f"dev_start must be an ISO date, got {dev_start!r}")

    release_dates: dict[str, str] = {}
    with movies_csv.open("r", encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if not {"rotten_tomatoes_link", "original_release_date"} <= set(reader.fieldnames or ()):
            raise ValueError(
                "movies CSV must contain rotten_tomatoes_link and original_release_date"
            )
        for row in reader:
            slug = (row.get("rotten_tomatoes_link") or "").strip()
            release_date = normalize_date(row.get("original_release_date"))
            if slug and release_date:
                previous = release_dates.get(slug)
                if previous is not None and previous != release_date:
                    raise ValueError(f"conflicting release dates for Kaggle film {slug!r}")
                release_dates[slug] = release_date

    train = ReviewExamples()
    dev = ReviewExamples()
    skipped_missing_text = 0
    skipped_invalid_label = 0
    skipped_missing_release_date = 0
    skipped_missing_review_date = 0
    skipped_cross_cutoff_review_date = 0
    with reviews_csv.open("r", encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        required = {"rotten_tomatoes_link", "review_type", "review_content", "review_date"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"reviews CSV must contain {', '.join(sorted(required))}")
        for row in reader:
            text = (row.get("review_content") or "").strip()
            if not text:
                skipped_missing_text += 1
                continue
            label = normalize_label(row.get("review_type"))
            if label is None:
                skipped_invalid_label += 1
                continue
            slug = (row.get("rotten_tomatoes_link") or "").strip()
            release_date = release_dates.get(slug)
            if release_date is None:
                skipped_missing_release_date += 1
                continue
            review_date = normalize_date(row.get("review_date"))
            if review_date is None:
                skipped_missing_review_date += 1
                continue

            is_train_film = release_date < dev_start
            is_train_review = review_date < dev_start
            if is_train_film != is_train_review:
                skipped_cross_cutoff_review_date += 1
                continue
            cohort = train if is_train_film else dev
            cohort.texts.append(text)
            cohort.labels.append(int(label == "fresh"))
            cohort.films.add(slug)

    if not train.texts or not dev.texts:
        raise ValueError(
            "both chronological train and dev cohorts must contain labeled review text"
        )
    if len(train.films & dev.films):
        raise ValueError("a film appears in both chronological cohorts")
    return KaggleReviewData(
        train,
        dev,
        skipped_missing_text,
        skipped_invalid_label,
        skipped_missing_release_date,
        skipped_missing_review_date,
        skipped_cross_cutoff_review_date,
    )


@dataclass
class ReviewClassifier:
    pipeline: Pipeline

    @classmethod
    def fit(cls, texts: Sequence[str], labels: Sequence[int]) -> ReviewClassifier:
        """Fit a unigram/bigram TF-IDF logistic regression model."""
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must be non-empty sequences of equal length")
        if set(labels) != {0, 1}:
            raise ValueError("training labels must contain both Rotten (0) and Fresh (1)")
        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=100_000,
                        stop_words="english",
                        sublinear_tf=True,
                    ),
                ),
                ("logistic_regression", LogisticRegression(max_iter=1000, solver="liblinear")),
            ]
        )
        pipeline.fit(texts, labels)
        return cls(pipeline)

    def predict_fresh_probability(self, text: str) -> float:
        """Return the model's probability that one non-empty review is Fresh."""
        return self.predict_fresh_probabilities([text])[0]

    def predict_fresh_probabilities(self, texts: Sequence[str]) -> list[float]:
        """Return Fresh probabilities for a batch of non-empty review texts."""
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("review texts must be a non-empty sequence of non-blank strings")
        probabilities = self.pipeline.predict_proba(texts)
        classes = self.pipeline.named_steps["logistic_regression"].classes_
        fresh_index = list(classes).index(1)
        return [float(probability) for probability in probabilities[:, fresh_index]]

    def predict_label(self, text: str) -> tuple[str, float]:
        """Return (Fresh/Rotten label, Fresh probability) using a 0.5 threshold."""
        probability = self.predict_fresh_probability(text)
        label = "fresh" if probability >= 0.5 else "rotten"
        return label, probability

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path) -> ReviewClassifier:
        """Load a model artifact previously written by this module."""
        classifier = joblib.load(path)
        if not isinstance(classifier, ReviewClassifier):
            raise TypeError(f"model artifact at {path} is not a ReviewClassifier")
        return classifier


def evaluate_classifier(
    classifier: ReviewClassifier, examples: ReviewExamples
) -> tuple[ClassifierMetrics, list[CalibrationBin]]:
    """Evaluate accuracy, probability scores, and calibration on held-out films."""
    probabilities = classifier.predict_fresh_probabilities(examples.texts)
    predictions = [int(probability >= 0.5) for probability in probabilities]
    metrics = ClassifierMetrics(
        n_reviews=len(examples.labels),
        n_films=len(examples.films),
        accuracy=sum(
            prediction == label
            for prediction, label in zip(predictions, examples.labels, strict=True)
        )
        / len(examples.labels),
        brier=brier_score(probabilities, examples.labels),
        log_loss=log_loss(probabilities, examples.labels),
    )
    return metrics, calibration_table(probabilities, examples.labels)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the chronological Kaggle Fresh/Rotten baseline."
    )
    parser.add_argument(
        "--movies",
        type=Path,
        default=Path("data/kaggle-rotten-tomatoes/rotten_tomatoes_movies.csv"),
    )
    parser.add_argument(
        "--reviews",
        type=Path,
        default=Path("data/kaggle-rotten-tomatoes/rotten_tomatoes_critic_reviews.csv"),
    )
    parser.add_argument(
        "--dev-start", default=DEV_START, help=f"first dev release date (default: {DEV_START})"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bins", type=int, default=10, help="calibration bins (default 10)")
    args = parser.parse_args(argv)
    if args.bins < 1:
        parser.error("--bins must be at least 1")

    data = load_kaggle_reviews(args.movies, args.reviews, args.dev_start)
    classifier = ReviewClassifier.fit(data.train.texts, data.train.labels)
    metrics, bins = evaluate_classifier(classifier, data.dev)
    print(f"Review classifier: {MODEL_VERSION} (TF-IDF + logistic regression)")
    print(f"Historical Kaggle split cutoff: {args.dev_start}")
    print("Train: films released and reviews published before cutoff; dev: both on/after cutoff.")
    print(
        f"Train: {len(data.train.texts):,} reviews / {len(data.train.films):,} films; "
        f"dev: {metrics.n_reviews:,} reviews / {metrics.n_films:,} films"
    )
    print(
        f"Dev accuracy: {metrics.accuracy:.3f}; Brier: {metrics.brier:.3f}; "
        f"log loss: {metrics.log_loss:.3f}"
    )
    print("Dev calibration (Fresh probability):")
    print("probability bin  reviews  mean probability  observed Fresh")
    for bin_stats in bins:
        print(
            f"{bin_stats.lo:.1f} - {bin_stats.hi:.1f}  {bin_stats.n:7,d}  "
            f"{bin_stats.mean_forecast:16.3f}  {bin_stats.frac_yes:14.3f}"
        )
    print(
        "Skipped: "
        f"{data.skipped_missing_text:,} blank texts, "
        f"{data.skipped_invalid_label:,} invalid labels, "
        f"{data.skipped_missing_release_date:,} reviews without a dated film, "
        f"{data.skipped_missing_review_date:,} reviews without a publication date, "
        f"{data.skipped_cross_cutoff_review_date:,} cross-cutoff review dates."
    )
    print(f"Saved train-only model to {classifier.save(args.output)}")


if __name__ == "__main__":
    main()
