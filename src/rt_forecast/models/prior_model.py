"""Kaggle-trained LightGBM priors for review Fresh rate and count at settlement."""

from __future__ import annotations

import argparse
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from rt_forecast.db.db import default_db_path, get_connection, load_settings
from rt_forecast.splits import Fold, kaggle_settlement_at, walk_forward_kaggle_folds

_NUMERIC_FEATURES = (
    "release_year",
    "release_month",
    "runtime_min",
    "director_mean_p",
    "director_mean_n",
    "director_count",
    "writer_mean_p",
    "writer_mean_n",
    "writer_count",
    "genre_mean_p",
    "genre_mean_n",
    "genre_count",
)
_CATEGORICAL_FEATURES = ("mpaa_rating", "distributor")


@dataclass(frozen=True)
class FilmExample:
    film_id: int
    settled_at: str
    fresh_count: int
    n_final: int
    genres: tuple[str, ...]
    feature_values: dict[str, float | int | str | None]

    @property
    def p(self) -> float:
        return self.fresh_count / self.n_final


@dataclass(frozen=True)
class Score:
    n_films: int
    p_weighted_mse: float
    p_weighted_mae: float
    n_mae: float
    n_rmse: float


@dataclass(frozen=True)
class FoldScore:
    fold: int
    method: str
    score: Score


@dataclass(frozen=True)
class ModelReport:
    n_kaggle_films: int
    n_dated_films: int
    n_examples: int
    history_coverage: dict[str, int]
    folds: list[Fold]
    scores: list[FoldScore]
    p_importance: list[tuple[str, float]]
    n_importance: list[tuple[str, float]]


def kaggle_examples(conn: sqlite3.Connection) -> list[FilmExample]:
    """Build settled-review targets and point-in-time Kaggle feature histories.

    The Kaggle export has no wide-release date. Its original release date is
    used as a settlement proxy, and date-only reviews on settlement day are
    excluded because their availability before 10:00 ET is unknown.
    """
    weekday = "CAST(strftime('%w', f.release_date) AS INTEGER)"
    days_until_monday = f"CASE WHEN {weekday} = 1 THEN 7 ELSE (8 - {weekday}) % 7 END"
    settlement_date = f"date(f.release_date, printf('+%d days', {days_until_monday}))"
    rows = conn.execute(
        f"""
        SELECT f.film_id, f.release_date, f.release_year, f.runtime_min,
               f.mpaa_rating, f.distributor,
               COUNT(r.review_id) AS n_final,
               SUM(CASE WHEN r.rt_label = 'fresh' THEN 1 ELSE 0 END) AS fresh_count
        FROM films AS f
        JOIN reviews AS r
          ON r.film_id = f.film_id
         AND r.source = 'kaggle'
         AND r.rt_label IN ('fresh', 'rotten')
         AND r.published_date < {settlement_date}
        WHERE f.kaggle_id IS NOT NULL
          AND f.release_date IS NOT NULL
        GROUP BY f.film_id
        ORDER BY f.release_date, f.film_id
        """
    ).fetchall()
    if not rows:
        raise ValueError(
            "no labeled Kaggle reviews fall before the release-date settlement proxy; "
            "re-import the Kaggle dataset or check release_date values"
        )

    samples = []
    for row in rows:
        film_id, release_date, release_year, runtime, rating, distributor, n_final, fresh = row
        samples.append(
            FilmExample(
                film_id=film_id,
                settled_at=kaggle_settlement_at(release_date),
                fresh_count=fresh,
                n_final=n_final,
                genres=(),
                feature_values={
                    "release_year": release_year or int(release_date[:4]),
                    "release_month": int(release_date[5:7]),
                    "runtime_min": runtime,
                    "mpaa_rating": rating,
                    "distributor": distributor,
                },
            )
        )

    eligible = {sample.film_id for sample in samples}
    genres: dict[int, set[str]] = defaultdict(set)
    for film_id, genre in conn.execute(
        "SELECT film_id, genre FROM film_genres ORDER BY film_id, genre"
    ):
        if film_id in eligible:
            genres[film_id].add(genre)

    credits: dict[tuple[str, int], set[int]] = defaultdict(set)
    for film_id, person_id, role in conn.execute(
        """
        SELECT fp.film_id, fp.person_id, fp.role
        FROM film_people AS fp
        WHERE fp.role IN ('director', 'writer')
        ORDER BY fp.film_id, fp.person_id
        """
    ):
        if film_id in eligible:
            credits[(role, film_id)].add(person_id)

    samples = [replace(sample, genres=tuple(sorted(genres[sample.film_id]))) for sample in samples]
    return _add_prior_history(samples, credits)


def _add_prior_history(
    samples: list[FilmExample], credits: dict[tuple[str, int], set[int]]
) -> list[FilmExample]:
    """Add prior-film means without allowing same-settlement films into history."""
    by_person: dict[str, dict[int, dict[int, tuple[float, int]]]] = {
        role: defaultdict(dict) for role in ("director", "writer")
    }
    by_genre: dict[str, dict[int, tuple[float, int]]] = defaultdict(dict)
    completed: dict[int, tuple[float, int]] = {}
    enriched: list[FilmExample] = []

    start = 0
    while start < len(samples):
        end = start + 1
        while end < len(samples) and samples[end].settled_at == samples[start].settled_at:
            end += 1
        same_settlement = samples[start:end]

        for sample in same_settlement:
            values = dict(sample.feature_values)
            for role in ("director", "writer"):
                people = credits.get((role, sample.film_id), set())
                history_ids = {film_id for person in people for film_id in by_person[role][person]}
                values.update(_history_features(role, history_ids, completed))

            genre_history = {film_id for genre in sample.genres for film_id in by_genre[genre]}
            values.update(_history_features("genre", genre_history, completed))
            enriched.append(replace(sample, feature_values=values))

        for sample in same_settlement:
            target = (sample.p, sample.n_final)
            completed[sample.film_id] = target
            for role in ("director", "writer"):
                for person in credits.get((role, sample.film_id), set()):
                    by_person[role][person][sample.film_id] = target
            for genre in sample.genres:
                by_genre[genre][sample.film_id] = target
        start = end

    return enriched


def _history_features(
    name: str, film_ids: set[int], completed: dict[int, tuple[float, int]]
) -> dict[str, float | int | None]:
    prior = [completed[film_id] for film_id in sorted(film_ids)]
    return {
        f"{name}_mean_p": mean(p for p, _ in prior) if prior else None,
        f"{name}_mean_n": mean(n for _, n in prior) if prior else None,
        f"{name}_count": len(prior),
    }


def walk_forward_report(
    conn: sqlite3.Connection,
    n_folds: int = 4,
    min_train: int = 1000,
    *,
    n_estimators: int = 100,
) -> ModelReport:
    """Fit fresh-rate and log-count models in each chronological Kaggle fold."""
    examples = kaggle_examples(conn)
    folds = walk_forward_kaggle_folds(conn, n_folds=n_folds, min_train=min_train)
    by_id = {str(example.film_id): example for example in examples}
    missing = {
        film_id for fold in folds for film_id in fold.train + fold.validate if film_id not in by_id
    }
    if missing:
        raise ValueError(f"{len(missing)} Kaggle fold films have no usable review targets")

    genre_names = sorted({genre for example in examples for genre in example.genres})
    genre_columns = {genre: f"genre_{index:03d}" for index, genre in enumerate(genre_names)}
    feature_labels = {column: f"genre: {genre}" for genre, column in genre_columns.items()}
    feature_names = [*_NUMERIC_FEATURES, *_CATEGORICAL_FEATURES, *genre_columns.values()]

    fold_scores: list[FoldScore] = []
    p_importance: list[np.ndarray] = []
    n_importance: list[np.ndarray] = []
    for fold_number, fold in enumerate(folds, start=1):
        train = [by_id[film_id] for film_id in fold.train]
        validate = [by_id[film_id] for film_id in fold.validate]
        if len(train) < 20 or not validate:
            raise ValueError(
                f"fold {fold_number} needs at least 20 training and one validation film; "
                f"got {len(train)} and {len(validate)}"
            )

        train_x, valid_x = _feature_frames(train, validate, feature_names, genre_columns)
        p_model, n_model = _new_models(n_estimators)
        p_model.fit(
            train_x,
            [sample.p for sample in train],
            sample_weight=[sample.n_final for sample in train],
        )
        n_model.fit(
            train_x,
            np.log1p([sample.n_final for sample in train]),
        )
        predicted_p = np.clip(p_model.predict(valid_x), 0, 1)
        predicted_n = np.maximum(0, np.expm1(n_model.predict(valid_x)))
        p_importance.append(p_model.booster_.feature_importance(importance_type="gain"))
        n_importance.append(n_model.booster_.feature_importance(importance_type="gain"))

        train_p = mean(sample.p for sample in train)
        train_n = mean(sample.n_final for sample in train)
        scored_methods = {
            "LightGBM": (np.ones(len(validate), dtype=bool), predicted_p, predicted_n),
            "global": (
                np.ones(len(validate), dtype=bool),
                np.full(len(validate), train_p),
                np.full(len(validate), train_n),
            ),
        }
        for history_name in ("director", "genre"):
            eligible = np.array(
                [bool(sample.feature_values[f"{history_name}_count"]) for sample in validate]
            )
            scored_methods[f"{history_name}"] = (
                eligible,
                np.array(
                    [sample.feature_values[f"{history_name}_mean_p"] or 0 for sample in validate]
                ),
                np.array(
                    [sample.feature_values[f"{history_name}_mean_n"] or 0 for sample in validate]
                ),
            )

        for method, (mask, p_hat, n_hat) in scored_methods.items():
            if mask.any():
                score = _score(
                    [validate[i] for i in np.flatnonzero(mask)],
                    p_hat[mask],
                    n_hat[mask],
                )
                fold_scores.append(FoldScore(fold_number, method, score))

    return ModelReport(
        n_kaggle_films=conn.execute(
            "SELECT COUNT(*) FROM films WHERE kaggle_id IS NOT NULL"
        ).fetchone()[0],
        n_dated_films=conn.execute(
            "SELECT COUNT(*) FROM films WHERE kaggle_id IS NOT NULL AND release_date IS NOT NULL"
        ).fetchone()[0],
        n_examples=len(examples),
        history_coverage={
            name: sum(bool(example.feature_values[f"{name}_count"]) for example in examples)
            for name in ("director", "writer", "genre")
        },
        folds=folds,
        scores=fold_scores,
        p_importance=_mean_importance(p_importance, feature_names, feature_labels),
        n_importance=_mean_importance(n_importance, feature_names, feature_labels),
    )


def _feature_frames(
    train: list[FilmExample],
    validate: list[FilmExample],
    feature_names: list[str],
    genre_columns: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    def frame(samples: list[FilmExample]) -> pd.DataFrame:
        rows = []
        for sample in samples:
            row = {name: sample.feature_values.get(name) for name in feature_names}
            for genre, column in genre_columns.items():
                row[column] = int(genre in sample.genres)
            rows.append(row)
        return pd.DataFrame(rows, columns=feature_names)

    train_x, valid_x = frame(train), frame(validate)
    for name in _NUMERIC_FEATURES:
        train_x[name] = pd.to_numeric(train_x[name], errors="coerce")
        valid_x[name] = pd.to_numeric(valid_x[name], errors="coerce")
    for name in _CATEGORICAL_FEATURES:
        train_values = train_x[name].fillna("Unknown").astype(str)
        categories = sorted(set(train_values) | {"Unknown"})
        valid_values = valid_x[name].fillna("Unknown").astype(str)
        valid_values = valid_values.where(valid_values.isin(categories), "Unknown")
        train_x[name] = pd.Categorical(train_values, categories=categories)
        valid_x[name] = pd.Categorical(valid_values, categories=categories)
    return train_x, valid_x


def _new_models(n_estimators: int):
    from lightgbm import LGBMRegressor

    shared = {
        "n_estimators": n_estimators,
        "learning_rate": 0.05,
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": 20,
        "reg_lambda": 1.0,
        "random_state": 0,
        "n_jobs": 1,
        "verbosity": -1,
    }
    return (
        LGBMRegressor(objective="regression", **shared),
        LGBMRegressor(objective="regression", **shared),
    )


def _score(samples: list[FilmExample], p_hat: np.ndarray, n_hat: np.ndarray) -> Score:
    p_true = np.asarray([sample.p for sample in samples])
    n_true = np.asarray([sample.n_final for sample in samples], dtype=float)
    weights = np.asarray([sample.n_final for sample in samples], dtype=float)
    return Score(
        n_films=len(samples),
        p_weighted_mse=float(np.average((p_hat - p_true) ** 2, weights=weights)),
        p_weighted_mae=float(np.average(np.abs(p_hat - p_true), weights=weights)),
        n_mae=float(np.mean(np.abs(n_hat - n_true))),
        n_rmse=float(np.sqrt(np.mean((n_hat - n_true) ** 2))),
    )


def _mean_importance(
    importances: list[np.ndarray],
    feature_names: list[str],
    feature_labels: dict[str, str],
) -> list[tuple[str, float]]:
    if not importances:
        return []
    normalized = []
    for values in importances:
        total = values.sum()
        normalized.append(values / total * 100 if total else values)
    averages = np.mean(normalized, axis=0)
    return sorted(
        [
            (feature_labels.get(name, name), float(importance))
            for name, importance in zip(feature_names, averages, strict=True)
        ],
        key=lambda item: (-item[1], item[0]),
    )


def _print_report(report: ModelReport, top: int = 10) -> None:
    print(
        f"Kaggle LightGBM prior model: {report.n_examples} usable of "
        f"{report.n_kaggle_films} Kaggle films "
        f"({report.n_dated_films} have release dates), {len(report.folds)} chronological folds"
    )
    print(
        "Settlement is proxied as Monday 10:00 ET after Kaggle's original release date; "
        "settlement-day reviews are excluded because publication times are unavailable."
    )
    print(
        "Director/writer histories use linked film_people credits; genre histories use "
        "Kaggle labels from earlier settlements only. Lower errors are better."
    )
    print(
        "Films with prior-history coverage: "
        + ", ".join(
            f"{name} {count}/{report.n_examples}" for name, count in report.history_coverage.items()
        )
    )
    print("\nfold method       films  p weighted MSE  p weighted MAE   N MAE  N RMSE")
    for fold_number, fold in enumerate(report.folds, start=1):
        print(
            f"fold {fold_number}: train={len(fold.train)}, validate={len(fold.validate)}, "
            f"{fold.validate_from} through {fold.validate_to}"
        )
    for row in report.scores:
        score = row.score
        print(
            f"{row.fold:4d} {row.method:10s} {score.n_films:6d} "
            f"{score.p_weighted_mse:15.4f} {score.p_weighted_mae:15.4f} "
            f"{score.n_mae:7.1f} {score.n_rmse:7.1f}"
        )

    print("\nMean fold errors:")
    methods = sorted({row.method for row in report.scores})
    for method in methods:
        rows = [row.score for row in report.scores if row.method == method]
        print(
            f"  {method:10s} ({len(rows)}/{len(report.folds)} folds) "
            f"p-MSE {mean(s.p_weighted_mse for s in rows):.4f}; "
            f"p-MAE {mean(s.p_weighted_mae for s in rows):.4f}; "
            f"N-MAE {mean(s.n_mae for s in rows):.1f}; "
            f"N-RMSE {mean(s.n_rmse for s in rows):.1f}"
        )

    for title, importance in (
        ("Fresh-rate model feature gain (mean normalized gain %)", report.p_importance),
        ("Review-count model feature gain (mean normalized gain %)", report.n_importance),
    ):
        print(f"\n{title}:")
        for name, value in importance[:top]:
            print(f"  {name:28s} {value:6.2f}")
    print("\nFeature gain ranks model splits; it is not a causal explanation.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train and score LightGBM prior models on chronological Kaggle folds."
    )
    parser.add_argument(
        "--db",
        type=Path,
        help="database file (default: $RT_DB_PATH or data/rt.db)",
    )
    parser.add_argument("--folds", type=int, default=4, help="number of walk-forward folds")
    parser.add_argument(
        "--min-train", type=int, default=1000, help="minimum training films before fold one"
    )
    parser.add_argument("--estimators", type=int, default=100, help="trees per model")
    args = parser.parse_args(argv)
    if args.folds < 1 or args.min_train < 1 or args.estimators < 1:
        parser.error("--folds, --min-train and --estimators must be positive")

    load_settings()
    db_path = args.db or default_db_path()
    with closing(get_connection(db_path)) as conn:
        _print_report(
            walk_forward_report(
                conn,
                n_folds=args.folds,
                min_train=args.min_train,
                n_estimators=args.estimators,
            )
        )


if __name__ == "__main__":
    main()
