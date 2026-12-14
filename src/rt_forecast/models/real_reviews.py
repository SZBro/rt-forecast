"""Replay dated Kaggle reviews through the Beta-Binomial updater.

The replay uses only films whose dated, deduplicated Fresh/Rotten review
timeline reproduces the final counts in Kaggle's movie file. Drift is fit on
earlier films and measured on later films, split by release date.
"""

from __future__ import annotations

import argparse
import csv
import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

from rt_forecast.collectors.kaggle import normalize_date, normalize_label
from rt_forecast.models.base_rate_prior import fit_base_rate_prior
from rt_forecast.models.updater import (
    Prior,
    ReviewCounts,
    posterior,
    prob_above,
    tomatometer,
)

DEFAULT_CUTOFF = "2016-01-01"
DEFAULT_MOVIES = Path("data/kaggle-rotten-tomatoes/rotten_tomatoes_movies.csv")
DEFAULT_REVIEWS = Path("data/kaggle-rotten-tomatoes/rotten_tomatoes_critic_reviews.csv")
DEFAULT_OUTPUT = Path("data/reports/real-reviews")
DRIFT_CHECKPOINTS = (1, 5, 10, 20, 40, 80, 160, 320)
REPLAY_CHECKPOINTS = (1, 5, 10, 20, 40, 80, 160, 320)
PLOT_CHECKPOINTS = (*REPLAY_CHECKPOINTS, 480)
PLOT_THRESHOLDS = (50.0, 70.0, 90.0)


@dataclass(frozen=True)
class FilmTimeline:
    slug: str
    title: str
    release_date: str
    final_score: int
    final_fresh: int
    final_count: int
    reviews: tuple[tuple[str, bool], ...]  # (publication date, Fresh)


@dataclass(frozen=True)
class ReplayDataset:
    train: tuple[FilmTimeline, ...]
    test: tuple[FilmTimeline, ...]
    excluded_incomplete: int
    excluded_unmatched_timeline: int
    excluded_rounding_mismatch: int


@dataclass(frozen=True)
class DriftEstimate:
    n_so_far: int
    mean_offset: float
    mean_early_rate: float
    mean_future_rate: float
    films: int


@dataclass(frozen=True)
class DriftCorrection:
    """Empirical shift from the current posterior rate to the later-review rate."""

    estimates: tuple[DriftEstimate, ...]

    @property
    def version(self) -> str:
        return "kaggle-drift-v1"

    def __call__(
        self, alpha_post: float, beta_post: float, n_so_far: int, as_of: str
    ) -> tuple[float, float]:
        del as_of  # The fitted correction is frozen before the holdout begins.
        if not self.estimates or n_so_far < self.estimates[0].n_so_far:
            return alpha_post, beta_post
        x = float(n_so_far)
        if x <= self.estimates[0].n_so_far:
            offset = self.estimates[0].mean_offset
        elif x >= self.estimates[-1].n_so_far:
            offset = self.estimates[-1].mean_offset
        else:
            for left, right in zip(self.estimates, self.estimates[1:], strict=False):
                if left.n_so_far <= x <= right.n_so_far:
                    share = (x - left.n_so_far) / (right.n_so_far - left.n_so_far)
                    offset = left.mean_offset + share * (right.mean_offset - left.mean_offset)
                    break
        mean = alpha_post / (alpha_post + beta_post) + offset
        mean = min(max(mean, 1e-6), 1 - 1e-6)
        strength = alpha_post + beta_post
        return mean * strength, (1 - mean) * strength


def load_replay_dataset(
    movies_csv: Path, reviews_csv: Path, cutoff: str = DEFAULT_CUTOFF
) -> ReplayDataset:
    """Load complete, dated film timelines and split by release date."""
    if normalize_date(cutoff) != cutoff:
        raise ValueError(f"cutoff must be an ISO date, got {cutoff!r}")

    metadata: dict[str, tuple[str, str, int, int, int]] = {}
    excluded_incomplete = 0
    excluded_rounding_mismatch = 0
    with movies_csv.open("r", encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        required = {
            "rotten_tomatoes_link",
            "movie_title",
            "original_release_date",
            "tomatometer_rating",
            "tomatometer_count",
            "tomatometer_fresh_critics_count",
            "tomatometer_rotten_critics_count",
        }
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"movies CSV must contain {', '.join(sorted(required))}")
        for row in reader:
            slug = (row.get("rotten_tomatoes_link") or "").strip()
            release_date = normalize_date(row.get("original_release_date"))
            try:
                score = int(row["tomatometer_rating"])
                total = int(row["tomatometer_count"])
                fresh = int(row["tomatometer_fresh_critics_count"])
                rotten = int(row["tomatometer_rotten_critics_count"])
            except (TypeError, ValueError):
                excluded_incomplete += 1
                continue
            if not slug or not release_date or total < 1 or fresh + rotten != total:
                excluded_incomplete += 1
                continue
            rounded = int(tomatometer(fresh, total, "nearest"))
            if rounded != score:
                excluded_rounding_mismatch += 1
                continue
            metadata[slug] = (
                (row.get("movie_title") or slug).strip(),
                release_date,
                score,
                fresh,
                total,
            )

    reviews: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    seen: dict[str, set[tuple[str, str]]] = defaultdict(set)
    with reviews_csv.open("r", encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        required = {
            "rotten_tomatoes_link",
            "critic_name",
            "publisher_name",
            "review_type",
            "review_date",
        }
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"reviews CSV must contain {', '.join(sorted(required))}")
        for row_number, row in enumerate(reader, start=2):
            slug = (row.get("rotten_tomatoes_link") or "").strip()
            if slug not in metadata:
                continue
            label = normalize_label(row.get("review_type"))
            published = normalize_date(row.get("review_date"))
            if label is None or published is None:
                continue
            critic = (row.get("critic_name") or "").strip()
            if not critic:
                critic = f"Unknown critic (Kaggle row {row_number})"
            outlet = (row.get("publisher_name") or "").strip()
            key = (critic.lower(), outlet.lower())
            if key in seen[slug]:
                continue
            seen[slug].add(key)
            reviews[slug].append((published, label == "fresh"))

    train: list[FilmTimeline] = []
    test: list[FilmTimeline] = []
    excluded_unmatched_timeline = 0
    for slug, (title, released, score, fresh, total) in metadata.items():
        timeline = tuple(sorted(reviews[slug], key=lambda review: review[0]))
        if len(timeline) != total or sum(is_fresh for _, is_fresh in timeline) != fresh:
            excluded_unmatched_timeline += 1
            continue
        film = FilmTimeline(slug, title, released, score, fresh, total, timeline)
        (train if released < cutoff else test).append(film)

    return ReplayDataset(
        tuple(sorted(train, key=lambda film: (film.release_date, film.slug))),
        tuple(sorted(test, key=lambda film: (film.release_date, film.slug))),
        excluded_incomplete,
        excluded_unmatched_timeline,
        excluded_rounding_mismatch,
    )


def fit_replay_prior(train: tuple[FilmTimeline, ...], cutoff: str) -> Prior:
    """Fit the same Beta prior from only the earlier Kaggle cohort."""
    if len(train) < 5:
        raise ValueError(f"need at least 5 training films, got {len(train)}")
    counts = [film.final_count for film in train]
    mean_count = sum(counts) / len(counts)
    sd_count = math.sqrt(sum((n - mean_count) ** 2 for n in counts) / (len(counts) - 1))
    return fit_base_rate_prior(
        [film.final_score for film in train],
        f"{cutoff}T00:00:00Z",
        mean_count,
        sd_count,
    )


def fit_drift_correction(
    train: tuple[FilmTimeline, ...], prior: Prior, min_films: int = 20
) -> DriftCorrection:
    """Learn future-review rate offsets at fixed checkpoints from training films."""
    estimates: list[DriftEstimate] = []
    for checkpoint in DRIFT_CHECKPOINTS:
        offsets: list[float] = []
        early_rates: list[float] = []
        future_rates: list[float] = []
        for film in train:
            if film.final_count <= checkpoint:
                continue
            fresh_so_far = sum(is_fresh for _, is_fresh in film.reviews[:checkpoint])
            early_rate = fresh_so_far / checkpoint
            future_rate = (film.final_fresh - fresh_so_far) / (film.final_count - checkpoint)
            a, b = posterior(
                prior,
                ReviewCounts(fresh_so_far, checkpoint - fresh_so_far, prior.as_of),
                prior.as_of,
            )
            offsets.append(future_rate - a / (a + b))
            early_rates.append(early_rate)
            future_rates.append(future_rate)
        if len(offsets) >= min_films:
            estimates.append(
                DriftEstimate(
                    checkpoint,
                    sum(offsets) / len(offsets),
                    sum(early_rates) / len(early_rates),
                    sum(future_rates) / len(future_rates),
                    len(offsets),
                )
            )
    if not estimates:
        raise ValueError(f"no drift checkpoints have at least {min_films} training films")
    return DriftCorrection(tuple(estimates))


def _conditional_inverse_n(prior: Prior, n_so_far: int, grid: int = 256) -> float:
    """E[1/N | N > n_so_far] under the updater's rounded lognormal N prior."""
    if prior.n_final_sd == 0:
        return 1 / max(round(prior.n_final), n_so_far, 1)
    sigma = math.sqrt(math.log(1 + (prior.n_final_sd / prior.n_final) ** 2))
    mu = math.log(prior.n_final) - sigma**2 / 2
    normal = NormalDist()
    lower = n_so_far + 0.5
    start = normal.cdf((math.log(lower) - mu) / sigma)
    if start >= 1 - 1e-12:
        return 1 / (n_so_far + 1)
    total = 0.0
    for i in range(grid):
        u = start + (1 - start) * (i + 0.5) / grid
        u = min(u, math.nextafter(1.0, 0.0))
        n = max(round(math.exp(mu + sigma * normal.inv_cdf(u))), n_so_far + 1)
        total += 1 / n
    return total / grid


def _points_for_film(
    film: FilmTimeline, checkpoints: tuple[int, ...], cutoff: str
) -> list[tuple[int, str, ReviewCounts]]:
    dates = [published for published, _ in film.reviews]
    points = []
    seen_dates: set[str] = set()
    for checkpoint in checkpoints:
        if checkpoint > film.final_count:
            continue
        published = dates[checkpoint - 1]
        if published < cutoff or published in seen_dates:
            continue
        seen_dates.add(published)
        count = bisect_right(dates, published)
        fresh = sum(is_fresh for day, is_fresh in film.reviews[:count] if day <= published)
        as_of = f"{published}T23:59:59Z"
        points.append((count, as_of, ReviewCounts(fresh, count - fresh, as_of)))
    return points


def evaluate_replay(
    test: tuple[FilmTimeline, ...], prior: Prior, drift: DriftCorrection, cutoff: str
) -> list[dict[str, float | int]]:
    """Score early-score drift and expected final-score forecasts on the holdout."""
    rows: list[dict[str, float | int]] = []
    reciprocal_cache: dict[int, float] = {}
    for checkpoint in REPLAY_CHECKPOINTS:
        early_errors: list[float] = []
        future_errors_raw: list[float] = []
        future_errors_corrected: list[float] = []
        score_errors_raw: list[float] = []
        score_errors_corrected: list[float] = []
        for film in test:
            for n, as_of, counts in _points_for_film(film, (checkpoint,), cutoff):
                if n >= film.final_count:
                    continue
                early_rate = counts.fresh / n
                future_rate = (film.final_fresh - counts.fresh) / (film.final_count - n)
                early_errors.append(100 * (early_rate - film.final_score / 100))
                a, b = posterior(prior, counts, as_of)
                corr_a, corr_b = drift(a, b, n, as_of)
                raw_rate = a / (a + b)
                corrected_rate = corr_a / (corr_a + corr_b)
                future_errors_raw.append(100 * (raw_rate - future_rate))
                future_errors_corrected.append(100 * (corrected_rate - future_rate))
                if n not in reciprocal_cache:
                    reciprocal_cache[n] = _conditional_inverse_n(prior, n)
                inv_n = reciprocal_cache[n]
                raw_score = 100 * (raw_rate + (counts.fresh - n * raw_rate) * inv_n)
                corrected_score = 100 * (
                    corrected_rate + (counts.fresh - n * corrected_rate) * inv_n
                )
                score_errors_raw.append(raw_score - film.final_score)
                score_errors_corrected.append(corrected_score - film.final_score)
        if not early_errors:
            continue
        rows.append(
            {
                "checkpoint": checkpoint,
                "films": len(early_errors),
                "early_score_bias": sum(early_errors) / len(early_errors),
                "early_score_mae": sum(abs(error) for error in early_errors) / len(early_errors),
                "future_rate_mae_raw": sum(map(abs, future_errors_raw)) / len(future_errors_raw),
                "future_rate_mae_corrected": sum(map(abs, future_errors_corrected))
                / len(future_errors_corrected),
                "expected_score_mae_raw": sum(abs(error) for error in score_errors_raw)
                / len(score_errors_raw),
                "expected_score_mae_corrected": sum(abs(error) for error in score_errors_corrected)
                / len(score_errors_corrected),
            }
        )
    return rows


def _choose_plot_films(test: tuple[FilmTimeline, ...], requested: list[str] | None, cutoff: str):
    if requested:
        by_slug = {film.slug: film for film in test}
        missing = [slug for slug in requested if slug not in by_slug]
        if missing:
            raise ValueError(f"plot films are not in the test cohort: {', '.join(missing)}")
        return [by_slug[slug] for slug in requested]
    choices = []
    for threshold in PLOT_THRESHOLDS:
        candidates = [
            film
            for film in test
            if film.final_count >= 40 and len(_points_for_film(film, PLOT_CHECKPOINTS, cutoff)) >= 4
        ]
        if candidates:
            choices.append(
                min(
                    candidates,
                    key=lambda film: (
                        abs(film.final_score - threshold),
                        -len(_points_for_film(film, PLOT_CHECKPOINTS, cutoff)),
                        -film.final_count,
                        film.slug,
                    ),
                )
            )
    if not choices:
        raise ValueError("no test films are available for plotting")
    return choices


def plot_probabilities(
    test: tuple[FilmTimeline, ...],
    prior: Prior,
    drift: DriftCorrection,
    cutoff: str,
    output: Path,
    *,
    n_sims: int = 3_000,
    seed: int = 0,
    films: list[str] | None = None,
) -> Path:
    """Plot raw and drift-corrected P(final score > threshold) over review dates."""
    from datetime import datetime

    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    selected = _choose_plot_films(test, films, cutoff)
    figure, axes = plt.subplots(len(selected), 1, figsize=(12, 4 * len(selected)), squeeze=False)
    colors = {50.0: "#2878b5", 70.0: "#e07a1f", 90.0: "#439b62"}
    for ax, film in zip(axes[:, 0], selected, strict=True):
        points = _points_for_film(film, PLOT_CHECKPOINTS, cutoff)
        for threshold, color in colors.items():
            raw: list[float] = []
            corrected: list[float] = []
            dates: list[datetime] = []
            for index, (_, as_of, counts) in enumerate(points):
                dates.append(datetime.strptime(as_of[:10], "%Y-%m-%d"))
                raw.append(
                    prob_above(
                        prior,
                        counts,
                        [threshold],
                        as_of,
                        n_sims=n_sims,
                        seed=seed + index,
                        rounding="nearest",
                    )[threshold]
                )
                corrected.append(
                    prob_above(
                        prior,
                        counts,
                        [threshold],
                        as_of,
                        n_sims=n_sims,
                        seed=seed + index,
                        rounding="nearest",
                        drift=drift,
                    )[threshold]
                )
            ax.plot(
                dates,
                raw,
                color=color,
                linestyle="--",
                alpha=0.65,
                label=f"> {threshold:g} raw",
            )
            ax.plot(
                dates,
                corrected,
                color=color,
                linestyle="-",
                label=f"> {threshold:g} drift-corrected",
            )
        ax.set_title(f"{film.title} — final {film.final_score} ({film.final_count} reviews)")
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("Probability")
        ax.grid(alpha=0.2)
        ax.legend(ncol=3, fontsize="small")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=25)
    axes[-1, 0].set_xlabel("Review publication date (UTC; Kaggle provides dates only)")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return output


def _write_metrics(path: Path, rows: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("the test cohort has no evaluation points after the cutoff")
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Replay dated Kaggle reviews, fit drift on train films, and plot holdout odds."
    )
    parser.add_argument("--movies", type=Path, default=DEFAULT_MOVIES)
    parser.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS)
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sims", type=int, default=3_000, help="Monte Carlo draws per plot point")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--films", nargs="+", help="test-cohort Kaggle film slugs to plot")
    args = parser.parse_args(argv)
    if args.sims < 1:
        parser.error("--sims must be positive")

    dataset = load_replay_dataset(args.movies, args.reviews, args.cutoff)
    prior = fit_replay_prior(dataset.train, args.cutoff)
    drift = fit_drift_correction(dataset.train, prior)
    metrics = evaluate_replay(dataset.test, prior, drift, args.cutoff)
    _write_metrics(args.output / "drift-metrics.csv", metrics)
    plot_path = plot_probabilities(
        dataset.test,
        prior,
        drift,
        args.cutoff,
        args.output / "probabilities-over-time.png",
        n_sims=args.sims,
        seed=args.seed,
        films=args.films,
    )

    print(f"Kaggle replay: cutoff {args.cutoff}; settlement rounding: nearest, half up")
    print(
        f"Complete timelines: train {len(dataset.train):,}, holdout {len(dataset.test):,}; "
        f"excluded incomplete {dataset.excluded_incomplete:,}, "
        f"unmatched timelines {dataset.excluded_unmatched_timeline:,}, "
        f"rounding mismatches {dataset.excluded_rounding_mismatch:,}"
    )
    print(
        f"Training prior: p={prior.p:.3f}, strength={prior.strength:.1f}, "
        f"N={prior.n_final:.1f}+/-{prior.n_final_sd:.1f}; drift version {drift.version}"
    )
    print(
        "reviews  films  early bias  early MAE  future-rate MAE raw/corrected  "
        "expected-score MAE raw/corrected"
    )
    for row in metrics:
        print(
            f"{row['checkpoint']:7d}  {row['films']:5d}  "
            f"{row['early_score_bias']:9.2f}  {row['early_score_mae']:9.2f}  "
            f"{row['future_rate_mae_raw']:7.2f}/{row['future_rate_mae_corrected']:.2f}  "
            f"{row['expected_score_mae_raw']:7.2f}/{row['expected_score_mae_corrected']:.2f}"
        )
    print(f"Metrics: {args.output / 'drift-metrics.csv'}")
    print(f"Probability plots: {plot_path}")


if __name__ == "__main__":
    main()
