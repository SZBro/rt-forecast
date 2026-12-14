"""Score simple director, writer, and genre priors on dev markets against Kalshi and task #29."""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from typing import Literal

from rt_forecast.db.db import get_connection, load_settings
from rt_forecast.evaluation import (
    bootstrap_diff_ci,
    brier_score,
    log_loss,
)
from rt_forecast.features.genres import genre_average
from rt_forecast.features.people import director_average, writer_track_record
from rt_forecast.models.base_rate_prior import base_rate_prior
from rt_forecast.models.market_baseline import HORIZONS_HOURS, market_forecasts
from rt_forecast.models.updater import DEFAULT_SIMS, Prior, ReviewCounts, prob_above
from rt_forecast.splits import events_in

Feature = Literal["director", "writer", "genre"]
FEATURES: tuple[Feature, ...] = ("director", "writer", "genre")


@dataclass(frozen=True)
class Forecast:
    event: str
    ticker: str
    threshold: float
    as_of: str
    feature_p: float
    prior_p: float
    market_p: float
    y: int


@dataclass(frozen=True)
class Comparison:
    n_markets: int
    n_films: int
    feature_brier: float
    feature_log_loss: float
    market_brier: float
    market_log_loss: float
    prior_brier: float
    prior_log_loss: float
    brier_diff_market_ci: tuple[float, float]
    brier_diff_prior_ci: tuple[float, float]


def feature_forecasts(
    conn: sqlite3.Connection,
    feature: Feature,
    hours_before: int,
    *,
    n_sims: int = DEFAULT_SIMS,
    seed: int = 0,
) -> tuple[list[Forecast], int, list[str]]:
    """Make feature-prior forecasts on priced dev markets at the market baseline's as_of."""
    if feature not in FEATURES:
        raise ValueError(f"feature must be one of {FEATURES}, got {feature!r}")

    events = events_in(conn, "dev")
    market, n_missing = market_forecasts(conn, events, hours_before)
    if not market:
        return [], n_missing, []

    tickers = [f.ticker for f in market]
    marks = ",".join("?" * len(tickers))
    film_ids = {
        ticker: film_id
        for ticker, film_id in conn.execute(
            f"SELECT ticker, film_id FROM markets WHERE ticker IN ({marks})", tickers
        )
    }

    means: dict[tuple[int, str], float | None] = {}
    prior_cache: dict[str, Prior] = {}
    forecast_cache: dict[tuple[int, str, float], tuple[float, float]] = {}
    forecasts = []
    skipped_events = set()

    for f in market:
        film_id = film_ids[f.ticker]
        if film_id is None:
            skipped_events.add(f.event)
            continue
        key = (film_id, f.as_of)
        if key not in means:
            if feature == "director":
                means[key] = director_average(conn, film_id, f.as_of)
            elif feature == "writer":
                means[key] = writer_track_record(conn, film_id, f.as_of).average_score
            else:
                means[key] = genre_average(conn, film_id, f.as_of)
        mean_score = means[key]
        if mean_score is None:
            skipped_events.add(f.event)
            continue

        if f.as_of not in prior_cache:
            prior_cache[f.as_of] = base_rate_prior(conn, f.as_of)[0]
        global_prior = prior_cache[f.as_of]
        p = min(max(mean_score / 100, 1e-6), 1 - 1e-6)
        feature_prior = Prior(
            p=p,
            strength=global_prior.strength,
            n_final=global_prior.n_final,
            n_final_sd=global_prior.n_final_sd,
            as_of=f.as_of,
        )
        cache_key = (film_id, f.as_of, f.threshold)
        if cache_key not in forecast_cache:
            no_reviews = ReviewCounts(fresh=0, rotten=0, as_of=f.as_of)
            feature_p = prob_above(
                feature_prior, no_reviews, [f.threshold], f.as_of, n_sims=n_sims, seed=seed
            )[float(f.threshold)]
            prior_p = prob_above(
                global_prior, no_reviews, [f.threshold], f.as_of, n_sims=n_sims, seed=seed
            )[float(f.threshold)]
            forecast_cache[cache_key] = feature_p, prior_p
        feature_p, prior_p = forecast_cache[cache_key]
        forecasts.append(
            Forecast(
                f.event,
                f.ticker,
                f.threshold,
                f.as_of,
                feature_p,
                prior_p,
                f.p,
                f.y,
            )
        )
    return forecasts, n_missing, sorted(skipped_events)


def compare(forecasts: list[Forecast]) -> Comparison:
    """Score all three forecasts on the exact same markets."""
    if not forecasts:
        raise ValueError("no feature forecasts are available to score")
    feature_p = [f.feature_p for f in forecasts]
    prior_p = [f.prior_p for f in forecasts]
    market_p = [f.market_p for f in forecasts]
    outcomes = [f.y for f in forecasts]
    films = [f.event for f in forecasts]
    return Comparison(
        n_markets=len(forecasts),
        n_films=len(set(films)),
        feature_brier=brier_score(feature_p, outcomes),
        feature_log_loss=log_loss(feature_p, outcomes),
        market_brier=brier_score(market_p, outcomes),
        market_log_loss=log_loss(market_p, outcomes),
        prior_brier=brier_score(prior_p, outcomes),
        prior_log_loss=log_loss(prior_p, outcomes),
        brier_diff_market_ci=bootstrap_diff_ci(brier_score, feature_p, market_p, outcomes, films),
        brier_diff_prior_ci=bootstrap_diff_ci(brier_score, feature_p, prior_p, outcomes, films),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Score director, writer, and genre priors against Kalshi and the task #29 prior."
        )
    )
    parser.parse_args()

    load_settings()
    with closing(get_connection()) as conn:
        events = events_in(conn, "dev")
        print(f"Director/writer/genre prior baselines on dev: {len(events)} films")
        print(
            "Each feature mean sets the updater prior's p; strength and review-count "
            "assumptions match the task #29 prior."
        )
        print(
            "Each row scores the feature prior, Kalshi price, and #29 prior on the same "
            "priced markets; lower is better."
        )
        print(
            "hours feature markets films/total  Brier(feature/market/#29)  "
            "logloss(feature/market/#29)  Brier diff vs market [90% CI]  "
            "Brier diff vs #29 [90% CI]"
        )
        for hours in HORIZONS_HOURS:
            for feature in FEATURES:
                forecasts, n_missing, skipped = feature_forecasts(conn, feature, hours)
                if not forecasts:
                    print(
                        f"{hours:5d} {feature:8s} 0/{len(events)} films with no scoreable markets "
                        f"({n_missing} unpriced; {len(skipped)} films without an eligible "
                        f"{feature} average)"
                    )
                    if skipped:
                        print(f"      films: {', '.join(skipped)}")
                    continue
                result = compare(forecasts)
                m_lo, m_hi = result.brier_diff_market_ci
                p_lo, p_hi = result.brier_diff_prior_ci
                print(
                    f"{hours:5d} {feature:8s} {result.n_markets:7d} "
                    f"{result.n_films:3d}/{len(events):<3d}  "
                    f"{result.feature_brier:.3f}/{result.market_brier:.3f}/"
                    f"{result.prior_brier:.3f}  "
                    f"{result.feature_log_loss:.3f}/{result.market_log_loss:.3f}/"
                    f"{result.prior_log_loss:.3f}  "
                    f"{result.feature_brier - result.market_brier:+.3f} "
                    f"[{m_lo:+.3f}, {m_hi:+.3f}]  "
                    f"{result.feature_brier - result.prior_brier:+.3f} "
                    f"[{p_lo:+.3f}, {p_hi:+.3f}]"
                )
                if skipped or n_missing:
                    print(
                        f"      skipped: {n_missing} unpriced markets; "
                        f"{len(skipped)} films without an eligible {feature} average"
                    )
                    if skipped:
                        print(f"      films: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
