"""Tests for the base-rate prior and the forecast-vs-market comparison (temporary database)."""

from contextlib import closing
from datetime import datetime, timedelta

import numpy as np
import pytest

from rt_forecast.compare_forecast import compare_rows, contested, score_rows
from rt_forecast.db.db import get_connection, init_db, to_utc_iso
from rt_forecast.evaluation import bootstrap_ci, bootstrap_diff_ci, brier_score
from rt_forecast.models.base_rate_prior import (
    base_rate_prior,
    fit_base_rate_prior,
    mean_inverse_n,
    train_final_scores,
)
from rt_forecast.models.market_baseline import market_forecasts
from rt_forecast.models.updater import _draw_n_final
from rt_forecast.splits import events_in

NOW = "2026-11-29T00:00:00Z"
AS_OF = "2026-08-01T00:00:00Z"

# Train films (settle before 2026-08-18): Monday 14:00 UTC, posted a little later.
TRAIN = {
    "KXRT-T1": ("2026-05-04T14:00:00Z", 20.0),
    "KXRT-T2": ("2026-05-11T14:00:00Z", 45.0),
    "KXRT-T3": ("2026-05-18T14:00:00Z", 60.0),
    "KXRT-T4": ("2026-05-25T14:00:00Z", 75.0),
    "KXRT-T5": ("2026-06-01T14:00:00Z", 90.0),
    "KXRT-T6": ("2026-06-08T14:00:00Z", 95.0),
}
# Dev films: wildly different scores, so a prior that used them would show it.
DEV = {
    "KXRT-D1": ("2026-08-24T14:00:00Z", 5.0),
    "KXRT-D2": ("2026-08-31T14:00:00Z", 98.0),
}
TEST = {"KXRT-X1": ("2026-10-19T14:00:00Z", 3.0)}
THRESHOLDS = (50, 80)


def posted(settles_at: str) -> str:
    return settles_at.replace("T14:", "T16:")  # results show up ~2 hours late


@pytest.fixture
def conn(tmp_path):
    with closing(get_connection(init_db(tmp_path / "rt.db"))) as conn:
        conn.execute(
            "INSERT INTO raw_fetches (source, url, fetched_at, status_code, file_path, sha256, "
            "byte_size) VALUES ('kalshi', 'test', ?, 200, 'test.json.gz', 'x', 0)",
            (NOW,),
        )
        for films in (TRAIN, DEV, TEST):
            for event, (settles, score) in films.items():
                add_film(conn, event, settles, score)
        yield conn


def add_film(conn, event, settles_at, score):
    for x in THRESHOLDS:
        ticker = f"{event}-{x}"
        conn.execute(
            """
            INSERT INTO markets (ticker, event_ticker, series_ticker, threshold, strike_type,
                                 close_at, settles_at, result, settlement_value, settled_at,
                                 first_seen_at, updated_at)
            VALUES (?, ?, 'KXRT', ?, 'greater', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticker,
                event,
                x,
                settles_at,
                settles_at,
                "yes" if score > x else "no",
                score,
                posted(settles_at),
                NOW,
                NOW,
            ),
        )
        # One candle 8 days before settlement: covers the 7d, 3d and 24h horizons.
        ts = to_utc_iso(datetime.fromisoformat(settles_at) - timedelta(days=8))
        if ticker != "KXRT-D2-80":  # no price for this one: it must be skipped for us too
            conn.execute(
                "INSERT INTO price_snapshots (ticker, ts, yes_bid, yes_ask, source, raw_fetch_id) "
                "VALUES (?, ?, 0.40, 0.50, 'candlestick', 1)",
                (ticker, ts),
            )


# --- The prior ---------------------------------------------------------------


def test_prior_uses_only_train_films(conn):
    events = [f.event for f in train_final_scores(conn, NOW)]
    assert events == sorted(TRAIN)  # no dev or test film, even though they settled by NOW


def test_prior_skips_films_not_yet_posted_at_as_of(conn):
    # T6 was scheduled for 14:00 but posted at 16:00: at 15:00 it isn't known yet.
    events = [f.event for f in train_final_scores(conn, "2026-06-08T15:00:00Z")]
    assert "KXRT-T6" not in events and len(events) == 5
    events = [f.event for f in train_final_scores(conn, "2026-06-08T16:00:00Z")]
    assert "KXRT-T6" in events


def test_method_of_moments_matches_mean_and_spread():
    scores = [20, 45, 60, 75, 90, 95]
    prior = fit_base_rate_prior(scores, AS_OF, n_final=1e9, n_final_sd=0)
    s = np.array(scores) / 100
    assert prior.p == pytest.approx(s.mean())
    # Huge N: no review noise, so the Beta's own variance m(1-m)/(strength+1) is the spread.
    assert prior.p * (1 - prior.p) / (prior.strength + 1) == pytest.approx(s.var(ddof=1))


def test_finite_review_count_raises_strength():
    # Part of the spread between films is review-count noise, so less of it is left
    # for q itself: q is less spread out, which is a (slightly) stronger prior.
    scores = [20, 45, 60, 75, 90, 95]
    big = fit_base_rate_prior(scores, AS_OF, n_final=1e9, n_final_sd=0)
    small = fit_base_rate_prior(scores, AS_OF, n_final=50, n_final_sd=0)
    assert big.strength < small.strength < big.strength * 1.1


def test_moments_match_the_updaters_random_review_count():
    # With an uncertain N, the fitted prior must reproduce the score spread under the
    # N distribution the updater actually samples, not under a fixed N (Chris, #30).
    scores = [20, 45, 60, 75, 90, 95]
    prior = fit_base_rate_prior(scores, AS_OF, n_final=40, n_final_sd=30)
    rng = np.random.default_rng(0)
    sims = 400_000
    n = _draw_n_final(prior, 0, sims, rng)
    q = rng.beta(prior.p * prior.strength, (1 - prior.p) * prior.strength, size=sims)
    final = rng.binomial(n, q) / n
    s = np.array(scores) / 100
    assert final.mean() == pytest.approx(s.mean(), abs=0.003)
    assert final.var() == pytest.approx(s.var(ddof=1), rel=0.02)


def test_mean_inverse_n_known_and_uncertain_counts():
    assert mean_inverse_n(150, 0) == pytest.approx(1 / 150)
    # Jensen: a random N has E[1/N] > 1/E[N].
    assert mean_inverse_n(150, 75) > 1 / 150


def test_prior_refuses_too_few_films():
    with pytest.raises(ValueError, match="at least"):
        fit_base_rate_prior([50, 60, 70], AS_OF)


def test_base_rate_prior_counts_films(conn):
    prior, n = base_rate_prior(conn, NOW)
    assert n == len(TRAIN)
    assert prior.p == pytest.approx(np.mean([s for _, s in TRAIN.values()]) / 100)
    assert prior.as_of == NOW


# --- The comparison ----------------------------------------------------------


@pytest.mark.parametrize("split", ["test", "live", "train"])
def test_only_dev_is_allowed(conn, split):
    with pytest.raises(ValueError, match="only"):
        compare_rows(conn, split, 24)


def test_same_markets_and_moments_as_market_baseline(conn):
    for hours in (168, 72, 24):
        rows, missing = compare_rows(conn, "dev", hours, n_sims=2000)
        market, market_missing = market_forecasts(conn, events_in(conn, "dev"), hours)
        assert [(r.ticker, r.as_of, r.market_p) for r in rows] == [
            (f.ticker, f.as_of, f.p) for f in market
        ]
        assert missing == market_missing == 1  # KXRT-D2-80 had no price
        assert {r.event for r in rows} <= set(DEV)


def test_forecast_ignores_dev_results(conn):
    # D1 settled at 5 and D2 at 98, but the prior only knows train films, so both
    # films get the same forecast on the same threshold.
    rows, _ = compare_rows(conn, "dev", 24, n_sims=2000)
    at_50 = {r.event: r.ours_p for r in rows if r.threshold == 50}
    assert at_50["KXRT-D1"] == at_50["KXRT-D2"]
    assert all(r.n_train_films == len(TRAIN) for r in rows)


def test_prior_only_forecast_matches_the_prior(conn):
    # Zero reviews: P(score > 50) is about P(q > 0.5) under the prior's Beta.
    rows, _ = compare_rows(conn, "dev", 24, n_sims=20_000)
    prior, _ = base_rate_prior(conn, rows[0].as_of)
    q = np.random.default_rng(1).beta(prior.alpha, prior.beta, 200_000)
    expected = np.mean(q > 0.505)  # floor rounding: score > 50 needs q a bit above 0.5
    p50 = next(r.ours_p for r in rows if r.threshold == 50)
    assert p50 == pytest.approx(expected, abs=0.03)


def test_scores_are_paired_per_film(conn):
    rows, _ = compare_rows(conn, "dev", 24, n_sims=2000)
    s = score_rows(rows)
    assert s.n_films == 2 and s.n_markets == 3
    assert s.brier_ours == pytest.approx(brier_score([r.ours_p for r in rows], [r.y for r in rows]))
    assert s.brier_market == pytest.approx(
        brier_score([r.market_p for r in rows], [r.y for r in rows])
    )
    lo, hi = s.brier_diff_ci
    assert lo <= hi


def test_contested_uses_the_market_price(conn):
    rows, _ = compare_rows(conn, "dev", 24, n_sims=2000)
    assert contested(rows) == rows  # every market here is priced 0.45


# --- Paired bootstrap ---------------------------------------------------------


def test_bootstrap_diff_is_zero_for_identical_forecasts():
    p, y, films = [0.2, 0.7, 0.9, 0.4], [0, 1, 1, 0], ["a", "a", "b", "c"]
    assert bootstrap_diff_ci(brier_score, p, p, y, films) == (0.0, 0.0)


def test_bootstrap_diff_resamples_films_not_markets():
    # Film "a" (3 markets): A is perfect, B is wrong. Film "b": both perfect.
    # Every resample is some mix of whole films, so the difference can only take
    # the values that whole-film mixes allow.
    p_a = [1.0, 1.0, 1.0, 0.0]
    p_b = [0.0, 0.0, 0.0, 0.0]
    y = [1, 1, 1, 0]
    lo, hi = bootstrap_diff_ci(brier_score, p_a, p_b, y, ["a", "a", "a", "b"], level=1.0)
    assert lo == pytest.approx(-1.0) and hi == pytest.approx(0.0)


def test_bootstrap_ci_unchanged_by_refactor():
    # bootstrap_ci now shares its resampling with bootstrap_diff_ci; same draws, same answer.
    rng = np.random.default_rng(3)
    p = rng.random(40)
    y = (rng.random(40) < p).astype(int)
    films = np.repeat(np.arange(10), 4)
    lo, hi = bootstrap_ci(brier_score, p, y, films, n_resamples=500, seed=7)
    members = [np.flatnonzero(films == f) for f in range(10)]
    draws = np.random.default_rng(7)
    scores = []
    for _ in range(500):
        rows = np.concatenate([members[d] for d in draws.integers(0, 10, size=10)])
        scores.append(brier_score(p[rows], y[rows]))
    assert (lo, hi) == tuple(np.quantile(scores, [0.05, 0.95]))
