"""Base-rate prior: a film's Tomatometer before we know anything about the film.

This is the simplest prior the updater can take. It ignores the film entirely
(no director, genre or reviews) and says "a KXRT film's final score looks like
the final scores of past KXRT films". Every real prior model (LightGBM, task
#11 onward) must beat it; the market baseline is the bar above that.

Fitting (method of moments). Take past films' final scores s_i / 100 and match
the updater's own predictive distribution to their mean and variance:

    mean     m = average of s_i / 100                       -> prior p = m
    variance v = sample variance of s_i / 100

With zero reviews, the updater's final score is Beta-Binomial(N, alpha, beta) / N
with alpha + beta = strength. Its variance is

    m (1 - m) / N * (N + strength) / (1 + strength)

so setting that equal to v and writing c = m (1 - m) / v gives

    strength = N (c - 1) / (N - c)

For large N this is the plain Beta answer, c - 1. N only matters a little,
through the binomial noise of a finite review count (see DEFAULT_N_FINAL).

No look-ahead. A film's final score only counts once Kalshi posted its result
(settled_at <= as_of), not when it was scheduled: the last train films were
scheduled for Aug 17 14:00 UTC but posted at about 16:25, after the 7-day
as_of of the first dev films. And only TRAIN films are ever used, never dev or
test. Final scores are the answer for those films, but here they are labels of
films that already settled, which is exactly what training data is.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np

from rt_forecast.models.updater import Prior
from rt_forecast.splits import events_in

# Review count at settlement (the Monday after wide release). We have no review
# data yet (it comes from Chris's scraper, #8/#9), so this is an assumption:
# wide releases usually show about 100 to 250 critic reviews by then, big ones
# 300+, small ones under 100. 150 with sd 75 covers that middle. With zero
# reviews it barely matters: the binomial noise it adds (about 4 points on the
# score) is small next to the spread between films (about 23 points).
# rt-compare-forecast --n-final checks that.
DEFAULT_N_FINAL = 150.0
DEFAULT_N_FINAL_SD = 75.0

MIN_FILMS = 5  # fewer than this and the spread estimate is meaningless


@dataclass(frozen=True)
class FinalScore:
    event: str
    score: float  # Kalshi's settlement_value: the final Tomatometer, 0 to 100
    settled_at: str  # when Kalshi posted it (UTC ISO)


def train_final_scores(conn: sqlite3.Connection, as_of: str) -> list[FinalScore]:
    """Final scores of TRAIN films whose result Kalshi had posted by as_of.

    One score per film: all of a film's markets settle on the same value.
    A film's posted time is its latest market's settled_at, to be safe.
    Films with no settlement_value (Kalshi's text wasn't a number) are skipped.
    """
    train = events_in(conn, "train")
    if not train:
        return []
    marks = ",".join("?" * len(train))
    rows = conn.execute(
        f"""
        SELECT event_ticker, MAX(settlement_value), MAX(settled_at)
        FROM markets
        WHERE event_ticker IN ({marks})
          AND settlement_value IS NOT NULL AND settled_at IS NOT NULL
        GROUP BY event_ticker
        HAVING MAX(settled_at) <= ?
        ORDER BY event_ticker
        """,
        [*train, as_of],
    ).fetchall()
    return [FinalScore(event, float(score), settled) for event, score, settled in rows]


def fit_base_rate_prior(
    scores: list[float],
    as_of: str,
    n_final: float = DEFAULT_N_FINAL,
    n_final_sd: float = DEFAULT_N_FINAL_SD,
) -> Prior:
    """Method-of-moments Prior from past films' final scores (0 to 100); see the module doc."""
    if len(scores) < MIN_FILMS:
        raise ValueError(f"need at least {MIN_FILMS} past films to fit a prior, got {len(scores)}")
    s = np.asarray(scores, dtype=float) / 100
    m = float(s.mean())
    v = float(s.var(ddof=1))  # ddof=1: the usual unbiased sample variance
    if not 0 < m < 1 or v <= 0:
        raise ValueError(f"can't fit a prior to scores with mean {m:.3f} and variance {v:.4f}")
    c = m * (1 - m) / v
    if c <= 1:
        # More spread than a Beta allows (scores piled at 0 and 100).
        raise ValueError(f"scores are too spread out for a Beta prior (c = {c:.2f})")
    if c >= n_final:
        # Less spread than review-count noise alone would cause.
        raise ValueError(f"scores are too tightly bunched for n_final = {n_final} (c = {c:.1f})")
    strength = n_final * (c - 1) / (n_final - c)
    return Prior(p=m, strength=strength, n_final=n_final, n_final_sd=n_final_sd, as_of=as_of)


def base_rate_prior(
    conn: sqlite3.Connection,
    as_of: str,
    n_final: float = DEFAULT_N_FINAL,
    n_final_sd: float = DEFAULT_N_FINAL_SD,
) -> tuple[Prior, int]:
    """The prior as it could have been fit at as_of, and how many train films it used."""
    scores = [f.score for f in train_final_scores(conn, as_of)]
    return fit_base_rate_prior(scores, as_of, n_final, n_final_sd), len(scores)
